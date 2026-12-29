# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lento tools for a mobile Panda with a shared native control stream."""

from __future__ import annotations

import threading
import time
import uuid
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from components.sim.robocasa import task_feedback
from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from robots.robocasa.lento import observation
from robots.robocasa.lento.motion import MobileArmControl, Motion
from robots.robocasa.lento.prompts import MOTION_ROLES, PARALLEL_DESCRIPTION, PRIMITIVES
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("robocasa_lento")

Camera = Literal["agentview", "wrist", "navview"]
Grip = float | Literal["hold"]
Steps = Annotated[int, Field(gt=0)]
Positive = Annotated[float, Field(gt=0)]


def _tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


Vector = Annotated[tuple[float, float, float], BeforeValidator(_tuple)]
Quat = Annotated[tuple[float, float, float, float], BeforeValidator(_tuple)]


class Surface(BaseModel):
    """A visible point with an optional world-frame offset in meters."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    query: str = Field(min_length=1)
    camera: Camera = "agentview"
    offset_xyz: Vector = (0.0, 0.0, 0.0)


# The student sees the original discriminated union title in validation receipts.
_ACT_TITLE = (
    "tagged-union[function-after[position_source(), BenchMove],"
    "function-after[position_source(), BenchMove],"
    "function-after[native_rotation(), function-after[rotation_options(), BenchDelta]],"
    "BenchGripper,BenchGround,function-after[source(), MoveTorso],MoveBase,"
    "function-after[source(), Navigate],Finish]"
)


def _act_error(raw: dict, message: str) -> ValidationError:
    """Let Pydantic render the submitted input, location and versioned error URL."""
    return ValidationError.from_exception_data(
        _ACT_TITLE,
        [
            {
                "type": "value_error",
                "loc": (raw["primitive"],),
                "input": raw,
                "ctx": {"error": ValueError(message)},
            }
        ],
        input_type="json",
    )


def _validate(act: SimpleNamespace, raw: dict) -> None:
    if act.primitive == "move_pose":
        if act.target is None and act.quaternion_xyzw is None:
            raise ValueError("provide position or quaternion_xyzw")
        if act.quaternion_xyzw is not None and not sf.is_unit_quaternion(
            act.quaternion_xyzw
        ):
            raise _act_error(raw, "quaternion_xyzw must be unit length")
    elif act.primitive == "navigate_to" and act.target is None:
        raise ValueError("Molmo navigation requires target.query, not direct xy")
    elif act.primitive == "move_torso" and (act.position_m is None) == (
        act.delta_m is None
    ):
        raise _act_error(raw, "supply exactly one of position_m or delta_m")


class LentoRoboCasaToolkit(Toolkit):
    """Execute one or more mobile parts against a single observation boundary."""

    compact_api_image_labels = True
    # Commit within the scheduled call so cancellation and map refresh share its boundary.
    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        state_output_dir: Path | str | None = None,
    ) -> None:
        self._env = runtime_kwargs["env_client"]
        self._molmo_client = runtime_kwargs["molmo_client"]
        self._task_language = self._env.get_task_language()
        self._state_lock = threading.RLock()
        self._refs = sf.StepArtifactRefs(max_bytes=self.max_data_bytes)
        self._motion = Motion(self._env, self.raise_if_cancelled)
        self._closed = False
        self._unclean_stop_reason = None
        self._terminal = {}
        self._sealed_verdict = None
        self._measurements = []
        self._actions_executed = 0
        self._feedback = []
        self._input = ContextVar("robocasa_input", default=None)
        self._map_error = None
        self._map_refresh_pending = False
        self._task_feedback_enabled = self._env.task_feedback_available
        self._task_feedback_obs_id: str | None = None
        self._task_feedback_value: dict[str, Any] | None = None
        self._task_feedback_previous: dict[str, Any] | None = None
        self._task_feedback_failing = False
        frontend = runtime_kwargs.get("semantic_map_frontend")
        self._semantic_map = SemanticMap(frontend) if frontend is not None else None
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(Path(state_output_dir or get_output_dir())),
            memory=None,
            action_model_available=False,
        )
        self._episode_id = None
        self._capture({"action": "init"}, {})
        self._refresh_task_feedback()
        self._refresh_semantic_map({})
        self.add_tools(iter_tools(self))

    def _register_common_tools(self) -> None:
        return

    @property
    def is_state_unknown(self) -> bool:
        return self._unclean_stop_reason == "execution_state_unknown"

    def _capture(
        self, command: dict, result: dict, recorded: dict | None = None
    ) -> None:
        # ``recorded`` is the step-record view when it differs from the receipt.
        started = time.perf_counter()
        raw = self._env.sensor_snapshot()
        if self._episode_id is None:
            self._episode_id = raw["episode_id"]
        elif raw["episode_id"] != self._episode_id:
            raise RuntimeError(
                f"Expected episode {self._episode_id}, found {raw['episode_id']}"
            )
        capture = observation.prepare_boundary_capture(raw)
        arrays = capture["arrays"]
        self._refs.check_capacity(
            sum(a.nbytes for c in arrays.values() for a in c.values())
        )
        with self.state.record_step(
            state=capture["step_state"],
            command=command,
            result=deepcopy(result if recorded is None else recorded),
            elapsed_s=result.get("control_s", 0.0),
            terminated=capture["terminated"],
            truncated=capture["truncated"],
            extras={"task_language": self._task_language},
        ) as step:
            for name, channels in arrays.items():
                if self.state.save(f"{name}_rgb.png", channels["rgb"]) is None:
                    raise OSError(f"failed to save {name}_rgb.png")
        rec = self.state.get(step)
        self._refs.put_step(step, arrays)
        self._record = rec
        self._arrays = arrays
        self._images = None
        result.update(
            boundary_observation_s=time.perf_counter() - started,
            observation_id=rec.state["observation_id"],
            robot=deepcopy(rec.state["robot"]),
        )

    def _refresh_semantic_map(self, result: dict) -> None:
        self._map_refresh_pending = False
        if self._semantic_map is None:
            return
        try:
            self._semantic_map.refresh(
                observation.build_semantic_map_input(self._record.state, self._arrays)
            )
            self._map_error = None
            result["semantic_refresh_s"] = self._semantic_map.last_timing["refresh_s"]
        except ToolCancelled:
            raise
        except Exception as exc:
            self._map_error = result["map_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("semantic map refresh failed: %s", exc)

    def _snapshot_state(self) -> dict:
        rec = self._record
        state = rec.state
        out = {
            "schema": sf.STATE_SCHEMA,
            "task": self._task_language,
            "available_primitives": list(PRIMITIVES),
            "pointing_mode": "molmo",
            "observation_id": state["observation_id"],
            "robot": deepcopy(state["robot"]),
            "semantic_map": format_semantic_map_view(
                self._semantic_map, state["observation_id"], self._map_error
            ),
            "measurements": deepcopy(self._measurements),
            "actions_executed": self._actions_executed,
            "task_success": state["task_success"],
            "step_feedback": deepcopy(self._feedback),
            "observation_refs": self._refs.refs_for_step(rec, observation.CAMERA_NAMES),
            "environment_terminal": state["environment_terminal"],
        }
        # A failed refresh leaves feedback from an earlier observation.
        if self._task_feedback_obs_id == state["observation_id"]:
            out["task_feedback"] = deepcopy(self._task_feedback_value)
            out["task_progress"] = task_feedback.progress_values(
                self._task_feedback_value
            )
        return out

    def _refresh_task_feedback(self) -> None:
        """Read feedback for the current observation; a failure only omits it."""
        if not self._task_feedback_enabled:
            return
        state = self._record.state
        obs_id = state["observation_id"]
        if self._task_feedback_obs_id == obs_id:
            return
        try:
            rendered = task_feedback.render_feedback(
                self._env.get_task_feedback(),
                state["task_success"],
                self._task_feedback_previous,
            )
        except Exception as exc:
            # Log once until a read succeeds; every action triggers a read.
            if not self._task_feedback_failing:
                logger.warning("Task feedback omitted, read failed: %s", exc)
            self._task_feedback_failing = True
            return
        self._task_feedback_failing = False
        self._task_feedback_value = rendered
        self._task_feedback_previous = rendered
        self._task_feedback_obs_id = obs_id

    def _blocked(self, *, diagnostic: bool = False) -> ToolResult | None:
        if self._closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if diagnostic:
            return None
        if self.is_state_unknown:
            return sf.format_non_motion_receipt(
                "infrastructure_error",
                "Execution state unknown",
                self._record.state["observation_id"],
                {},
                terminal=self._terminal,
                uncertain=True,
            )
        if self._scheduler.paused or self._unclean_stop_reason:
            return sf.cancelled_result(RuntimeError("Tool calls are paused."))
        if self._terminal:
            return sf.format_non_motion_receipt(
                "interrupted",
                "Episode ended",
                self._record.state["observation_id"],
                self._snapshot_state(),
                terminal=self._terminal,
            )
        return None

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Validate, then dispatch; paused or unknown-state diagnostics read the cache, and parallel child ACTs stay as submitted without defaults."""
        diagnostic = name in ("observe", "data_state", "data_read")
        with self._state_lock:
            if blocked := self._blocked(diagnostic=diagnostic):
                return blocked
            if diagnostic and (self._scheduler.paused or self.is_state_unknown):
                # The scheduler rejects paused calls before invoking the cached reader.
                reader = self._tools[name]
                try:
                    params = reader.args_schema.model_validate(input_dict, strict=True)
                    return reader(**vars(params))
                except ValueError as exc:
                    return ToolResult(data={"error": str(exc)})
        if diagnostic:
            return super().execute_tool(name, input_dict)
        args = dict(input_dict)
        if name == "parallel" and isinstance(args.get("actions"), list):
            args["actions"] = [
                dict(a) if isinstance(a, dict) else a for a in args["actions"]
            ]
        token = self._input.set({**args, "primitive": name})
        try:
            try:
                response = super().execute_tool(name, args)
            except BaseException as exc:
                if name in (*PRIMITIVES, "parallel"):
                    with self._state_lock:
                        self._mark_unknown(str(exc))
                raise
            with self._state_lock:
                if response.execution_uncertain and not self.is_state_unknown:
                    self._mark_unknown(
                        str(response.data.get("error", "Execution state unknown"))
                    )
                elif (
                    response.data.get("code") == "tool_cancelled"
                    and not self._unclean_stop_reason
                ):
                    self._unclean_stop_reason = "cancelled"
                if name in (*PRIMITIVES, "parallel") and "errors" in response.data:
                    error = str(response.data["errors"])
                    if name == "move_pose" and "xyz" in args:
                        error = sf.MOLMO_DIRECT_XYZ_ERROR
                    if name == "navigate_to" and "xy" in args:
                        error = "Molmo navigation requires target.query, not direct xy"
                    return self._argument_error(error)
            return response
        finally:
            self._input.reset(token)

    def _argument_error(self, error: str) -> ToolResult:
        return ToolResult(
            data={
                "result": {
                    "status": "argument_error",
                    "error": error,
                    "motion_attempted": False,
                },
                "state": self._snapshot_state(),
            }
        )

    def _ground(self, query: str, camera: str) -> dict:
        rec = self._record
        return sf.ground_on_step(
            rec,
            self._refs,
            camera=camera,
            cameras=observation.CAMERA_NAMES,
            molmo_client=self._molmo_client,
            query=query,
            is_still_current=lambda: self._record is rec,
            out_dtype=np.float64,
        )

    def _prepare(self, act: SimpleNamespace, result: dict) -> np.ndarray | None:
        target = getattr(act, "target", None)
        if target is None:
            return None
        point = result["grounding"] = self._ground(target.query, target.camera)
        if not point["found"]:
            result["status"] = "localization_failed"
            return None
        self._measurements.append(deepcopy(point))
        return np.asarray(point["world_xyz"]) + target.offset_xyz

    def _group(self, actions: list[dict], result: dict, progress: dict) -> None:
        children = [
            {
                "act_version": "rpent.lento.act.v1",
                "act": a,
                "status": "not_executed",
                "motion_attempted": False,
            }
            for a in actions
        ]
        result.update(
            schema="rpent.lento.parallel.v1",
            group_id=uuid.uuid4().hex,
            act_count=len(actions),
            children=children,
            collision_checked=False,
            synchronization="shared native control steps; no simultaneous-arrival guarantee",
        )
        by_role = {}
        for action in actions:
            name = action.get("primitive")
            if not isinstance(name, str) or name not in MOTION_ROLES:
                raise ValueError(
                    "parallel accepts arm/gripper, base or torso motion ACTs only"
                )
            role = MOTION_ROLES[name]
            if role in by_role:
                raise ValueError(
                    "parallel requires distinct arm, base and torso parts; no duplicate part"
                )
            args = {k: v for k, v in action.items() if k != "primitive"}
            params = self._tools[name].args_schema.model_validate(args, strict=True)
            act = SimpleNamespace(primitive=name, **vars(params))
            _validate(act, action)
            by_role[role] = act
        if (
            "arm" in by_role
            and "base" in by_role
            and by_role["base"].gripper not in ("hold", 0)
        ):
            raise ValueError(
                "parallel gripper belongs to the arm ACT; base must request hold"
            )
        result["source_observation_id"] = self._record.state["observation_id"]
        positions = {}
        for (role, act), child in zip(by_role.items(), children, strict=True):
            self.raise_if_cancelled()
            positions[role] = self._prepare(act, child)
            if child["status"] == "localization_failed":
                result.update(
                    status="localization_failed", stop_reason="preparation_failed"
                )
                return
        try:
            control = MobileArmControl(self._motion, by_role, positions)
        except (ValueError, TypeError) as exc:
            result.update(
                status="execution_failed",
                stop_reason="preparation_failed",
                error=str(exc),
            )
            return
        result.update(
            execution=progress,
            shared_step_limit=control.limit,
            gripper_owner="arm"
            if "arm" in by_role
            else "base"
            if "base" in by_role
            else "hold",
            gripper_hold_target_qpos=control.width,
            arm_reference="world" if "arm" in by_role else "moving_arm_mount",
        )
        for role, child in zip(by_role, children, strict=True):
            child["requested_steps"] = control.limits[role]
        cancelled = None
        try:
            measured = control.run(progress)
        except ToolCancelled as exc:
            if progress["pending_step"] is not None or not progress["executed_actions"]:
                raise
            # The acknowledged step has already refreshed the measured poses.
            _, measured = control.measure()
            cancelled = exc
        for role, child in zip(by_role, children, strict=True):
            child.update(measured[role])
            complete = child["reached"]
            if by_role[role].primitive == "set_gripper":
                child["pose_hold_reached"] = child.pop("reached")
                child["commands_completed"] = (
                    progress["executed_actions"] >= child["requested_steps"]
                )
                complete = complete and child["commands_completed"]
            child["status"] = "completed" if complete else "execution_failed"
        if cancelled is not None:
            raise cancelled
        ok = all(c["status"] == "completed" for c in children) and (
            "arm" in by_role or control.arm_hold["reached"]
        )
        if len(actions) == 1:
            progress.update(
                measured["torso"], control_steps=progress["executed_actions"], ok=ok
            )
        result.update(
            status="completed" if ok else "execution_failed",
            stop_reason="environment_terminal"
            if progress["episode_terminal"]
            else "goals_reached"
            if ok
            else "motion_stalled"
            if any(c.get("stalled") for c in children)
            else "control_budget_exhausted",
        )

    def _run(
        self, act: SimpleNamespace, raw: dict, result: dict, progress: dict
    ) -> None:
        name = act.primitive
        if name == "parallel" or name == "move_torso":
            self._group(act.actions if name == "parallel" else [raw], result, progress)
            return
        if name == "ground":
            point = self._ground(act.query, act.camera)
            result.update(
                point, status="completed" if point["found"] else "localization_failed"
            )
            return
        if name == "finish":
            success = self._native_verdict()
            accepted = act.status != "success" or success
            result.update(
                status="completed" if accepted else "task_not_complete",
                task_success=success,
                finish_requested=act.status,
                summary=act.summary,
            )
            if accepted:
                self._terminal = sf.format_terminal_record(
                    stop_reason="finish_requested",
                    status=act.status,
                    summary=act.summary,
                )
            return
        xyz = self._prepare(act, result)
        if result.get("status") == "localization_failed":
            return
        started = time.perf_counter()
        if name == "move_base":
            args = {
                "relative_delta": list(act.relative_delta),
                "steps": act.steps,
                "gripper": act.gripper,
            }
            try:
                control = MobileArmControl(self._motion, {"base": act}, {})
            except (ValueError, TypeError) as exc:
                result.update(
                    status="execution_failed",
                    stop_reason="preparation_failed",
                    error=str(exc),
                )
                return
            execution = control.run(progress)["base"]
        elif name == "navigate_to":
            args = {
                "xy": xyz[:2].tolist(),
                "tol": act.tol,
                "max_steps": act.max_steps,
                "gripper": act.gripper,
            }
            execution = self._motion.navigate(act, xyz, progress)
        else:
            execution = self._motion.arm(act, xyz, progress)
            args = execution.pop("native_arguments")
        result.update(
            status="completed" if execution["ok"] else "execution_failed",
            native_tool=name,
            native_arguments=args,
            execution=execution,
            control_s=time.perf_counter() - started,
            motion_attempted=True,
        )

    def _mark_unknown(self, summary: str) -> None:
        self._unclean_stop_reason = "execution_state_unknown"
        self._terminal = sf.format_terminal_record(
            stop_reason=self._unclean_stop_reason, status="failure", summary=summary
        )

    def _unknown(self, error: Exception, result: dict, progress: dict) -> ToolResult:
        self._mark_unknown(str(error))
        result.update(
            status="infrastructure_error",
            error=str(error),
            stop_reason=self._unclean_stop_reason,
        )
        result.update(
            motion_attempted=progress["attempted_actions"] > 0,
            executed_control_steps=progress["executed_actions"],
        )
        for child in result.get("children", []):
            child.update(
                status="infrastructure_error",
                motion_attempted=result["motion_attempted"],
                executed_steps=progress["executed_actions"],
            )
        return ToolResult(
            data={"result": result, **self._terminal}, execution_uncertain=True
        )

    def _dispatch(self, name: str, fields: dict) -> ToolResult:
        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            act = SimpleNamespace(
                primitive=name, **{k: v for k, v in fields.items() if k != "self"}
            )
            raw = self._input.get() or vars(act)
            try:
                _validate(act, raw)
            except ValueError as exc:
                return self._argument_error(str(exc))
            started = time.perf_counter()
            result = {"motion_attempted": False}
            progress = {
                "pending_step": None,
                "attempted_actions": 0,
                "executed_actions": 0,
            }
            committed = False
            error = None
            try:
                self.raise_if_cancelled()
                self._run(act, raw, result, progress)
                self.raise_if_cancelled()
                result["motion_attempted"] |= progress["attempted_actions"] > 0
                if result["motion_attempted"]:
                    for child in result.get("children", []):
                        child.update(
                            motion_attempted=True,
                            executed_steps=progress["executed_actions"],
                        )
                    self._capture(raw, result)
                    committed = True
                    self._refresh_task_feedback()
                    self._publish_step(self._record)
                    self._refresh_semantic_map(result)
                self.raise_if_cancelled()
            except ToolCancelled as exc:
                if progress["pending_step"] is not None:
                    return self._unknown(exc, result, progress)
                self._unclean_stop_reason = "cancelled"
                interrupted = {
                    "status": "interrupted",
                    "stop_reason": "cancelled",
                    "interrupted": True,
                    "motion_attempted": progress["attempted_actions"] > 0,
                    "executed_control_steps": progress["executed_actions"],
                    "requested_control_steps": progress.get("requested_actions", 0),
                    "control_steps_delta": progress["executed_actions"],
                }
                if interrupted["motion_attempted"]:
                    for child in result.get("children", []):
                        child.update(
                            motion_attempted=True,
                            executed_steps=progress["executed_actions"],
                        )
                        if child["status"] != "completed":
                            child["status"] = "interrupted"
                try:
                    if not committed:
                        # Record the final outcome; the receipt keeps its key order.
                        self._capture(raw, result, {**result, **interrupted})
                        self._refresh_task_feedback()
                        self._publish_step(self._record)
                    self._map_refresh_pending = True
                except Exception as capture_error:
                    receipt = self._unknown(capture_error, result, progress)
                    receipt.data.update(
                        sf.cancelled_result(exc, state_certain=False).data
                    )
                    return receipt
                error = exc
                result.update(interrupted)
            except (ValueError, TypeError) as exc:
                if progress["attempted_actions"] or result["motion_attempted"]:
                    return self._unknown(exc, result, progress)
                result.update(status="argument_error", error=str(exc))
            except Exception as exc:
                return self._unknown(exc, result, progress)
            for child in result.get("children", []):
                if result["motion_attempted"]:
                    child["observation_id"] = result["observation_id"]
            result["elapsed_s"] = time.perf_counter() - started
            if name == "ground" and result.get("found"):
                self._measurements.append(deepcopy(result))
            self._actions_executed += result.get("act_count", 1)
            self._feedback.append(
                {
                    "act": deepcopy(raw),
                    "result": {
                        k: v
                        for k, v in result.items()
                        if k
                        not in {
                            "robot",
                            "control_s",
                            "boundary_observation_s",
                            "semantic_refresh_s",
                        }
                    },
                }
            )
            state = self._snapshot_state()
            if state["environment_terminal"] and not error:
                ok = state["task_success"]
                self._terminal = sf.format_terminal_record(
                    stop_reason="native_task_success" if ok else "environment_terminal",
                    status="success" if ok else "failure",
                    summary="RoboCasa episode ended.",
                )
            payload = {"result": result, "state": state, **self._terminal}
            if error:
                payload.update(sf.cancelled_result(error).data)
            return ToolResult(data=payload)

    def _native_verdict(self) -> bool:
        status = self._env.task_status()
        if (
            status["episode_id"] != self._episode_id
            or type(status["task_success"]) is not bool
        ):
            raise RuntimeError(
                "Expected native success for the active RoboCasa episode"
            )
        return status["task_success"]

    def solved(self) -> bool | None:
        """Seal the live native result only while the execution state is certain."""
        with self._state_lock:
            if self._unclean_stop_reason:
                return None
            if self._sealed_verdict is None and not self._closed:
                try:
                    self._sealed_verdict = self._native_verdict()
                except Exception as exc:
                    logger.error("RoboCasa scoring failed: %s", exc)
                    self._mark_unknown(str(exc))
            return self._sealed_verdict

    def evaluation_metrics(self, *, success: bool | None = None) -> dict:
        """Report interruption evidence to the stop eligibility check."""
        return {
            "episode_id": self._episode_id,
            "actions_executed": self._actions_executed,
            "execution_interrupted": bool(self._unclean_stop_reason),
            "unclean_stop_reason": self._unclean_stop_reason,
        }

    def get_env_state(
        self, *, command: dict, result: dict, elapsed_s: float
    ) -> ToolResult:
        """Refresh a host-requested observation outside the motion loop."""
        with self._state_lock:
            if self._unclean_stop_reason or self._closed or self._terminal:
                return ToolResult(data={"_skipped": True})
            try:
                self._capture(command, result)
                self._refresh_task_feedback()
            except Exception as exc:
                self._mark_unknown(str(exc))
                raise RuntimeError("Failed to refresh RoboCasa observation") from exc
            self._refresh_semantic_map(result)
            return ToolResult(data={"state": self._snapshot_state()})

    def refresh_observation_for_replan(self) -> bool:
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        with self._state_lock:
            if self._images is None:
                self._images = observation.encode_camera_images(
                    self._record.state["observation_id"],
                    {k: v["rgb"] for k, v in self._arrays.items()},
                )
            return deepcopy(self._images[0]), list(self._images[1])

    def close(self) -> None:
        self._closed = True
        super().close()

    @tool
    def finish(
        self,
        status: Annotated[
            Literal["success", "stuck"],
            Field(
                description="success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains."
            ),
        ],
        summary: str,
    ) -> ToolResult:
        """Request completion subject to native task verification."""
        return self._dispatch("finish", locals())

    @tool
    def ground(
        self, query: Annotated[str, Field(min_length=1)], camera: Camera = "agentview"
    ) -> ToolResult:
        """Measure a visible surface point in a cached RGB-D image."""
        return self._dispatch("ground", locals())

    @tool
    def move_base(
        self,
        relative_delta: Annotated[
            Vector,
            Field(
                description="Measured displacement [forward meters, lateral meters, yaw radians] in the STARTING base frame, not world and not raw velocities."
            ),
        ],
        steps: Steps = 80,
        gripper: Grip = "hold",
    ) -> ToolResult:
        """Move relative to the initial base frame."""
        return self._dispatch("move_base", locals())

    @tool
    def move_delta(
        self,
        dxyz: Vector = (0.0, 0.0, 0.0),
        rotation_vector_world: Annotated[
            Vector | None,
            Field(
                description="Relative world-axis rotation vector, radians; left multiplied onto execution-start native TCP orientation."
            ),
        ] = None,
        ori_tol: Positive | None = None,
        gripper: Grip = "hold",
        max_steps: Steps = 120,
        step_clip: Positive = 0.008,
        tol: Positive = 0.003,
        arm: Literal["right"] | None = None,
    ) -> ToolResult:
        """Apply a world-frame TCP displacement and rotation."""
        return self._dispatch("move_delta", locals())

    @tool
    def move_pose(
        self,
        target: Surface | None = None,
        quaternion_xyzw: Annotated[
            Quat | None,
            Field(
                description="Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target."
            ),
        ] = None,
        gripper: Grip = "hold",
        max_steps: Steps | None = None,
        tol: Positive = 0.012,
        step_clip: Positive | None = None,
        ori_tol: Positive | None = None,
        arm: Literal["right"] | None = None,
    ) -> ToolResult:
        """Track a measured surface target or absolute orientation."""
        return self._dispatch("move_pose", locals())

    @tool
    def move_torso(
        self,
        position_m: Annotated[
            float | None,
            Field(
                description="Absolute torso prismatic joint position in meters, NOT world height. Use robot.torso.limits_m."
            ),
        ] = None,
        delta_m: Annotated[
            float | None,
            Field(
                description="Relative torso joint displacement in meters from execution start; positive raises the torso."
            ),
        ] = None,
        tol: Positive = 0.003,
        max_steps: Steps = 120,
    ) -> ToolResult:
        """Track an absolute or relative torso joint target."""
        return self._dispatch("move_torso", locals())

    @tool
    def navigate_to(
        self,
        target: Surface | None = None,
        tol: Positive = 0.2,
        max_steps: Steps = 300,
        gripper: Grip = "hold",
    ) -> ToolResult:
        """Drive toward a visible free-floor point."""
        return self._dispatch("navigate_to", locals())

    @tool
    def set_gripper(
        self, gripper: float, steps: Steps = 5, arm: Literal["right"] | None = None
    ) -> ToolResult:
        """Issue a timed finger command."""
        return self._dispatch("set_gripper", locals())

    @tool
    def parallel(
        self,
        actions: Annotated[
            list[dict],
            Field(min_length=2, max_length=3, description=PARALLEL_DESCRIPTION),
        ],
    ) -> ToolResult:
        """Compose distinct arm, base and torso goals in one control stream."""
        return self._dispatch("parallel", locals())

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: eef_position_world_m float[3] in world meters; eef_quaternion_xyzw float[4]; gripper_qpos_m finger joint positions in meters, not opening width; control_steps int or None.
        robot.contact: dict: available bool. When available, contacts.left/right are lists of {token: str, world_contact_xyz: float[3] in world meters, normal_force_n: float}. Tokens are not semantic-map IDs. These simulator pad readings do not prove stable possession; unavailable does not mean no contact.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        robot.base: Measured mobile base pose: position_world_m float[3], quaternion_xyzw float[4]. navigate_to uses its world XY. world_from_arm_base is a separate 4x4 arm-base transform, not the mobile base pose.
        robot.torso: dict: available bool; position_m float, velocity_m_s float, limits_m float[2]. Prismatic joint coordinate in meters, not world height; positive raises torso. Unavailable means no usable torso telemetry. Same observation ID as the snapshot.
        task_feedback: Optional dict (present on registered tasks): reviewed native condition results (satisfied, not_satisfied, unknown, regressed, newly_satisfied, counters, diagnostic_conditions, instruction). Never replaces native task_success.
        task_progress: Optional dict (present alongside task_feedback): flat map of reviewed condition booleans and counter values.
        """
        with self._state_lock:
            return self._blocked(diagnostic=True) or ToolResult(
                data=self._snapshot_state()
            )

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state."""
        with self._state_lock:
            return self._blocked(diagnostic=True) or ToolResult(
                data=self._refs.read_wire(ref)
            )

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return the current RGB views and start a new observation reference scope."""
        with self._state_lock:
            if blocked := self._blocked(diagnostic=True):
                return blocked
            if not self._scheduler.paused and not self.is_state_unknown:
                if self._map_refresh_pending:
                    self._refresh_semantic_map({})
                self._refs.clear(keep_step=self._record.step_idx)
            metas, pngs = self.snapshot_observation_images()
            return ToolResult(
                data={
                    "state": self._snapshot_state(),
                    "images": metas,
                    **(self._terminal if self.is_state_unknown else {}),
                },
                images=pngs,
                execution_uncertain=self.is_state_unknown,
            )
