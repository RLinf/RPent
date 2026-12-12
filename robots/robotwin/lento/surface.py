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

"""RoboTwin Lento tools and observation boundaries."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES
from components.tools.lento import (
    ParallelAdapter,
    ParallelOutcome,
    populate_cancelled_parallel_children,
    populate_parallel_children,
    run_parallel_group,
)
from components.tools.lento import (
    state_format as sf,
)
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from robots.robotwin.lento.contracts import (
    PRIMITIVES,
    Arm,
    Camera,
    Grip,
    Positive,
    Quaternion,
    Query,
    RotationVector,
    Steps,
    Surface,
    Vector,
    argument_message,
    motion_action,
    validate_grip,
)
from robots.robotwin.lento.motion import NativeMotion
from robots.robotwin.lento.observation import (
    camera_arrays,
    map_observation,
    robot_state,
)
from robots.robotwin.primitives import RoboTwinPrimitives
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, StepRecord
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger("robotwin.lento")
_UNKNOWN = "execution_state_unknown"
_ACTS = (*PRIMITIVES, "parallel")


class LentoRoboTwinToolkit(Toolkit):
    """Serialize native actions and commit exactly one observation per motion."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        default_arm: Arm,
        state_output_dir: Path | str,
    ) -> None:
        self._env = runtime_kwargs["env"]
        self._task = self._env.get_task_language()
        self._molmo = runtime_kwargs["molmo_client"]
        frontend = runtime_kwargs.get("semantic_map_frontend")
        self._map = SemanticMap(frontend) if frontend is not None else None
        self._map_error = None
        self._default_arm = default_arm
        self._primitives = RoboTwinPrimitives(
            env=self._env,
            seed=runtime_kwargs["seed"],
            check_cancelled=self.raise_if_cancelled,
        )
        self._motion = NativeMotion(self._primitives, default_arm)
        self._state_lock = threading.RLock()
        self._stop_reason = None
        self._verdict = None
        self._measurements = []
        self._published = 0
        self._feedback = []
        self._actions = 0
        self._refs = sf.StepArtifactRefs(max_bytes=256 * 1024 * 1024)
        self._acts_since_observe = False
        self._episode_id = None
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(Path(state_output_dir)),
            memory=None,
            action_model_available=False,
        )
        self.add_tools(iter_tools(self))
        self._capture({"action": "init"}, {})

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        return self._stop_reason == _UNKNOWN

    def _capture(self, command: dict[str, Any], result: dict[str, Any]) -> None:
        started = time.perf_counter()
        raw = self._env.sensor_snapshot()
        if self._episode_id is not None and raw["episode_id"] != self._episode_id:
            raise RuntimeError("RoboTwin episode changed during capture")
        arrays = camera_arrays(raw)
        self._refs.check_capacity(
            sum(a.nbytes for view in arrays.values() for a in view.values())
        )
        robot = robot_state(raw["robot"]["model"], self._default_arm)
        state = {
            "episode_id": raw["episode_id"],
            "observation_id": raw["observation_id"],
            "robot": robot,
            "capture_s": time.perf_counter() - started,
        }
        with self.state.record_step(
            state=state,
            command=command,
            result=result,
            elapsed_s=state["capture_s"],
            terminated=self._env.terminated,
            truncated=self._env.truncated,
            extras={"task_language": self._task},
        ) as step:
            for cam, view in arrays.items():
                if self.state.save(f"{cam}_rgb.png", view["rgb"]) is None:
                    raise OSError(f"failed to save {cam}_rgb.png")
        record = self.state.get(step)
        self._refs.put_step(step, arrays)
        self._record = record
        # One attribute, so observer threads never pair an ID with other pixels.
        self._frame = (raw["observation_id"], arrays)
        self._episode_id = raw["episode_id"]
        result.update(
            boundary_observation_s=time.perf_counter() - started,
            robot=robot,
            observation_id=raw["observation_id"],
        )
        if self._map is not None:
            try:
                self._map.refresh(map_observation(state, arrays))
                self._map_error = None
                result["semantic_refresh_s"] = self._map.last_timing["refresh_s"]
            except ToolCancelled:
                raise
            except Exception as exc:
                self._map_error = result["map_error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("Semantic map refresh failed: %s", exc)

    def _snapshot(self) -> dict[str, Any]:
        state = self._record.state
        oid = state["observation_id"]
        return {
            "schema": sf.STATE_SCHEMA,
            "task": self._task,
            "available_primitives": list(PRIMITIVES),
            "pointing_mode": "molmo",
            "observation_id": oid,
            "robot": deepcopy(state["robot"]),
            "semantic_map": format_semantic_map_view(self._map, oid, self._map_error),
            "measurements": deepcopy(self._measurements),
            "actions_executed": self._actions,
            "task_success": bool(self._env.terminated),
            "step_feedback": deepcopy(self._feedback),
            "observation_refs": self._refs.refs_for_step(
                self._record, ROBOTWIN_CAMERA_NAMES
            ),
            "environment_terminal": bool(self._env.terminated or self._env.truncated),
        }

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Encode the same RGB arrays advertised to the Python cell."""
        if self.is_state_unknown:
            return [], []
        oid, arrays = self._frame
        meta, pngs = [], []
        for cam, view in arrays.items():
            meta.append(
                {
                    "camera": cam,
                    "label": f"Current camera: {cam}",
                    "observation_id": oid,
                    "width": 512,
                    "height": 512,
                }
            )
            pngs.append(sf.encode_png_bytes(view["rgb"]))
        return meta, pngs

    def _native_success(self) -> bool:
        verdict = self._env.task_status()
        if (
            verdict["episode_id"] != self._episode_id
            or not verdict["physics_unchanged"]
        ):
            raise RuntimeError("RoboTwin verdict does not match the paused episode")
        self._verdict = verdict
        return verdict["task_success"] is True

    def solved(self) -> bool | None:
        """Read the native predicate only for a known, uninterrupted episode."""
        with self._state_lock:
            if self._stop_reason in ("cancelled", _UNKNOWN):
                return None
            return self._native_success()

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        """Retain the evaluator evidence separately from planner finish requests."""
        return {
            "task_status": self._verdict if success is not None else None,
            "actions_executed": self._actions,
            "native_actions": self._primitives.native_actions,
            "execution_interrupted": self._stop_reason in ("cancelled", _UNKNOWN),
        }

    def _terminal(self) -> dict[str, Any]:
        reason = self._stop_reason
        return sf.format_terminal_record(
            stop_reason=reason,
            status="success" if reason == "native_task_success" else "stuck",
            summary=reason,
        )

    def _blocked(self, name: str) -> ToolResult | None:
        if self._scheduler.closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if (
            self._stop_reason is None
            and not self._scheduler.paused
            and name != "finish"
            and (self._env.terminated or self._env.truncated)
        ):
            self._stop_reason = (
                "native_task_success"
                if self._native_success()
                else "environment_terminal"
            )
        if self._stop_reason and self._stop_reason != "cancelled":
            return sf.format_non_motion_receipt(
                "infrastructure_error" if self.is_state_unknown else "interrupted",
                "RoboTwin episode is stopped",
                self._record.state["observation_id"],
                self._snapshot(),
                terminal=self._terminal(),
                uncertain=self.is_state_unknown,
            )
        if self._scheduler.paused or self._stop_reason == "cancelled":
            return sf.cancelled_result(RuntimeError("Tool calls are paused."))
        return None

    def resume_calls(self) -> None:
        """Resume only after a confirmed cancellation boundary."""
        with self._state_lock:
            super().resume_calls()
            if self._stop_reason == "cancelled":
                self._stop_reason = None

    def refresh_observation_for_replan(self) -> bool:
        """Capture the next cell's starting frame after an observer interrupt."""
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def _argument_error(self, message: str) -> ToolResult:
        return ToolResult(
            data={
                "result": {
                    "status": "argument_error",
                    "error": message,
                    "motion_attempted": False,
                },
                "state": self._snapshot(),
            }
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Allow cached diagnostics during a pause without reopening admission."""
        if name in ("observe", "data_read", "data_state"):
            with self._state_lock:
                if not self._scheduler.closed and (
                    self._scheduler.paused or self.is_state_unknown
                ):
                    reader = self._tools[name]
                    try:
                        params = reader.args_schema.model_validate(
                            input_dict, strict=True
                        )
                        return reader(**dict(params))
                    except ValueError as exc:
                        return ToolResult(data={"error": str(exc)})
            return super().execute_tool(name, input_dict)
        if name not in _ACTS:
            return super().execute_tool(name, input_dict)
        with self._state_lock:
            if blocked := self._blocked(name):
                return blocked
        result = super().execute_tool(name, input_dict)
        with self._state_lock:
            if result.execution_uncertain:
                self._stop_reason = _UNKNOWN
            if "errors" in result.data:
                if blocked := self._blocked(name):
                    return blocked
                return self._argument_error(
                    argument_message(name, input_dict, self._tools[name].args_schema)
                )
        return result

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Record submitted arguments before the host projects the cell history."""
        with self._state_lock:
            return self._record_result(command, result)

    def _record_result(
        self, command: dict[str, Any], result: dict[str, Any]
    ) -> ToolResult:
        name = command["action"]
        if name == "refresh_observation":
            if self._stop_reason:
                return ToolResult(data={"_skipped": True})
            self._refs.clear(keep_step=self._record.step_idx)
            try:
                self._capture(command, {})
            except Exception:
                self._stop_reason = _UNKNOWN
                raise
            return ToolResult(data={"state": self._snapshot()})
        if "state" in result or "result" not in result:
            return ToolResult(data=result)
        receipt = result["result"]
        act = {k: v for k, v in command.items() if k != "action"}
        if receipt["status"] == "argument_error" and name != "parallel":
            return self._argument_error(
                argument_message(
                    name, act, self._tools[name].args_schema, message=receipt["error"]
                )
            )
        # A rejected group still has a two-ACT receipt in student history.
        self._acts_since_observe = True
        self._actions += receipt.get("act_count", 1)
        act["primitive"] = name
        filtered = {
            k: v
            for k, v in receipt.items()
            if k
            not in (
                "robot",
                "control_s",
                "boundary_observation_s",
                "semantic_refresh_s",
            )
        }
        self._feedback.append(deepcopy({"act": act, "result": filtered}))
        result["state"] = self._snapshot()
        return ToolResult(data=result, execution_uncertain=self.is_state_unknown)

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._published:
            super()._publish_step(record)
            self._published = record.step_idx

    def _ground(self, query: str, camera: str) -> dict[str, Any]:
        record = self._record
        point = sf.ground_on_step(
            record,
            self._refs,
            camera=camera,
            cameras=ROBOTWIN_CAMERA_NAMES,
            molmo_client=self._molmo,
            query=query,
            is_still_current=lambda: self._record is record,
            out_dtype=np.float64,
        )
        self.raise_if_cancelled()
        if point["found"]:
            self._measurements.append(point)
        return point

    def _child(self, raw: Mapping[str, Any]) -> SimpleNamespace:
        name = raw["primitive"]
        args = {k: v for k, v in raw.items() if k != "primitive"}
        schema = self._tools[name].args_schema
        try:
            params = schema.model_validate(args, strict=True)
        except ValueError as exc:
            raise ValueError(argument_message(name, args, schema)) from exc
        # Reject both children before the other arm can request a plan.
        validate_grip(params.gripper)
        try:
            return motion_action(name, **dict(params))
        except ValueError as exc:
            raise ValueError(
                argument_message(name, args, schema, message=str(exc))
            ) from exc

    def _parallel(self, actions: list[dict[str, Any]]) -> ParallelOutcome:
        adapter = ParallelAdapter(
            validate_child=self._child,
            group_state=self._motion.group_state,
            ground_target=lambda t: self._ground(t.query, t.camera),
            prepare_gripper=self._motion.prepare_gripper,
            prepare_motion=self._motion.prepare_motion,
            apply_parallel_updates=self._primitives.execute_qpos_updates,
            completion_fields=self._primitives.completion_fields,
            raise_if_cancelled=self.raise_if_cancelled,
        )
        return run_parallel_group(
            actions,
            adapter,
            source_observation_id=self._record.state["observation_id"],
        )

    def _single(
        self, act: SimpleNamespace, progress: dict[str, Any], result: dict[str, Any]
    ) -> None:
        xyz = None
        if act.primitive == "move_pose" and act.target is not None:
            point = result["grounding"] = self._ground(
                act.target.query, act.target.camera
            )
            if not point["found"]:
                result.update(status="localization_failed", motion_attempted=False)
                return
            xyz = np.asarray(point["world_xyz"]) + act.target.offset_xyz
        started = time.perf_counter()
        result["motion_attempted"] = True
        validate_grip(act.gripper)
        args, raw = self._motion.execute(act, xyz, progress)
        result.update(
            status="completed" if raw["ok"] else "execution_failed",
            native_tool=act.primitive,
            native_arguments=args,
            execution=raw,
            control_s=time.perf_counter() - started,
            motion_attempted=True,
        )

    def _run(self, name: str, **values: Any) -> ToolResult:
        with self._state_lock:
            if blocked := self._blocked(name):
                return blocked
            return self._motion_result(name, values)

    def _motion_result(self, name: str, values: dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        result = {}
        progress = {}
        cancelled = None
        ctx = None
        try:
            if name == "parallel":
                outcome = self._parallel(values["actions"])
                result, ctx, cancelled = (
                    outcome.group_result,
                    outcome.context,
                    outcome.cancelled_exc,
                )
                if ctx:
                    progress = ctx.execution
            else:
                self._single(motion_action(name, **values), progress, result)
            self.raise_if_cancelled()
        except ToolCancelled as exc:
            cancelled = exc
            result["motion_attempted"] = progress.get("attempted_actions", 0) > 0
        except (ValueError, TypeError) as exc:
            result.update(
                status="execution_failed"
                if result.get("motion_attempted")
                else "argument_error",
                error=str(exc),
            )
        except Exception as exc:
            result.update(
                status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
            )
        self._primitives.native_actions += progress.get("executed_actions", 0)
        pending = progress.get("pending_step") is not None
        result.setdefault("motion_attempted", progress.get("attempted_actions", 0) > 0)
        if pending:
            self._stop_reason = _UNKNOWN
        elif result["motion_attempted"] or cancelled:
            try:
                command = {"action": name, **values}
                if name == "move_pose" and values["target"] is not None:
                    command["target"] = values["target"].model_dump(mode="json")
                self._capture(command, result)
                self.raise_if_cancelled()
                if not cancelled:
                    if self._native_success():
                        self._stop_reason = "native_task_success"
                    elif self._env.terminated or self._env.truncated:
                        self._stop_reason = "environment_terminal"
            except ToolCancelled as exc:
                cancelled = exc
                if "robot" not in result:
                    self._stop_reason = _UNKNOWN
            except Exception as exc:
                result.update(
                    error=f"boundary capture failed: {type(exc).__name__}: {exc}"
                )
                self._stop_reason = _UNKNOWN
        data = {}
        if cancelled:
            if not self._stop_reason:
                self._stop_reason = "cancelled"
            result.update(
                status="interrupted",
                interrupted=True,
                error=str(cancelled),
                stop_reason=self._stop_reason,
            )
            data.update(code="tool_cancelled", error=str(cancelled), interrupted=True)
        if self.is_state_unknown:
            result.update(status="infrastructure_error", stop_reason=_UNKNOWN)
        if ctx and (cancelled or self.is_state_unknown):
            populate_cancelled_parallel_children(
                ctx,
                result,
                cancel_obs_id=self._record.state["observation_id"],
                robot_arms={}
                if self.is_state_unknown
                else self._record.state["robot"]["arms"],
                has_pending_step=self.is_state_unknown,
            )
        elif ctx and result["motion_attempted"]:
            populate_parallel_children(ctx, result)
        if self._stop_reason and self._stop_reason != "cancelled":
            data.update(self._terminal())
        result["elapsed_s"] = time.perf_counter() - started
        return ToolResult(
            data={"result": result, **data}, execution_uncertain=self.is_state_unknown
        )

    @tool
    def move_pose(
        self,
        target: Surface | None = None,
        quaternion_xyzw: Quaternion = None,
        gripper: Grip = "hold",
        max_steps: Steps | None = None,
        tol: Positive = 0.012,
        step_clip: Positive | None = None,
        ori_tol: Positive | None = None,
        arm: Arm | None = None,
    ) -> ToolResult:
        """Move one native TCP to a grounded position or an absolute world orientation."""
        return self._run(
            "move_pose",
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            step_clip=step_clip,
            ori_tol=ori_tol,
            arm=arm,
        )

    @tool
    def move_delta(
        self,
        dxyz: Vector = (0.0, 0.0, 0.0),
        rotation_vector_world: RotationVector = None,
        ori_tol: Positive | None = None,
        gripper: Grip = "hold",
        max_steps: Steps = 120,
        step_clip: Positive = 0.008,
        tol: Positive = 0.003,
        arm: Arm | None = None,
    ) -> ToolResult:
        """Move one TCP relative to the measured pose in world coordinates."""
        return self._run(
            "move_delta",
            dxyz=dxyz,
            rotation_vector_world=rotation_vector_world,
            ori_tol=ori_tol,
            gripper=gripper,
            max_steps=max_steps,
            step_clip=step_clip,
            tol=tol,
            arm=arm,
        )

    @tool
    def set_gripper(
        self, gripper: sf.FiniteFloat, steps: Steps = 5, arm: Arm | None = None
    ) -> ToolResult:
        """Set the selected gripper, preserving the current target for zero."""
        return self._run("set_gripper", gripper=gripper, steps=steps, arm=arm)

    @tool
    def parallel(self, actions: list[dict[str, Any]]) -> ToolResult:
        """Plan one action per arm against a common start and execute jointly."""
        return self._run("parallel", actions=actions)

    @tool(uncertain_on_error=False)
    def ground(self, query: Query, camera: Camera = "head") -> ToolResult:
        """Locate a visible point using the current cached camera."""
        with self._state_lock:
            if blocked := self._blocked("ground"):
                return blocked
            started = time.perf_counter()
            try:
                point = self._ground(query, camera)
            except ToolCancelled:
                raise
            except Exception as exc:
                # Same receipt as move_pose(target=...) when grounding fails.
                return ToolResult(
                    data={
                        "result": {
                            "status": "infrastructure_error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "motion_attempted": False,
                            "elapsed_s": time.perf_counter() - started,
                        }
                    }
                )
            point.update(
                status="completed" if point["found"] else "localization_failed",
                motion_attempted=False,
                elapsed_s=time.perf_counter() - started,
            )
            return ToolResult(data={"result": point})

    @tool
    def finish(self, status: Literal["success", "stuck"], summary: str) -> ToolResult:
        """Request completion subject to the native task verdict."""
        with self._state_lock:
            if blocked := self._blocked("finish"):
                return blocked
            started = time.perf_counter()
            success = self._native_success()
            accepted = success or status == "stuck"
            result = {
                "status": "completed" if accepted else "task_not_complete",
                "task_success": success,
                "finish_requested": status,
                "summary": summary,
                "motion_attempted": False,
                "elapsed_s": time.perf_counter() - started,
            }
            data = {"result": result}
            if accepted:
                self._stop_reason = (
                    "native_task_success" if success else "finish_requested"
                )
                data.update(self._terminal(), summary=summary)
            return ToolResult(data=data)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Expose the current capture to the stateless host and renew cell-local references."""
        with self._state_lock:
            if self.is_state_unknown:
                return ToolResult(
                    data={"state": self._snapshot(), "images": [], **self._terminal()},
                    execution_uncertain=True,
                )
            if self._acts_since_observe and not self._scheduler.paused:
                self._refs.clear(keep_step=self._record.step_idx)
                self._acts_since_observe = False
            meta, pngs = self.snapshot_observation_images()
            return ToolResult(
                data={"state": self._snapshot(), "images": meta},
                images=pngs,
            )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: selected_arm is the configured default (left/right); arms.left and arms.right each contain eef_position_world_m float[3] in world meters, eef_quaternion_xyzw float[4] (WORLD-from-native-TCP), gripper_qpos_m list[float], native_gripper_target float and contact dict. Top-level pose/contact fields alias the selected arm, not the last commanded arm. For arm-specific feedback always index robot.arms[arm]. control_steps counts named-joint controls; it is not the native action budget.
        robot.contact: Per-arm contact has available bool and contacts dict or None. These are raw simulated finger measurements, not a holding verdict. Unavailable is not no contact; do not assume the LIBERO token schema.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        """
        with self._state_lock:
            return ToolResult(data=self._snapshot())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state."""
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    def close(self) -> None:
        """Drain in-flight calls before releasing the environment client."""
        super().close()
        self._env.close()
