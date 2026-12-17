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

"""RoboDojo Lento actions and committed RGB-D state."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, ValidationError

from components.tools.lento import parallel as dual
from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, StepRecord
from rpent.stateless.contracts import DEFAULT_MAX_DATA_BYTES
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded
from rpent.utils.logging import get_logger, get_output_dir

from . import contracts as _c
from . import motion
from .prompts import LENTO_PRIMITIVE_NAMES

logger = get_logger(__name__)
_GRIP_DESC = "-1 opens, +1 closes, 0 preserves the previous gripper control target."
_QUAT_DESC = "World-from-nominal-TCP quaternion [x,y,z,w]; +Z approaches and the jaws open along Y."
_ROTVEC_DESC = "World-axis rotation vector in radians, left-multiplied onto the measured TCP orientation. With zero dxyz the target TCP position stays fixed."
_FIN_DESC = "success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains."
_QuatOpt = Annotated[_c.Quat4 | None, Field(description=_QUAT_DESC)]
_RotVecOpt = Annotated[_c.Vector3 | None, Field(description=_ROTVEC_DESC)]
_GripCmd = Annotated[_c.StrictGripCommand, Field(description=_GRIP_DESC)]
_GripVal = Annotated[_c.StrictGripFloat, Field(description=_GRIP_DESC)]
_FinStatus = Annotated[Literal["success", "stuck"], Field(description=_FIN_DESC)]


class LentoRoboDojoToolkit(Toolkit):
    """Expose X5 motion and cached diagnostics to stateless Python cells."""

    _act_tool_names = frozenset((*LENTO_PRIMITIVE_NAMES, "parallel"))
    _cameras = motion.CAMERA_NAMES

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        default_arm: _c.ArmName = "right",
        state_output_dir: Path | str | None = None,
    ) -> None:
        self._env = runtime_kwargs["env"]
        self._molmo_client = runtime_kwargs["molmo_client"]
        self._default_arm = default_arm
        self._task_language = self._env.get_task_language()
        self._motion = motion.X5Motion(self._env, self.raise_if_cancelled)
        self._parallel = dual.ParallelAdapter(
            validate_child=_c.PARALLEL_CHILD.validate_python,
            group_state=lambda: self._motion.model,
            ground_target=lambda target: self._ground(
                self._record, target.query, target.camera
            ),
            prepare_gripper=self._motion.prepare_gripper,
            prepare_motion=self._motion.prepare_motion,
            apply_parallel_updates=self._motion.apply_updates,
            completion_fields=self._completion_fields,
            raise_if_cancelled=self.raise_if_cancelled,
        )
        self._state_lock = threading.RLock()
        self._acts_since_observe = self._map_refresh_pending = False
        self._terminal: dict[str, Any] = {}
        self._unclean_stop_reason: str | None = None
        self._sealed_verdict: dict[str, Any] | None = None
        self._scoring_error: str | None = None
        self._map_error: str | None = None
        self._actions_executed = 0
        self._measurements: list[dict[str, Any]] = []
        self._refs = sf.StepArtifactRefs(max_bytes=DEFAULT_MAX_DATA_BYTES)
        frontend = runtime_kwargs.get("semantic_map_frontend")
        self._semantic_map = SemanticMap(frontend) if frontend is not None else None
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(Path(state_output_dir or get_output_dir())),
            memory=None,
            action_model_available=False,
        )
        self._capture({"action": "init"})
        self._episode_id = self._record.state["episode_id"]
        self._last_published_step_idx = self._last_observed_step = self._record.step_idx
        self._refresh_semantic_map()
        self.add_tools(iter_tools(self))

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        return self._unclean_stop_reason == "execution_state_unknown"

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._last_published_step_idx:
            super()._publish_step(record)
            self._last_published_step_idx = record.step_idx

    def _capture(
        self,
        command: dict,
        *,
        result: dict | None = None,
        started: float | None = None,
        project: Callable[[dict], None] | None = None,
    ) -> None:
        prepared = motion.prepare_boundary_capture(self._env, self._default_arm)
        arrays = prepared["arrays"]
        state = prepared["step_state"]
        self._refs.check_capacity(
            sum(a.nbytes for cam in arrays.values() for a in cam.values())
        )
        elapsed = time.perf_counter() - started if started is not None else 0.0
        if result is not None:
            result.update(
                observation_id=state["observation_id"],
                robot=deepcopy(state["robot"]),
                episode_status=state["episode_status"],
                boundary_observation_s=state["capture_s"],
                elapsed_s=elapsed,
            )
            if project is not None:
                project(result)
        with self.state.record_step(
            state=state,
            command=command,
            result=result or {},
            elapsed_s=elapsed,
            terminated=prepared["terminated"],
            truncated=prepared["truncated"],
            extras={"task_language": self._task_language},
        ) as step:
            for name, cam in arrays.items():
                if self.state.save(f"{name}_rgb.png", cam["rgb"]) is None:
                    raise OSError(f"failed to save {name}_rgb.png")
        self._record = self.state.get(step)
        self._motion.model = prepared["model"]
        self._arrays = arrays
        self._images_cache = None
        self._refs.put_step(step, arrays)
        self._refs.refs_for_step(self._record, self._cameras)

    def _refresh_semantic_map(self, result: dict | None = None) -> None:
        if self._semantic_map is None:
            return
        self._map_refresh_pending = False
        try:
            self._semantic_map.refresh(
                motion.build_semantic_map_input(self._record.state, self._arrays)
            )
            self._map_error = None
            if result is not None:
                result["semantic_refresh_s"] = self._semantic_map.last_timing[
                    "refresh_s"
                ]
        except ToolCancelled:
            raise
        except Exception as exc:
            self._map_error = f"{type(exc).__name__}: {exc}"
            if result is not None:
                result["map_error"] = self._map_error
            logger.warning("semantic map refresh failed: %s", exc)

    def _snapshot_state(self) -> dict:
        rec = self._record
        state = rec.state
        return {
            "schema": sf.STATE_SCHEMA,
            "task": self._task_language,
            "available_primitives": list(LENTO_PRIMITIVE_NAMES),
            "pointing_mode": "molmo",
            "observation_id": state["observation_id"],
            "robot": deepcopy(state["robot"]),
            "episode_status": dict(state["episode_status"]),
            "semantic_map": format_semantic_map_view(
                self._semantic_map, state["observation_id"], self._map_error
            ),
            "measurements": deepcopy(self._measurements),
            "actions_executed": self._actions_executed,
            "task_success": state["task_success"],
            "observation_refs": self._refs.refs_for_step(rec, self._cameras),
            "environment_terminal": rec.terminated or rec.truncated,
        }

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Encode only the last committed camera frames."""
        with self._state_lock:
            if self._images_cache is None:
                metas, pngs = [], []
                for cam, frame in self._arrays.items():
                    rgb = frame["rgb"]
                    metas.append(
                        {
                            "camera": cam,
                            "label": f"Current camera: {cam}",
                            "observation_id": self._record.state["observation_id"],
                            "width": rgb.shape[1],
                            "height": rgb.shape[0],
                        }
                    )
                    pngs.append(sf.encode_png_bytes(rgb))
                self._images_cache = metas, pngs
            return deepcopy(self._images_cache)

    def get_env_state(
        self, *, command: dict, result: dict, elapsed_s: float
    ) -> ToolResult:
        """Motion handlers already attach their committed observation to the receipt."""
        if command.get("action") != "refresh_observation":
            return ToolResult(data=result)
        with self._state_lock:
            if self._scheduler.closed or self._unclean_stop_reason or self._terminal:
                return ToolResult(data={"_skipped": True})
            try:
                self._capture(command)
                self._refresh_semantic_map()
                return ToolResult(data={"state": self._snapshot_state()})
            except ToolCancelled as exc:
                return self._cancel(exc, {})
            except Exception as exc:
                return self._unknown(exc)

    def refresh_observation_for_replan(self) -> bool:
        """Skip fresh captures after a cancellation or uncertain action."""
        try:
            res = self.refresh_observation()
            return not (
                res.execution_uncertain or res.is_error or res.data.get("_skipped")
            )
        except ToolCancelled:
            return False

    def _end(self, reason: str, status: str, summary: str) -> None:
        self._terminal = sf.format_terminal_record(
            stop_reason=reason, status=status, summary=summary
        )

    def _reject(self, status: str, message: str) -> ToolResult:
        return sf.format_non_motion_receipt(
            status,
            message,
            self._record.state["observation_id"],
            self._snapshot_state(),
            terminal=self._terminal,
            uncertain=self.is_state_unknown,
        )

    def _blocked(self) -> ToolResult | None:
        if self.is_state_unknown:
            return self._reject("infrastructure_error", self._terminal["summary"])
        if self._scheduler.closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if self._scheduler.paused or self._unclean_stop_reason:
            return sf.cancelled_result(RuntimeError("RoboDojo execution stopped"))
        if self._terminal or self._sealed_verdict:
            return self._reject(
                "execution_failed", "Episode ended. No action executed."
            )
        if self._record.terminated or self._record.truncated:
            self._native_terminal()
            return self._reject(
                "execution_failed", "Episode ended. No action executed."
            )
        return None

    def _native_terminal(self) -> None:
        if self._record.state["task_success"]:
            self._end(
                "native_task_success",
                "success",
                "Native RoboDojo task_success reached.",
            )
        elif self._record.terminated or self._record.truncated:
            self._end(
                "environment_terminal",
                "failure",
                "RoboDojo reached an episode boundary.",
            )

    def _unknown(self, exc: BaseException, result: dict | None = None) -> ToolResult:
        self._unclean_stop_reason = "execution_state_unknown"
        error = f"{type(exc).__name__}: {exc}"
        self._end(self._unclean_stop_reason, "failure", error)
        receipt = self._reject("infrastructure_error", error)
        if result is not None:
            result.pop("robot", None)
            for child in result.get("children", ()):
                child.pop("robot", None)
                child.update(
                    status="infrastructure_error",
                    observation_id=self._record.state["observation_id"],
                )
            result.update(
                status="infrastructure_error",
                error=error,
                stop_reason=self._unclean_stop_reason,
                observation_id=self._record.state["observation_id"],
                episode_status=self._record.state["episode_status"],
            )
            receipt.data["result"] = result
        return receipt

    def _cancel(self, exc: ToolCancelled, execution: dict) -> ToolResult:
        if execution.get("pending_step") is not None:
            return self._unknown(
                exc, {"motion_attempted": True, "execution": execution}
            )
        if not self._unclean_stop_reason:
            self._unclean_stop_reason = "cancelled"
            try:
                self._capture({"action": "post_cancel_recapture"})
                self._map_refresh_pending = self._semantic_map is not None
            except Exception as capture_error:
                receipt = self._unknown(capture_error)
                receipt.data.update(sf.cancelled_result(exc, state_certain=False).data)
                return receipt
        return sf.cancelled_result(exc, state_certain=not self.is_state_unknown)

    def resume_calls(self) -> None:
        """Resume a drained cell only when its cancellation left a known boundary."""
        with self._state_lock:
            super().resume_calls()
            if not self._scheduler.closed and self._unclean_stop_reason == "cancelled":
                self._unclean_stop_reason = None

    def _argument_error(self, message: str) -> ToolResult:
        return ToolResult(
            data={
                "result": {
                    "status": "argument_error",
                    "error": message,
                    "motion_attempted": False,
                },
                "state": self._snapshot_state(),
            }
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Allow cached diagnostics during a pause without resuming action calls."""
        if name in {"data_state", "data_read", "observe"}:
            with self._state_lock:
                if self._scheduler.paused and not self._scheduler.closed:
                    reader = self._tools[name]
                    try:
                        params = reader.args_schema.model_validate(
                            input_dict, strict=True
                        )
                        return reader(**dict(params))
                    except ValueError as exc:
                        return ToolResult(data={"error": str(exc)})
        if name not in self._act_tool_names:
            return super().execute_tool(name, input_dict)
        with self._state_lock:
            if blocked := self._blocked():
                return blocked
        try:
            res = super().execute_tool(name, input_dict)
            if (
                "errors" in res.data
                and res.data.get("error") == f"bad arguments for {name}"
            ):
                with self.tool_operation(readonly=True), self._state_lock:
                    if blocked := self._blocked():
                        return blocked
                    if name in {"ground", "finish"}:
                        msg = _c.argument_message(
                            name, input_dict, self._tools[name].args_schema
                        )
                    elif name == "move_pose" and "xyz" in input_dict:
                        msg = sf.MOLMO_DIRECT_XYZ_ERROR
                    else:
                        msg = f"bad arguments for {name}: {res.data['errors']}"
                    return self._argument_error(msg)
            if res.execution_uncertain and not self.is_state_unknown:
                with self._state_lock:
                    return self._unknown(
                        RuntimeError(res.data.get("error", "Unconfirmed action"))
                    )
            return res
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return sf.cancelled_result(exc, state_certain=not self.is_state_unknown)
        except BaseException as exc:
            with self._state_lock:
                self._unknown(exc)
            raise

    def _receipt(self, result: dict, started: float) -> ToolResult:
        state = self._snapshot_state()
        result.setdefault("motion_attempted", False)
        result.update(
            observation_id=state["observation_id"],
            episode_status=state["episode_status"],
            elapsed_s=time.perf_counter() - started,
        )
        return ToolResult(data={"result": result, "state": state, **self._terminal})

    def _ground(self, rec: StepRecord, query: str, camera: str) -> dict[str, Any]:
        res = sf.ground_on_step(
            rec,
            self._refs,
            camera=camera,
            cameras=self._cameras,
            molmo_client=self._molmo_client,
            query=query,
            is_still_current=lambda: self._record.step_idx == rec.step_idx,
            out_dtype=np.float64,
        )
        if res.get("found"):
            self._measurements.append(deepcopy(res))
        return res

    def _dispatch(self, cls: type, fields: dict) -> ToolResult:
        started = time.perf_counter()
        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            fields.pop("self")
            try:
                act = cls.model_validate(fields)
            except ValidationError as exc:
                return self._argument_error(str(exc))
            act.arm = act.arm or self._default_arm
            self._acts_since_observe = True
            self._actions_executed += 1
            execution: dict[str, Any] = {}
            result = {"native_tool": act.primitive, "motion_attempted": False}
            try:
                self.raise_if_cancelled()
                goal = None
                model = self._motion.model
                if isinstance(act, _c.DojoGripper):
                    args = {"arm": act.arm, "steps": act.steps, "gripper": act.gripper}
                    updates = self._motion.prepare_gripper(act, model)
                else:
                    xyz = None
                    if isinstance(act, _c.DojoMove) and act.target is not None:
                        point = self._ground(
                            self._record, act.target.query, act.target.camera
                        )
                        self.raise_if_cancelled()
                        result["grounding"] = point
                        if not point["found"]:
                            result.update(
                                status="localization_failed",
                                error=point.get("error", "target localization failed"),
                            )
                            return self._receipt(result, started)
                        xyz = np.asarray(point["world_xyz"]) + act.target.offset_xyz
                    plan = self._motion.prepare_motion(act, xyz, model, act.arm)
                    goal, args, updates = (
                        plan.goal_world_from_tcp,
                        plan.native_arguments,
                        plan.updates,
                    )
                    execution.update(plan.planning_result)
                result.update(native_arguments=args, execution=execution)
                if not updates:
                    execution.update(motion_attempted=False, control_steps=0)
                    result.update(status="execution_failed")
                    return self._receipt(result, started)
                result["motion_attempted"] = True
                self._motion.apply_updates({act.arm: updates}, execution)
                count = execution["executed_actions"]
                complete = count == len(updates)
                execution.update(
                    completed=complete,
                    ok=complete,
                    requested_steps=len(updates),
                    executed_steps=count,
                    control_steps=count,
                    motion_attempted=True,
                    stop_reason="completed" if complete else "episode_ended",
                )
                result["status"] = "completed" if complete else "execution_failed"

                def project(receipt: dict) -> None:
                    measured = receipt["robot"]["arms"][act.arm]
                    if goal is None:
                        execution.update(
                            gripper_val=measured["measured_gripper_opening"],
                            possession_verified=False,
                        )
                    else:
                        execution.update(motion.pose_feedback(goal, args, measured))
                        if complete and not execution["reached"]:
                            execution.update(ok=False, stop_reason="target_not_reached")
                            receipt["status"] = "execution_failed"

                self._capture(
                    {"action": act.primitive, **act.model_dump(exclude_none=True)},
                    result=result,
                    started=started,
                    project=project,
                )
                self.raise_if_cancelled()
                self._refresh_semantic_map(result)
                self.raise_if_cancelled()
                self._native_terminal()
                return self._receipt(result, started)
            except ToolCancelled as exc:
                return self._cancel(exc, execution)
            except Exception as exc:
                if not result["motion_attempted"]:
                    return self._reject(
                        "infrastructure_error", f"{type(exc).__name__}: {exc}"
                    )
                return self._unknown(exc, result)

    @tool
    def move_pose(
        self,
        target: _c.DojoSurface | None = None,
        quaternion_xyzw: _QuatOpt = None,
        arm: _c.ArmName | None = None,
        gripper: _GripCmd = 0.0,
        max_steps: _c.MaxSteps = _c.DEFAULT_MOVE_POSE_MAX_STEPS,
        tol: _c.PositiveFiniteFloat = _c.DEFAULT_MOVE_POSE_TOL,
        ori_tol: _c.PositiveFiniteFloat = 0.05,
    ) -> ToolResult:
        """Move an X5 arm to an absolute WORLD pose grounded through Molmo."""
        return self._dispatch(_c.DojoMove, locals())

    @tool
    def move_delta(
        self,
        dxyz: _c.Vector3 = [0.0, 0.0, 0.0],  # noqa: B006
        rotation_vector_world: _RotVecOpt = None,
        ori_tol: _c.PositiveFiniteFloat = 0.05,
        gripper: _GripCmd = 0.0,
        max_steps: _c.MaxSteps = _c.DEFAULT_MOVE_DELTA_MAX_STEPS,
        tol: _c.PositiveFiniteFloat = _c.DEFAULT_MOVE_DELTA_TOL,
        arm: _c.ArmName | None = None,
    ) -> ToolResult:
        """World-frame translation/rotation from the execution-start TCP pose."""
        return self._dispatch(_c.DojoDelta, locals())

    @tool
    def set_gripper(
        self,
        gripper: _GripVal,
        steps: _c.MaxSteps = _c.DEFAULT_GRIPPER_STEPS,
        arm: _c.ArmName | None = None,
    ) -> ToolResult:
        """Hold arm joints and drive fingers: -1 opens, +1 closes, 0 preserves the previous gripper control target."""
        return self._dispatch(_c.DojoGripper, locals())

    def _completion_fields(
        self, requested: int, executed: int, status: Mapping[str, Any] | None
    ) -> dict:
        return {
            "requested_actions": requested,
            "attempted_actions": executed,
            "executed_actions": executed,
            "terminated": self._env.terminated,
            "truncated": self._env.truncated,
            "episode_status": status,
            "stop_reason": "completed" if requested == executed else "episode_ended",
        }

    def _cancel_group(
        self, exc: ToolCancelled, ctx: dual.ParallelGroupContext, result: dict
    ) -> ToolResult:
        receipt = self._cancel(exc, ctx.execution)
        state = self._snapshot_state()
        result.update(status="interrupted", stop_reason="cancelled", interrupted=True)
        result.pop("robot", None)
        for child in ctx.children:
            child.pop("robot", None)
        dual.populate_cancelled_parallel_children(
            ctx,
            result,
            cancel_obs_id=state["observation_id"],
            robot_arms={} if self.is_state_unknown else state["robot"]["arms"],
            has_pending_step=self.is_state_unknown,
        )
        result["episode_status"] = state["episode_status"]
        receipt.data.update(result=result, state=state)
        return receipt

    @tool
    def parallel(self, actions: list[dict[str, Any]]) -> ToolResult:
        """Prepare one explicit action per arm and advance both in a single X5 control stream."""
        started = time.perf_counter()
        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            outcome = dual.run_parallel_group(
                actions,
                self._parallel,
                source_observation_id=self._record.state["observation_id"],
            )
            result, ctx = outcome.group_result, outcome.context
            if outcome.argument_error is not None:
                return self._receipt(result, started)
            self._acts_since_observe = True
            self._actions_executed += result["act_count"]
            if outcome.cancelled_exc is not None:
                return self._cancel_group(outcome.cancelled_exc, ctx, result)
            if outcome.has_pending_step or (
                outcome.motion_attempted and result["status"] == "infrastructure_error"
            ):
                return self._unknown(RuntimeError(result["error"]), result)
            if outcome.motion_attempted:
                try:
                    self._capture(
                        {"action": "parallel", "actions": actions},
                        result=result,
                        started=started,
                        project=lambda receipt: dual.populate_parallel_children(
                            ctx, receipt
                        ),
                    )
                    self.raise_if_cancelled()
                    self._refresh_semantic_map(result)
                    self.raise_if_cancelled()
                    self._native_terminal()
                except ToolCancelled as exc:
                    # _capture has no cancellation point, so the group result is
                    # already committed; keep it as recorded.
                    return self._cancel(exc, {})
                except Exception as exc:
                    return self._unknown(exc, result)
            return self._receipt(result, started)

    @tool(uncertain_on_error=False)
    def ground(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: _c.CameraName = "head",
    ) -> ToolResult:
        """Locate one visible surface point in the current cached RGB-D frame via Molmo."""
        started = time.perf_counter()

        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            self._actions_executed += 1
            self._acts_since_observe = True
            try:
                point = self._ground(self._record, query, camera)
                self.raise_if_cancelled()
                point["status"] = (
                    "completed" if point["found"] else "localization_failed"
                )
                return self._receipt(point, started)
            except ToolCancelled as exc:
                return self._cancel(exc, {})
            except Exception as exc:
                return self._reject(
                    "infrastructure_error", f"{type(exc).__name__}: {exc}"
                )

    def _verdict(self) -> dict:
        verdict = self._env.task_status()
        if (
            verdict["episode_id"] != self._episode_id
            or verdict["episode_status"]["step"]
            != self._record.state["episode_status"]["step"]
        ):
            raise RuntimeError("episode boundary changed before scoring")
        return verdict

    @tool
    def finish(
        self,
        status: _FinStatus,
        summary: str,
    ) -> ToolResult:
        """Request task completion after paused-frame native verification."""
        started = time.perf_counter()

        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            self._actions_executed += 1
            self._acts_since_observe = True
            try:
                verdict = self._verdict()
                self.raise_if_cancelled()
                success = verdict["task_success"]
                accepted = status == "stuck" or success
                if accepted:
                    self._end("finish_requested", status, summary)
                result = {
                    "status": "completed" if accepted else "task_not_complete",
                    "finish_requested": status,
                    "summary": summary,
                    "task_success": success,
                }
                if not accepted:
                    result["error"] = (
                        "finish(status='success') rejected: native task_success is false"
                    )
                return self._receipt(result, started)
            except ToolCancelled as exc:
                return self._cancel(exc, {})
            except Exception as exc:
                return self._unknown(exc)

    def solved(self) -> bool | None:
        """Seal the native verdict while the simulator is still running."""
        with self._state_lock:
            if self._unclean_stop_reason:
                return None
            if self._sealed_verdict is None:
                try:
                    self._sealed_verdict = self._verdict()
                except Exception as exc:
                    self._scoring_error = f"{type(exc).__name__}: {exc}"
                    self._unclean_stop_reason = "scoring_failed"
                    return None
            return self._sealed_verdict["task_success"]

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        """Return the sealed verdict without querying a stopped daemon."""
        metrics = {
            "episode_id": self._episode_id,
            "control_steps": self._record.state["episode_status"]["step"],
            "actions_executed": self._actions_executed,
            "execution_interrupted": self._unclean_stop_reason is not None,
            "unclean_stop_reason": self._unclean_stop_reason,
            "stop_reason": self._terminal.get("stop_reason"),
        }
        if self._scoring_error:
            metrics["score_error"] = self._scoring_error
        if self._sealed_verdict and not self._unclean_stop_reason:
            metrics.update(
                sealed_verdict=deepcopy(self._sealed_verdict),
                score=self._sealed_verdict["score"],
            )
        return metrics

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: selected_arm is the configured default (left/right); arms.left and arms.right each contain eef_position_world_m float[3] in world meters, eef_quaternion_xyzw float[4] (WORLD-from-nominal-TCP), gripper_qpos_m list[float], native_gripper_target float and contact dict. Top-level pose/contact fields alias the selected arm, not the last commanded arm. For arm-specific feedback always index robot.arms[arm]. control_steps counts native action submissions.
        robot.contact: Contact sensors are unavailable on this backend. Use images and measured finger positions; closed fingers alone do not prove possession.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        robot.arms[arm]: Each arm additionally exposes arm_qpos_rad float[6], measured_gripper_opening float (normalized opening, not meters), pose_reference='robodojo.x5.nominal_tcp.v1', gripper_qpos_m float[2] in meters, and native_gripper_target float (0 closed, 1 open; not the public ACT gripper convention).
        """
        with self._state_lock:
            return ToolResult(data=self._snapshot_state())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return the committed RGB views, including after an uncertain action."""
        with self._state_lock:
            if not self._scheduler.paused and not self.is_state_unknown:
                if self._map_refresh_pending:
                    self._refresh_semantic_map()
                step = self._record.step_idx
                if self._acts_since_observe or step != self._last_observed_step:
                    self._refs.clear(keep_step=step)
                    self._last_observed_step, self._acts_since_observe = step, False
            metas, images = self.snapshot_observation_images()
            return ToolResult(
                data={"state": self._snapshot_state(), "images": metas}, images=images
            )

    def close(self) -> None:
        """Drain active calls. The runtime owns simulator shutdown."""
        super().close()
        self._env.end_execution()
