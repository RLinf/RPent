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

"""Lento tools for one DROID arm in RoboLab."""

from __future__ import annotations

import threading
import time
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from robots.robolab.lento import observation
from robots.robolab.lento.contracts import (
    Arm,
    Camera,
    Grip,
    Gripper,
    Positive,
    Quaternion,
    Query,
    RoboLabSurface,
    Steps,
    Vector,
    argument_message,
)
from robots.robolab.lento.primitives import RoboLabPrimitives
from robots.robolab.lento.prompts import PRIMITIVES
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("robolab_lento")


class LentoRoboLabToolkit(Toolkit):
    """Serialize ACTs and commit measured observations before refreshing the map."""

    # Commit within the scheduled call so cancellation and map refresh share its boundary.
    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        state_output_dir: Path | str | None = None,
    ) -> None:
        self._env = runtime_kwargs["env"]
        self._molmo_client = runtime_kwargs["molmo_client"]
        self._task_language = self._env.get_task_language()
        self._state_lock = threading.RLock()
        self._refs = sf.StepArtifactRefs(max_bytes=self.max_data_bytes)
        self._closed = False
        self._unclean_stop_reason = None
        self._terminal = {}
        self._sealed_verdict = None
        self._measurements = []
        self._actions_executed = 0
        self._input = ContextVar("robolab_input", default=None)
        self._map_error = None
        self._map_refresh_pending = False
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
        self._refresh_semantic_map({})
        self.add_tools(iter_tools(self))

    def _register_common_tools(self) -> None:
        return

    @property
    def is_state_unknown(self) -> bool:
        return self._unclean_stop_reason == "execution_state_unknown"

    def _capture(self, command: dict, result: dict) -> None:
        started = time.perf_counter()
        raw = self._env.sensor_snapshot()
        if self._episode_id is None:
            self._episode_id = raw["episode_id"]
        elif raw["episode_id"] != self._episode_id:
            raise RuntimeError(
                f"Expected episode {self._episode_id}, found {raw['episode_id']}"
            )
        if result.get("motion_attempted"):
            prior = self._record.state["robot"]["control_steps"]
            count = result.get("executed_control_steps")
            if count is None:
                count = result["execution"]["steps_used"]
            if raw["control_steps"] != prior + count:
                raise RuntimeError(
                    "Snapshot step does not match acknowledged RoboLab motion"
                )
        capture = observation.prepare_boundary_capture(raw)
        arrays = capture["arrays"]
        self._refs.check_capacity(
            sum(a.nbytes for c in arrays.values() for a in c.values())
        )
        with self.state.record_step(
            state=capture["step_state"],
            command=command,
            result=deepcopy(result),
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
        return {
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
            "observation_refs": self._refs.refs_for_step(rec, observation.CAMERA_NAMES),
            "environment_terminal": state["environment_terminal"],
        }

    def _terminal_record(self) -> dict:
        # A replan or cancellation may have captured the final step outside normal dispatch.
        state = self._record.state
        if not self._terminal and state["environment_terminal"]:
            ok = state["task_success"] is True
            self._terminal = sf.format_terminal_record(
                stop_reason="native_task_success" if ok else "environment_terminal",
                status="success" if ok else "failure",
                summary="RoboLab episode ended.",
            )
        return self._terminal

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
        if terminal := self._terminal_record():
            return sf.format_non_motion_receipt(
                "interrupted",
                "Episode ended",
                self._record.state["observation_id"],
                self._snapshot_state(),
                terminal=terminal,
            )
        return None

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Check admission before validating any primitive, including ground and finish."""
        diagnostic = name in ("observe", "data_state", "data_read")
        with self._state_lock:
            if blocked := self._blocked(diagnostic=diagnostic):
                return blocked
            if diagnostic and (self._scheduler.paused or self._unclean_stop_reason):
                # The scheduler rejects paused calls before invoking the cached reader.
                reader = self._tools[name]
                try:
                    params = reader.args_schema.model_validate(input_dict, strict=True)
                    return reader(**vars(params))
                except ValueError as exc:
                    return ToolResult(data={"error": str(exc)})
        if name not in PRIMITIVES:
            return super().execute_tool(name, input_dict)
        token = self._input.set({"primitive": name, **input_dict})
        try:
            response = super().execute_tool(name, input_dict)
        finally:
            self._input.reset(token)
        with self._state_lock:
            if response.execution_uncertain and not self.is_state_unknown:
                self._mark_unknown(
                    str(response.data.get("error", "Execution state unknown"))
                )
            if "errors" in response.data:
                return self._argument_error(
                    argument_message(name, input_dict, response.data["errors"])
                )
        return response

    def resume_calls(self) -> None:
        """Only a confirmed cancellation can be cleared by the host."""
        with self._state_lock:
            super().resume_calls()
            if not self._scheduler.closed and self._unclean_stop_reason == "cancelled":
                self._unclean_stop_reason = None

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

    def _verdict(self) -> dict:
        status = self._env.task_status()
        if (
            status["episode_id"] != self._episode_id
            or status["control_steps"] != self._record.state["robot"]["control_steps"]
        ):
            raise RuntimeError(
                "RoboLab verdict does not match the committed episode and step"
            )
        return status

    def _run(self, name: str, fields: dict, result: dict, progress: dict) -> None:
        if name == "ground":
            point = self._ground(**fields)
            result.update(
                point, status="completed" if point["found"] else "localization_failed"
            )
            if point["found"]:
                self._measurements.append(deepcopy(point))
            return
        if name == "finish":
            success = self._verdict()["task_success"]
            accepted = fields["status"] != "success" or success is True
            result.update(
                status="completed" if accepted else "task_not_complete",
                task_success=success,
                finish_requested=fields["status"],
                summary=fields["summary"],
            )
            return
        fields.pop("arm")
        if name == "move_pose":
            target = fields.pop("target")
            xyz = self._record.state["robot"]["eef_position_world_m"]
            if target is not None:
                point = result["grounding"] = self._ground(target.query, target.camera)
                if not point["found"]:
                    result["status"] = "localization_failed"
                    return
                self._measurements.append(deepcopy(point))
                xyz = (np.asarray(point["world_xyz"]) + target.offset_xyz).tolist()
            fields["xyz"] = xyz
        if name != "set_gripper":
            clip = fields["step_clip"]
            fields.update(
                step_clip=clip or 0.02,
                ori_tol=fields["ori_tol"] or 0.05,
                adaptive_speed=clip is None
                or (name == "move_delta" and abs(clip - 0.008) < 1e-9),
            )
        motion = RoboLabPrimitives(self._env, self.raise_if_cancelled, progress)
        start = time.perf_counter()
        execution = getattr(motion, name)(**fields)
        result.update(
            status="completed" if execution["ok"] else "execution_failed",
            native_tool=name,
            native_arguments=fields,
            execution=execution,
            control_s=time.perf_counter() - start,
            motion_attempted=execution["motion_attempted"],
        )

    def _mark_unknown(self, summary: str) -> None:
        self._unclean_stop_reason = "execution_state_unknown"
        self._terminal = sf.format_terminal_record(
            stop_reason=self._unclean_stop_reason, status="failure", summary=summary
        )

    def _unknown(self, exc: Exception, progress: dict) -> ToolResult:
        self._mark_unknown(str(exc))
        return ToolResult(
            data={
                **self._terminal,
                "state": self._snapshot_state(),
                "result": {
                    "status": "infrastructure_error",
                    "error": str(exc),
                    "motion_attempted": progress["pending_step"] is not None
                    or progress["executed_steps"] > 0,
                    "executed_control_steps": progress["executed_steps"],
                },
            },
            execution_uncertain=True,
        )

    def _dispatch(self, name: str, fields: dict) -> ToolResult:
        with self._state_lock:
            if blocked := self._blocked():
                return blocked
            fields.pop("self")
            if (
                name == "move_pose"
                and fields["target"] is None
                and fields["quaternion_xyzw"] is None
            ):
                return self._argument_error("provide target or quaternion_xyzw")
            raw = self._input.get()
            progress = {"pending_step": None, "executed_steps": 0}
            started = time.perf_counter()
            error = None
            committed = False
            result = {"motion_attempted": False}
            self._sealed_verdict = None
            try:
                self.raise_if_cancelled()
                self._run(name, fields, result, progress)
                self.raise_if_cancelled()
                if result["motion_attempted"]:
                    self._capture(raw, result)
                    committed = True
                    self._publish_step(self._record)
                    self._refresh_semantic_map(result)
                self.raise_if_cancelled()
            except ToolCancelled as exc:
                if progress["pending_step"] is not None:
                    return self._unknown(exc, progress)
                self._unclean_stop_reason = "cancelled"
                error = exc
                result.update(
                    status="interrupted",
                    stop_reason="cancelled",
                    interrupted=True,
                    motion_attempted=progress["executed_steps"] > 0,
                    executed_control_steps=progress["executed_steps"],
                )
                try:
                    if not committed:
                        self._capture(raw, result)
                        self._publish_step(self._record)
                    self._map_refresh_pending = True
                except Exception as capture_error:
                    unknown = self._unknown(capture_error, progress)
                    unknown.data.update(
                        sf.cancelled_result(exc, state_certain=False).data
                    )
                    return unknown
            except Exception as exc:
                return self._unknown(exc, progress)
            result["elapsed_s"] = time.perf_counter() - started
            self._actions_executed += 1
            payload = {"result": result, "state": self._snapshot_state()}
            if error:
                payload.update(sf.cancelled_result(error).data)
            elif name == "finish" and result["status"] == "completed":
                self._terminal = sf.format_terminal_record(
                    stop_reason="finish_requested", **fields
                )
            # A cancellation can land on the native terminal step.
            payload.update(self._terminal_record())
            return ToolResult(data=payload)

    def solved(self) -> bool | None:
        """Seal the native verdict before the host stops the simulator."""
        with self._state_lock:
            if self._unclean_stop_reason:
                return None
            if self._sealed_verdict is None and not self._closed:
                try:
                    self._sealed_verdict = self._verdict()
                except Exception as exc:
                    logger.error("RoboLab scoring failed: %s", exc)
                    self._unclean_stop_reason = "scoring_failed"
            if self._sealed_verdict is None:
                return None
            return self._sealed_verdict["task_success"] is True

    def evaluation_metrics(self, *, success: bool | None = None) -> dict:
        """Report interruption evidence to the stop eligibility check."""
        return {
            "episode_id": self._episode_id,
            "actions_executed": self._actions_executed,
            "sealed_verdict": deepcopy(self._sealed_verdict),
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
            except Exception as exc:
                self._mark_unknown(str(exc))
                raise RuntimeError("Failed to refresh RoboLab observation") from exc
            self._refresh_semantic_map(result)
            return ToolResult(data={"state": self._snapshot_state()})

    def refresh_observation_for_replan(self) -> bool:
        """Capture a fresh boundary only after the scheduler resumes."""
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Encode the latest committed camera pair without changing the cell refs."""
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
    def ground(self, query: Query, camera: Camera = "agentview") -> ToolResult:
        """Measure a visible surface point in a cached RGB-D image."""
        return self._dispatch("ground", locals())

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
        gripper: Grip = 0.0,
        max_steps: Steps = 120,
        step_clip: Positive = 0.008,
        tol: Positive = 0.003,
        arm: Arm | None = None,
    ) -> ToolResult:
        """World translation/rotation of the measured nominal TCP."""
        return self._dispatch("move_delta", locals())

    @tool
    def move_pose(
        self,
        target: RoboLabSurface | None = None,
        quaternion_xyzw: Annotated[
            Quaternion | None,
            Field(
                description="Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target."
            ),
        ] = None,
        gripper: Grip = 0.0,
        max_steps: Steps = 120,
        tol: Positive = 0.012,
        step_clip: Positive | None = None,
        ori_tol: Positive | None = None,
        arm: Arm | None = None,
    ) -> ToolResult:
        """Move the nominal TCP using a current Molmo surface measurement."""
        return self._dispatch("move_pose", locals())

    @tool
    def set_gripper(
        self, gripper: Gripper, steps: Steps = 25, arm: Arm | None = None
    ) -> ToolResult:
        """-1 opens, +1 closes, 0 preserves the native control target."""
        return self._dispatch("set_gripper", locals())

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: eef_position_world_m float[3] in world meters and eef_quaternion_xyzw float[4] describe the fixed nominal TCP, not the native base_link. arm_joint_positions_rad float[7]; gripper_joint_positions_rad float[1] are measured angles in radians. gripper_qpos_m is an empty list because no linear finger-position measurement is supplied. control_steps int.
        robot.contact: dict: available=False; RoboLab does not expose finger contact measurements here. Unavailable does not mean no contact, and closing the gripper does not prove possession.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool or None (native verdict; None means not yet determined), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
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
            if not self._scheduler.paused and not self._unclean_stop_reason:
                if self._map_refresh_pending:
                    self._refresh_semantic_map({})
                self._refs.clear(keep_step=self._record.step_idx)
            metas, pngs = self.snapshot_observation_images()
            return ToolResult(
                data={
                    "state": self._snapshot_state(),
                    "images": metas,
                    **self._terminal_record(),
                },
                images=pngs,
                execution_uncertain=self.is_state_unknown,
            )
