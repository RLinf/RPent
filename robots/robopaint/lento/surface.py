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

"""Four-primitive Toolkit surface for RoboPaint backed by RPent EnvState."""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from components.tools.lento import state_format as sf
from robots.robopaint.env_client import RoboPaintEnvClient
from robots.robopaint.lento import observation as obs_mod
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, StepRecord
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("robopaint_lento_toolkit")
ROBOPAINT_CAMERAS = obs_mod.ROBOPAINT_CAMERAS


def _to_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


Vec3 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat], BeforeValidator(_to_tuple)
]
Quat4 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat],
    BeforeValidator(_to_tuple),
]
RoboPaintCamera = Literal["canvas_cam", "scene_cam", "side_cam", "practice_cam"]
MaxSteps = Annotated[int, Field(gt=0, le=obs_mod.MAX_ROWS, strict=True)]


class RoboPaintMolmoTarget(BaseModel):
    """Molmo-grounded visible surface target in a RoboPaint camera image."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    query: Annotated[str, Field(min_length=1)] = Field(
        description="Precise visual description of the visible target surface point."
    )
    camera: RoboPaintCamera = "canvas_cam"
    offset_xyz: Vec3 = (0.0, 0.0, 0.0)


def _data_state_description(has_grounding: bool) -> str:
    meas = (
        "list[dict]: accumulated successful grounding measurements; may be historical. "
        "Each has found bool, world_xyz float[3], pixel_xy int[2], "
        "camera/episode_id/observation_id str, frame world and units meter. "
        "Failed localization is in the ACT result, not this list. "
        "Filter by source ID when current evidence is required."
        if has_grounding
        else "Always empty."
    )
    return (
        "Independent current-state dict, same shape as ACT state. "
        "Read-only; no capture, simulation step or map refresh. "
        "Raises RuntimeError if the observation cache is unavailable.\n\n"
        "observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.\n"
        "robot: Current brush-tip pose in world meters and XYZW, joint positions in radians, fixed tool, and native control_steps.\n"
        "semantic_map: Always null.\n"
        f"measurements: {meas}\n"
        "observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. "
        "kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters. "
        "The target reference has original RGB only; its observation ID is fixed.\n"
        "progress_fields: Online task_success is unavailable. Inspect environment_terminal and control_steps."
    )


class LentoRoboPaintToolkit(Toolkit):
    """RoboPaint toolkit exposing 4 primitives + data.* + observe over RPent EnvState."""

    _act_tool_names = frozenset({"move_pose", "move_delta", "ground", "finish"})

    def __init__(
        self,
        *,
        env: RoboPaintEnvClient,
        target_image: Path | str,
        dashboard_events: DashboardEventSink,
        task_instruction: str = "",
        task_id: str = "robopaint",
        pointing_mode: Literal["molmo", "none"] = "molmo",
        molmo_client: Any = None,
        max_data_bytes: int = obs_mod.ROBOPAINT_MAX_DATA_BYTES,
        state_output_dir: Path | str | None = None,
        collect_python: str | None = None,
    ) -> None:
        if pointing_mode not in {"molmo", "none"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and molmo_client is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")
        obs_mod.validate_service_cameras(env.spec())
        self._target_image_path, self._target_image_sha256, self._target_rgb = (
            obs_mod.load_target_image(target_image)
        )
        self._env, self._task_id, self._pointing_mode = env, task_id, pointing_mode
        self._molmo_client, self._collect_python = molmo_client, collect_python
        self._state_lock = threading.RLock()
        self._closed = self._acts_since_observe = False
        self._stop_reason: str | None = None
        self._actions_executed = self._captures = 0
        self._measurements: list[dict[str, Any]] = []
        self._task_instruction = task_instruction.strip() or str(
            env.spec().get("task_text") or "RoboPaint"
        )
        state = EnvState(Path(state_output_dir or get_output_dir()))
        if state.save("target.png", self._target_rgb, step=None) is None:
            raise OSError("failed to save target.png")
        self._target_extra = (
            (
                obs_mod.ROBOPAINT_TARGET_OBSERVATION_ID,
                "target",
                "rgb",
                None,
                self._target_rgb,
            ),
        )
        self._refs = sf.StepArtifactRefs(max_bytes=max_data_bytes)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=None,
            action_model_available=False,
        )
        init = self._capture({"action": "init"})
        self._last_published_step_idx = self._last_observed_step = init.step_idx
        self._refs.refs_for_step(
            init, ROBOPAINT_CAMERAS, extra_items=self._target_extra
        )
        pose, ground = (
            (self._move_pose_molmo, self._ground_molmo)
            if pointing_mode == "molmo"
            else (self._move_pose_numeric, None)
        )
        ds = replace(
            self.data_state,
            description=_data_state_description(pointing_mode == "molmo"),
        )
        actions = [pose, self.move_delta, *([ground] if ground else []), self.finish]
        self._available_primitives = [a.name for a in actions]
        for item in (*actions, ds, self.data_read, self.observe):
            self.add_tool(item)

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        return self._stop_reason == "execution_state_unknown"

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._last_published_step_idx:
            super()._publish_step(record)
            self._last_published_step_idx = record.step_idx

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Block locked action calls, delegate to ``Toolkit.execute_tool``, and lock on uncertainty."""
        is_act = name in self._act_tool_names and name in self._tools
        if is_act and self._closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if (
            is_act
            and name == "move_pose"
            and self._pointing_mode == "molmo"
            and "xyz" in input_dict
        ):
            res = self._serialized_arg_error(sf.MOLMO_DIRECT_XYZ_ERROR)
        else:
            try:
                res = super().execute_tool(name, input_dict)
            except BaseException:
                if is_act:
                    self._stop_reason = "execution_state_unknown"
                raise
            if (
                is_act
                and not res.execution_uncertain
                and res.data.get("error") == f"bad arguments for {name}"
                and "errors" in res.data
            ):
                res = self._serialized_arg_error(
                    f"bad arguments for {name}: {res.data['errors']}"
                )
        if res.execution_uncertain:
            self._stop_reason = "execution_state_unknown"
        return res

    def _serialized_arg_error(self, message: str) -> ToolResult:
        try:
            with self.tool_operation(readonly=True), self._state_lock:
                return self._arg_error(message)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return sf.cancelled_result(exc)

    def refresh_observation_for_replan(self) -> bool:
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def _commit_prepared(
        self,
        prepared: dict[str, Any],
        *,
        command: dict[str, Any],
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
    ) -> StepRecord:
        arrays = prepared["arrays"]
        with self._state_lock:
            if result is not None:
                self._refs.check_capacity(
                    sum(a.nbytes for c in arrays.values() for a in c.values())
                )
            with self.state.record_step(
                state=prepared["state"],
                command=command,
                result=result or {},
                elapsed_s=round(elapsed_s, 4),
                extras={"task": self._task_instruction},
            ) as step:
                for cam, img in prepared["resized"].items():
                    if self.state.save(f"{cam}.png", img) is None:
                        raise OSError(f"failed to save {cam}.png")
            rec = self.state.get(step)
            self._refs.put_step(step, arrays)
            self._frame = obs_mod.PaintFrame(rec, prepared["resized"], self._target_rgb)
            self._captures += 1
            return rec

    def _capture(self, command: dict[str, Any]) -> StepRecord:
        prep = obs_mod.prepare_step_capture(
            self._env,
            task_id=self._task_id,
            validate_depth=self._pointing_mode == "molmo",
        )
        return self._commit_prepared(prep, command=command)

    def _snapshot_state(
        self,
        *,
        task_status: dict[str, Any] | None = None,
        check_service_status: bool = True,
        fallback_id: str | None = None,
        allow_missing: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            rec = self._frame.record
            if (
                task_status is None
                and check_service_status
                and not self.is_state_unknown
            ):
                task_status = self._env.task_status()
            try:
                v = self._env.last_verdict
                refs = self._refs.refs_for_step(
                    rec, ROBOPAINT_CAMERAS, extra_items=self._target_extra
                )
                robot, obs_id = (
                    deepcopy(rec.state["robot"]),
                    rec.state["observation_id"],
                )
            except Exception as exc:
                if not allow_missing:
                    raise
                logger.warning("Failed to prepare the last observation: %s", exc)
                v, robot, refs, obs_id = None, None, [], fallback_id
            return {
                "schema": sf.STATE_SCHEMA,
                "task": self._task_instruction,
                "available_primitives": list(self._available_primitives),
                # Keep "astra" (training-parity label for the default ground-free mode).
                "pointing_mode": "molmo" if self._pointing_mode == "molmo" else "astra",
                "observation_id": obs_id,
                "robot": robot,
                "semantic_map": None,
                "measurements": deepcopy(self._measurements),
                "actions_executed": self._actions_executed,
                "task_success": bool(v and v["task_success"]),
                "observation_refs": refs,
                "environment_terminal": bool(
                    task_status and task_status.get("episode_done")
                ),
            }

    def _safe_state(self, fallback_id: str | None = None) -> dict[str, Any]:
        return self._snapshot_state(
            check_service_status=False, allow_missing=True, fallback_id=fallback_id
        )

    def _terminal_receipt(
        self,
        reason: str,
        error: str,
        summary: str,
        obs_id: str | None,
        started: float,
        state: dict[str, Any],
    ) -> ToolResult:
        unknown = reason == "execution_state_unknown"
        if unknown:
            self._stop_reason = reason
        return sf.format_non_motion_receipt(
            "infrastructure_error" if unknown else "execution_failed",
            error,
            obs_id,
            state,
            started=started,
            terminal=sf.format_terminal_record(
                stop_reason=reason, status="failure", summary=summary
            ),
            uncertain=unknown,
        )

    def _locked_unknown(self, started: float) -> ToolResult:
        oid = str(self._frame.record.state.get("observation_id") or "")
        return self._terminal_receipt(
            "execution_state_unknown",
            "previous infrastructure error left physical state unknown; no action executed",
            "Previous infrastructure error left physical state unknown.",
            oid,
            started,
            self._safe_state(oid),
        )

    def _arg_error(self, message: str) -> ToolResult:
        started = time.perf_counter()
        if self.is_state_unknown:
            return self._locked_unknown(started)
        try:
            oid = self._frame.record.state["observation_id"]
            return sf.format_non_motion_receipt(
                "argument_error", message, oid, self._snapshot_state()
            )
        except ToolCancelled as exc:
            return sf.cancelled_result(
                exc, state_certain=self._recapture_after_cancel()
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return self._terminal_receipt(
                "execution_state_unknown", err, err, None, started, self._safe_state()
            )

    def _check_terminal(self, started: float) -> ToolResult | None:
        if self.is_state_unknown:
            return self._locked_unknown(started)
        fin = self._stop_reason == "finish_requested"
        term = self._stop_reason == "environment_terminal"
        if fin:
            st: dict[str, Any] = {}
        elif term:
            st = {"episode_done": True}
        else:
            st = self._env.task_status()
            if not st.get("episode_done"):
                return None
        self._stop_reason = "finish_requested" if fin else "environment_terminal"
        err = (
            "episode already finished; no action executed"
            if fin
            else "episode terminal; no action executed"
        )
        msg = (
            "Episode already finished; no further actions accepted."
            if fin
            else "Environment reached terminal state."
        )
        oid = self._frame.record.state["observation_id"]
        return self._terminal_receipt(
            self._stop_reason,
            err,
            msg,
            oid,
            started,
            self._snapshot_state(task_status=st),
        )

    def _recapture_after_cancel(self) -> bool:
        with self._state_lock:
            if self._closed or self.is_state_unknown:
                return False
            try:
                self._capture({"action": "post_cancel_recapture"})
                return True
            except Exception as exc:
                logger.warning("Failed to recapture after cancellation: %s", exc)
                self._stop_reason = "execution_state_unknown"
                return False

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        if command.get("action") == "refresh_observation":
            if self._closed or self.is_state_unknown:
                return ToolResult(data={"_skipped": True})
            self._capture(command)
            return ToolResult(
                data={"state": self._snapshot_state(check_service_status=False)}
            )
        if "_motion" not in result:
            return ToolResult(data=result)

        motion = dict(result["_motion"])
        started, prev = (
            motion.pop("_started"),
            self._frame.record.state["observation_id"],
        )
        interrupted, status = motion["status"] == "interrupted", None
        if not interrupted:
            self._actions_executed += 1

        def _mark_infra(err: str) -> None:
            if "error" in motion and "execution_error" not in motion:
                motion["execution_error"] = motion["error"]
            motion.update(status="infrastructure_error", error=err)

        try:
            prep = obs_mod.prepare_step_capture(
                self._env,
                task_id=self._task_id,
                validate_depth=self._pointing_mode == "molmo",
            )
            motion.update(
                observation_id=prep["state"]["observation_id"],
                elapsed_s=time.perf_counter() - started,
            )
            if not interrupted and motion["status"] != "infrastructure_error":
                try:
                    status = self._env.task_status()
                except ToolCancelled as exc:
                    interrupted = True
                    motion.update(status="interrupted", error=str(exc))
                except Exception as exc:
                    _mark_infra(
                        f"post-motion state/status query failed: {type(exc).__name__}: {exc}"
                    )
            self._commit_prepared(
                prep, command=command, result=motion, elapsed_s=elapsed_s
            )
        except Exception as exc:
            motion["observation_id"] = prev
            motion.setdefault("elapsed_s", time.perf_counter() - started)
            _mark_infra(f"post-motion observation capture failed: {exc}")
            try:
                self._record_receipt(command, motion, capture_failed=True)
            except Exception as write_err:
                logger.error("Failed to record capture error: %s", write_err)

        if interrupted:
            certain = motion["status"] == "interrupted"
            if not certain:
                self._stop_reason = "execution_state_unknown"
            return sf.cancelled_result(
                ToolCancelled(motion.get("execution_error", motion["error"])),
                state_certain=certain,
            )
        if motion.get("status") == "infrastructure_error":
            self._stop_reason = "execution_state_unknown"
            term = sf.format_terminal_record(
                stop_reason=self._stop_reason, status="failure", summary=motion["error"]
            )
            return ToolResult(
                data={"result": motion, "state": self._safe_state(prev), **term},
                execution_uncertain=True,
            )
        data = {"result": motion, "state": self._snapshot_state(task_status=status)}
        if status and status.get("episode_done"):
            self._stop_reason = "environment_terminal"
            data.update(
                sf.format_terminal_record(
                    stop_reason=self._stop_reason,
                    status="failure",
                    summary="RoboPaint service reached terminal state.",
                )
            )
        return ToolResult(data=data)

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        return self._frame.images()

    def solved(self) -> bool | None:
        v = None if self.is_state_unknown else self._env.last_verdict
        return None if v is None else bool(v["task_success"])

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        env, v, rec = self._env, self._env.last_verdict, self._frame.record
        arts = v.get("artifacts") if v else None
        out: dict[str, Any] = {
            "protocol": env.protocol,
            "environment_meta": dict(env.environment_meta),
            "has_local_grader": env.has_local_grader,
            "grading_pending": v is None,
            "control_steps": v.get("control_steps")
            if v
            else rec.state["robot"]["control_steps"],
            "actions_executed": self._actions_executed,
            "observation_captures": self._captures,
            "model_camera_size": obs_mod.ROBOPAINT_MODEL_IMAGE_SIZE,
            "camera_sizes": {
                **rec.state["native_sizes"],
                "target": list(self._target_rgb.shape[1::-1]),
            },
            "target_image": str(self._target_image_path),
            "target_image_sha256": self._target_image_sha256,
            "native_verdict": v.get("native_verdict") if v else None,
            "copied_artifacts": dict(arts)
            if isinstance(arts, dict)
            else {"native_verdict": None, "episode_video": None},
            "collect_script": str(env.collect_script) if env.collect_script else None,
            "data_dir": str(env.data_dir) if env.data_dir else None,
            "collect_timeout": env.collect_timeout,
            "grading_episode": env.grading_episode,
            "collect_python": self._collect_python,
        }
        if v and "video_copy_error" in v:
            out["video_copy_error"] = v["video_copy_error"]
        return out

    def _record_receipt(
        self,
        command: dict[str, Any],
        result: dict[str, Any],
        *,
        capture_failed: bool = False,
    ) -> None:
        rec = self._frame.record
        extras: dict[str, Any] = {
            "task": self._task_instruction,
            "observation_step": rec.step_idx,
        }
        if capture_failed:
            extras["capture_failed"] = True
        with self.state.record_step(
            state=rec.state,
            command=command,
            result=result,
            elapsed_s=round(result["elapsed_s"], 4),
            extras=extras,
        ):
            pass

    def _ground(self, rec: StepRecord, target: RoboPaintMolmoTarget) -> dict[str, Any]:
        res = sf.ground_on_step(
            rec,
            self._refs,
            camera=target.camera,
            cameras=ROBOPAINT_CAMERAS,
            molmo_client=self._molmo_client,
            query=target.query,
            is_still_current=lambda: self._frame.record.step_idx == rec.step_idx,
        )
        if res.get("found"):
            self._measurements.append(deepcopy(res))
        return res

    def _run_action(
        self,
        action: str,
        *,
        target: RoboPaintMolmoTarget | None = None,
        **args: Any,
    ) -> ToolResult:
        with self._state_lock:
            started, before = time.perf_counter(), self._frame.record
            obs_id, attempted, counted = before.state["observation_id"], False, False
            try:
                if (early := self._check_terminal(started)) is not None:
                    return early
                attempted = self._acts_since_observe = True
                try:
                    point = self._ground(before, target) if target else None
                except (ValueError, TypeError) as exc:
                    return self._arg_error(str(exc))

                if action == "finish":
                    result: dict[str, Any] = {
                        "status": "completed",
                        "task_success": False,
                        "grading_pending": True,
                        "finish_requested": args["status"],
                        "summary": args["summary"],
                        "motion_attempted": False,
                        "observation_id": obs_id,
                    }
                elif action == "ground":
                    assert point is not None
                    result = {
                        **point,
                        "status": "completed"
                        if point["found"]
                        else "localization_failed",
                        "motion_attempted": False,
                    }
                elif point is not None and not point["found"]:
                    result = {
                        "status": "localization_failed",
                        "grounding": point,
                        "error": point.get("error") or "target not localized",
                        "motion_attempted": False,
                        "observation_id": obs_id,
                    }
                else:
                    if point is not None:
                        assert target is not None
                        args["xyz"] = (
                            np.asarray(point["world_xyz"], float) + target.offset_xyz
                        ).tolist()
                    try:
                        path = obs_mod.build_ee_pose_trajectory(
                            start_xyz=before.state["robot"]["eef_position_world_m"],
                            start_quaternion_xyzw=before.state["robot"][
                                "eef_quaternion_xyzw"
                            ],
                            primitive=action,
                            **args,
                        )
                    except (ValueError, TypeError) as exc:
                        return self._arg_error(str(exc))
                    payload: dict[str, Any] = {
                        "motion_attempted": True,
                        "_started": started,
                    }
                    if point is not None:
                        payload["grounding"] = point
                    try:
                        prim, native_args, execution = obs_mod.execute_ee_pose_motion(
                            self._env,
                            primitive=action,
                            path=path,
                            cameras=ROBOPAINT_CAMERAS,
                        )
                        payload.update(
                            status="completed"
                            if execution.get("ok")
                            else "execution_failed",
                            native_tool=prim,
                            native_arguments=native_args,
                            execution=execution,
                        )
                    except ToolCancelled as exc:
                        payload.update(status="interrupted", error=str(exc))
                    except Exception as exc:
                        payload.update(
                            status="infrastructure_error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    return ToolResult(data={"_motion": payload})

                self._actions_executed += 1
                counted = True
                result["elapsed_s"] = time.perf_counter() - started
                state = self._snapshot_state()
                command = {"action": action, **args}
                if target is not None:
                    command["target"] = target.model_dump(mode="json")
                self._record_receipt(command, result)
                data = {"result": result, "state": state}
                if action == "finish":
                    self._stop_reason = "finish_requested"
                    data.update(
                        sf.format_terminal_record(stop_reason=self._stop_reason, **args)
                    )
                return ToolResult(data=data)
            except ToolCancelled as exc:
                return sf.cancelled_result(
                    exc, state_certain=self._recapture_after_cancel()
                )
            except Exception as exc:
                if attempted and not counted:
                    self._actions_executed += 1
                err = f"{type(exc).__name__}: {exc}"
                return self._terminal_receipt(
                    "execution_state_unknown",
                    err,
                    err,
                    obs_id,
                    started,
                    self._safe_state(obs_id),
                )

    def _run_move_pose(
        self,
        *,
        xyz: Vec3 | None,
        target: RoboPaintMolmoTarget | None,
        quaternion_xyzw: Quat4 | None,
        max_steps: int,
    ) -> ToolResult:
        if xyz is None and target is None and quaternion_xyzw is None:
            return self._arg_error("provide xyz, target or quaternion_xyzw")
        if quaternion_xyzw is not None and not sf.is_unit_quaternion(quaternion_xyzw):
            return self._arg_error("quaternion_xyzw must be unit length")
        return self._run_action(
            "move_pose",
            target=target,
            xyz=list(xyz) if xyz is not None else None,
            quaternion_xyzw=quaternion_xyzw,
            max_steps=max_steps,
        )

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: RoboPaintMolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """One streamed brush-tip pose target; max_steps is sampled at 20 Hz.

        Args:
            target: Molmo-grounded visible surface target with optional offset_xyz.
            quaternion_xyzw: Absolute world-from-brush-tip quaternion [x,y,z,w].
            max_steps: Number of 20 Hz interpolated tip targets; at most 200 per call.
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=None,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            max_steps=max_steps,
        )

    @tool(name="move_pose")
    def _move_pose_numeric(
        self,
        xyz: Vec3 | None = None,
        quaternion_xyzw: Quat4 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """One streamed brush-tip pose target; max_steps is sampled at 20 Hz.

        Args:
            xyz: Absolute brush-tip position in RoboPaint world meters.
            quaternion_xyzw: Absolute world-from-brush-tip quaternion [x,y,z,w].
            max_steps: Number of 20 Hz interpolated tip targets; at most 200 per call.
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=xyz, target=None, quaternion_xyzw=quaternion_xyzw, max_steps=max_steps
        )

    @tool
    def move_delta(
        self,
        dxyz: Vec3 = (0.0, 0.0, 0.0),
        rotation_vector_world: Vec3 | None = None,
        max_steps: MaxSteps = obs_mod.DEFAULT_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Relative world-frame brush-tip displacement and/or world-axis rotation streamed at 20 Hz.

        Args:
            dxyz: Relative world displacement [dx, dy, dz] in meters.
            rotation_vector_world: World-axis rotation increment in radians.
            max_steps: Number of 20 Hz interpolated tip targets; at most 200 per call.
            explanation: Optional brief English action intent (logged only).
        """
        if not any(dxyz) and (
            rotation_vector_world is None or not any(rotation_vector_world)
        ):
            return self._arg_error("provide a nonzero dxyz or rotation_vector_world")
        return self._run_action(
            "move_delta",
            dxyz=dxyz,
            rotation_vector_world=rotation_vector_world,
            max_steps=max_steps,
        )

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: RoboPaintCamera = "canvas_cam",
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Locate one visible surface point matching ``query`` in the current cached RoboPaint RGB-D frame via Molmo.

        Args:
            query: Visual description of the target landmark or surface.
            camera: Camera name (default 'canvas_cam').
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_action(
            "ground", target=RoboPaintMolmoTarget(query=query, camera=camera)
        )

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """End the agent phase so the external RoboPaint standard service can grade the live sheet.

        Args:
            status: Use success when the drawing is ready for the external grader, or stuck if the budget is exhausted. The status is a request to finish.
            summary: Concise final summary.
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_action("finish", status=status, summary=summary)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read-only snapshot of current RoboPaint state (description set at registration)."""
        try:
            return ToolResult(data=self._snapshot_state())
        except ToolCancelled as exc:
            return sf.cancelled_result(
                exc, state_certain=self._recapture_after_cancel()
            )

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    def _observe_unknown(self, summary: str) -> ToolResult:
        self._stop_reason = "execution_state_unknown"
        term = sf.format_terminal_record(
            stop_reason=self._stop_reason, status="failure", summary=summary
        )
        return ToolResult(
            data={"state": self._safe_state(), "images": [], **term},
            execution_uncertain=True,
        )

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached RoboPaint state and 5 PNGs (4 live 512x512 + original target)."""
        with self._state_lock:
            if self.is_state_unknown:
                return self._observe_unknown(
                    "Previous infrastructure error left physical state unknown."
                )
            try:
                frame = self._frame
                step = frame.record.step_idx
                if self._acts_since_observe or step != self._last_observed_step:
                    self._refs.clear(keep_step=step)
                    self._last_observed_step, self._acts_since_observe = step, False
                st = self._snapshot_state()
            except ToolCancelled as exc:
                if not self._recapture_after_cancel():
                    return self._observe_unknown(str(exc))
                return sf.cancelled_result(exc, state_certain=True)
        metas, pngs = frame.images()
        return ToolResult(data={"state": st, "images": metas}, images=pngs)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._closed = True
            try:
                self._env.close()
            except Exception as exc:
                logger.warning("failed to close RoboPaint env client: %s", exc)
