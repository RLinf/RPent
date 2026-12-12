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

"""Lento five-primitive Toolkit surface for LIBERO.

Registers ONLY:
- ``robo.*`` primitives: ``move_pose``, ``move_delta``, ``set_gripper``, ``ground``, ``finish``
- ``data.*`` tools: ``data_state``, ``data_read``
- host-only observation tool: ``observe``
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.tools.lento.semantic_map import SemanticMap
from robots.libero import tools as libero_tools
from robots.libero.lento.motion import (
    MAX_DELTA_NORM_M,
    DynamicMotionConfig,
    move_delta_lento,
    move_pose_lento,
    move_to_lento,
    pitch_of_quat,
    resolve_gripper_cmd,
    set_gripper_lento,
    wrap_angle,
    yaw_of_quat,
)
from robots.libero.lento.observation import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_DATA_BYTES,
    STATE_SCHEMA,
    LentoObservation,
    LentoObservationCache,
    MolmoSurfaceGrounding,
    ObservationRefs,
    PixelGrounding,
)
from robots.libero.toolkit import _capture_libero_call
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, Toolkit
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("libero_lento_toolkit")

LENTO_ACT_TOOLS = frozenset(
    {"move_pose", "move_delta", "set_gripper", "ground", "finish"}
)
LENTO_AVAILABLE_PRIMITIVES = [
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
]

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PositiveFiniteFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Vec3 = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Quat4 = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]
PixelXY = Annotated[list[int], Field(min_length=2, max_length=2)]
CameraName = Literal["agentview", "wrist"]
GripFloat = Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)]
GripCommand = GripFloat | Literal["hold"]
ExplanationText = Annotated[str, Field(min_length=1, max_length=800)]


def compute_xy_velocity_lead(
    prev_xyz: Sequence[float],
    now_xyz: Sequence[float],
    dt_s: float,
    eef_xyz: Sequence[float],
    *,
    coarse_speed_mps: float = 0.55,
    lead_gain: float = 0.65,
    max_lead_m: float = 0.07,
    min_speed_mps: float = 0.012,
    max_speed_mps: float = 0.25,
) -> dict[str, Any]:
    """Estimate target XY velocity across two frames and return a bounded lead offset."""
    if not math.isfinite(dt_s) or not 0.20 <= dt_s <= 4.0:
        return {
            "applied": False,
            "reason": "dt_out_of_range",
            "dt_s": dt_s,
            "lead_xy_m": [0.0, 0.0],
        }
    p0 = np.asarray(prev_xyz, dtype=np.float64)
    p1 = np.asarray(now_xyz, dtype=np.float64)
    pe = np.asarray(eef_xyz, dtype=np.float64)
    if (
        p0.shape != (3,)
        or p1.shape != (3,)
        or pe.shape != (3,)
        or not (
            np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(pe).all()
        )
    ):
        return {
            "applied": False,
            "reason": "non_finite",
            "dt_s": dt_s,
            "lead_xy_m": [0.0, 0.0],
        }
    vel_xy = (p1[:2] - p0[:2]) / float(dt_s)
    speed = float(np.linalg.norm(vel_xy))
    if speed < min_speed_mps:
        return {
            "applied": False,
            "reason": "below_min_speed",
            "dt_s": round(dt_s, 4),
            "speed_mps": round(speed, 4),
            "lead_xy_m": [0.0, 0.0],
        }
    if speed > max_speed_mps:
        return {
            "applied": False,
            "reason": "above_max_speed",
            "dt_s": round(dt_s, 4),
            "speed_mps": round(speed, 4),
            "lead_xy_m": [0.0, 0.0],
        }
    dist_3d = float(np.linalg.norm(p1 - pe))
    t_fly = min(0.15 + dist_3d / max(float(coarse_speed_mps), 1e-3), 1.2)
    lead_xy = vel_xy * (float(lead_gain) * t_fly)
    lead_norm = float(np.linalg.norm(lead_xy))
    if lead_norm > max_lead_m > 0.0:
        lead_xy = lead_xy * (float(max_lead_m) / lead_norm)
    return {
        "applied": True,
        "dt_s": round(float(dt_s), 4),
        "speed_mps": round(speed, 4),
        "vel_xy_mps": [round(float(vel_xy[0]), 4), round(float(vel_xy[1]), 4)],
        "t_fly_s": round(float(t_fly), 4),
        "lead_xy_m": [float(lead_xy[0]), float(lead_xy[1])],
    }


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


def _is_finite_vec(values: Any, length: int) -> bool:
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != length:
        return False
    return all(_is_finite_number(v) for v in values)


class PixelTarget(BaseModel):
    """Pixel-selected visible surface target in the current 512x512 camera image."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pixel_xy: PixelXY = Field(
        description="Selected [column, row] pixel in the current 512x512 camera image; origin top-left."
    )
    observation_id: Annotated[str, Field(min_length=1)] = Field(
        description="ID of the current observation used to select this pixel."
    )
    camera: CameraName = "agentview"
    offset_xyz: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class MolmoTarget(BaseModel):
    """Molmo-grounded visible surface target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    query: Annotated[str, Field(min_length=1)] = Field(
        description="Precise visual description of the visible target surface point."
    )
    camera: CameraName = "agentview"
    offset_xyz: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class LentoLiberoToolkit(Toolkit):
    """LIBERO toolkit exposing the Lento five-primitive surface + data.* + observe."""

    # Lento motion tools capture their own 512x512 boundary observations and
    # return structured {"result": ..., "state": ...} receipts directly.
    _capture_observations = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None = None,
        pointing_mode: Literal["pixel", "molmo"] = "pixel",
        image_size: int = DEFAULT_IMAGE_SIZE,
        max_data_bytes: int = DEFAULT_MAX_DATA_BYTES,
        state_output_dir: Path | str | None = None,
        mode: str = "evaluation",
        dynamic_motion: DynamicMotionConfig | None = None,
    ) -> None:
        if mode != "evaluation":
            raise ValueError(
                f"Lento LIBERO surface supports evaluation only, got mode={mode!r}"
            )
        if pointing_mode not in {"pixel", "molmo"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and runtime_kwargs.get("molmo_client") is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")

        self._pointing_mode: Literal["pixel", "molmo"] = pointing_mode
        self._state_output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(self._state_output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=None,
            action_model_available=False,
        )
        del memory  # Lento mode runs without RPent task memory.

        self._state_lock = threading.RLock()
        self._solved = False
        self._actions_executed = 0
        self._control_steps = 0
        self._stop_reason: str | None = None
        self._task_language: str = ""
        self._refs = ObservationRefs(max_bytes=max_data_bytes)
        self._last_observed_id: str | None = None
        self._acts_since_observe = False
        self._semantic_map: SemanticMap | None = None
        self._map_error: str | None = None
        self._dynamic_motion: DynamicMotionConfig = (
            dynamic_motion if dynamic_motion is not None else DynamicMotionConfig()
        )
        self._prev_boundary_obs: LentoObservation | None = None

        self._init_primitives(runtime_kwargs=runtime_kwargs, image_size=image_size)
        self._register_lento_tools()

    # ------------------------------------------------------------------
    # Initialization & registration
    # ------------------------------------------------------------------

    def _register_common_tools(self) -> None:
        # Lento surface registers its own exact 8-tool contract in _register_lento_tools.
        return

    def _init_primitives(
        self, *, runtime_kwargs: dict[str, Any], image_size: int
    ) -> None:
        self._state.reset()
        kwargs = dict(runtime_kwargs)
        molmo_client = kwargs.pop("molmo_client", None)
        semantic_map_frontend = kwargs.pop("semantic_map_frontend", None)
        semantic_map = kwargs.pop("semantic_map", None)
        kwargs.pop("geometry_grounder", None)
        kwargs.pop("model", None)
        kwargs.pop("sam3_client", None)
        env = kwargs["env"]
        wrapped_env = CapturingEnvClient(
            env,
            self._state,
            capture_call=partial(_capture_libero_call, env),
        )
        self._primitives = libero_tools.LiberoPrimitives(
            env=wrapped_env,
            model=None,
            sam3_client=None,
            check_cancelled=self.raise_if_cancelled,
            molmo_client=molmo_client,
            policy_kind=None,
        )
        self._primitives.reset()
        self._primitives.start_recording()
        if hasattr(self._primitives.env, "get_task_language"):
            self._task_language = str(self._primitives.env.get_task_language() or "")
        self._observations = LentoObservationCache(
            self._primitives.env, image_size=image_size
        )
        if self._pointing_mode == "pixel":
            self._grounding: PixelGrounding | MolmoSurfaceGrounding = PixelGrounding(
                self._observations
            )
        else:
            self._grounding = MolmoSurfaceGrounding(molmo_client, self._observations)

        # Capture the initial 512x512 RGB-D boundary observation immediately.
        initial_obs = self._observations.capture(control_steps=0)
        if initial_obs.control_steps is not None:
            self._control_steps = int(initial_obs.control_steps)
        self._refs.capture(initial_obs)
        self._last_observed_id = initial_obs.observation_id

        # Warm up and populate the initial semantic map once when enabled
        # (matches Lento startup sequence).
        if semantic_map is not None:
            self._semantic_map = semantic_map
        elif semantic_map_frontend is not None:
            self._semantic_map = SemanticMap(semantic_map_frontend)
        if self._semantic_map is not None:
            try:
                self._semantic_map.refresh(initial_obs)
                self._map_error = None
            except Exception as exc:
                self._map_error = f"{type(exc).__name__}: {exc}"
                logger.warning("initial semantic map refresh failed: %s", exc)

    def _register_lento_tools(self) -> None:
        if self._pointing_mode == "pixel":
            self.add_tool(self._move_pose_pixel)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_gripper)
            self.add_tool(self._ground_pixel)
        else:
            self.add_tool(self._move_pose_molmo)
            self.add_tool(self.move_delta)
            self.add_tool(self.set_gripper)
            self.add_tool(self._ground_molmo)
        self.add_tool(self.finish)
        self.add_tool(self.data_state)
        self.add_tool(self.data_read)
        self.add_tool(self.observe)

    # ------------------------------------------------------------------
    # Overrides for Lento receipt preservation & argument_error wrapping
    # ------------------------------------------------------------------

    def _argument_error_serialized(self, message: str) -> ToolResult:
        try:
            operation = self._scheduler.acquire(readonly=True)
        except ToolCancelled as exc:
            return ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
            )
        try:
            return self._argument_error_result(message)
        finally:
            self._scheduler.release(operation)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Preserve Lento structured ``argument_error`` receipts for ``robo.*`` tools."""
        tool_def = self._tools.get(name)
        if tool_def is not None and name in LENTO_ACT_TOOLS:
            with self._scheduler.condition:
                if self._scheduler.closed:
                    return ToolResult(
                        data={
                            "error": "Toolkit is closed.",
                            "code": "tool_cancelled",
                            "interrupted": True,
                        }
                    )
                if self._scheduler.paused:
                    return ToolResult(
                        data={
                            "error": "Tool calls are paused.",
                            "code": "tool_cancelled",
                            "interrupted": True,
                        }
                    )
            if (
                name == "move_pose"
                and self._pointing_mode == "molmo"
                and "xyz" in input_dict
            ):
                return self._argument_error_serialized(
                    "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
                )
        result = super().execute_tool(name, input_dict)
        if (
            tool_def is not None
            and name in LENTO_ACT_TOOLS
            and result.data.get("error") == f"bad arguments for {name}"
            and "errors" in result.data
        ):
            return self._argument_error_serialized(
                f"bad arguments for {name}: {result.data['errors']}"
            )
        return result

    def _argument_error_result(self, message: str) -> ToolResult:
        started = time.perf_counter()
        try:
            obs = self._observations.get()
            state = self._snapshot_state()
        except ToolCancelled:
            raise
        except Exception as exc:
            return self._infrastructure_error_result(
                error=f"{type(exc).__name__}: {exc}",
                observation_id=None,
                started=started,
                motion_attempted=False,
            )
        return ToolResult(
            data={
                "result": {
                    "status": "argument_error",
                    "error": message,
                    "motion_attempted": False,
                    "observation_id": obs.observation_id,
                    "elapsed_s": 0.0,
                },
                "state": state,
            }
        )

    # ------------------------------------------------------------------
    # State, success, and terminal helpers
    # ------------------------------------------------------------------

    @property
    def primitives(self) -> libero_tools.LiberoPrimitives:
        return self._primitives

    def _check_native_success(self) -> bool:
        env = self._primitives.env
        if hasattr(env, "check_success"):
            try:
                success = bool(env.check_success())
            except Exception as exc:
                logger.warning("native env.check_success() failed: %s", exc)
                raise
        else:
            success = bool(env.terminated)
        if success:
            self._solved = True
        return success

    def _environment_terminal(self) -> bool:
        env = self._primitives.env
        return bool(env.terminated or env.truncated)

    def solved(self) -> bool:
        return self._solved or self._check_native_success()

    def _snapshot_state(
        self,
        *,
        check_native_success: bool = True,
        native_success: bool | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            obs = self._observations.get()
            refs = self._refs.capture(obs)
            if native_success is not None:
                task_success = bool(native_success)
            elif (
                check_native_success and self._stop_reason != "execution_state_unknown"
            ):
                task_success = self._check_native_success()
            else:
                task_success = self._solved
            env_terminal = self._environment_terminal()
            map_view: dict[str, Any] | None = None
            if self._semantic_map is not None:
                raw_map = self._semantic_map.view()
                map_view = {k: v for k, v in raw_map.items() if k != "timing"}
                map_view["status"] = (
                    "unavailable"
                    if map_view["observation_id"] is None
                    else "current"
                    if map_view["observation_id"] == obs.observation_id
                    else "historical"
                )
                if self._map_error:
                    map_view["error"] = self._map_error
            return {
                "schema": STATE_SCHEMA,
                "task": self._task_language,
                "available_primitives": list(LENTO_AVAILABLE_PRIMITIVES),
                "pointing_mode": self._pointing_mode,
                "observation_id": obs.observation_id,
                "robot": obs.robot(),
                "semantic_map": map_view,
                "measurements": deepcopy(self._grounding.measurements),
                "actions_executed": self._actions_executed,
                "task_success": task_success,
                "observation_refs": refs,
                "environment_terminal": env_terminal,
            }

    def _terminal_fields(
        self,
        *,
        stop_reason: str,
        status: str,
        summary: str,
    ) -> dict[str, Any]:
        self._stop_reason = stop_reason
        return {
            "_finish": True,
            "status": status,
            "summary": summary,
            "stop_reason": stop_reason,
        }

    def _post_motion_terminal(
        self,
        result: dict[str, Any] | None = None,
        *,
        native_success: bool | None = None,
    ) -> dict[str, Any] | None:
        if result is not None and result.get("status") == "infrastructure_error":
            return self._terminal_fields(
                stop_reason="execution_state_unknown",
                status="failure",
                summary=str(
                    result.get("error")
                    or "Unknown physical state after infrastructure error."
                ),
            )
        if self._stop_reason == "execution_state_unknown":
            return self._terminal_fields(
                stop_reason="execution_state_unknown",
                status="failure",
                summary="Previous infrastructure error left physical state unknown.",
            )
        is_success = (
            self._check_native_success()
            if native_success is None
            else bool(native_success)
        )
        if is_success:
            return self._terminal_fields(
                stop_reason="native_task_success",
                status="success",
                summary="Native environment reported task success.",
            )
        if self._environment_terminal():
            return self._terminal_fields(
                stop_reason="environment_terminal",
                status="failure",
                summary="Environment reached terminal state without native task success.",
            )
        return None

    def _safe_snapshot_state(
        self,
        *,
        check_native_success: bool = False,
        fallback_observation_id: str | None = None,
    ) -> dict[str, Any]:
        """Snapshot state without letting cache/env errors mask an infrastructure receipt."""
        try:
            return self._snapshot_state(check_native_success=check_native_success)
        except Exception as exc:
            logger.warning("fallback state snapshot failed: %s", exc)
            return {
                "schema": STATE_SCHEMA,
                "task": self._task_language,
                "available_primitives": list(LENTO_AVAILABLE_PRIMITIVES),
                "pointing_mode": self._pointing_mode,
                "observation_id": fallback_observation_id,
                "robot": None,
                "semantic_map": None,
                "measurements": deepcopy(self._grounding.measurements),
                "actions_executed": self._actions_executed,
                "task_success": self._solved,
                "observation_refs": [],
                "environment_terminal": False,
            }

    def _infrastructure_error_result(
        self,
        *,
        error: str,
        observation_id: str | None,
        started: float,
        motion_attempted: bool = False,
    ) -> ToolResult:
        """Fail-closed structured receipt matching Lento ``execution_state_unknown``."""
        self._actions_executed += 1
        result: dict[str, Any] = {
            "status": "infrastructure_error",
            "error": error,
            "motion_attempted": motion_attempted,
            "observation_id": observation_id,
            "elapsed_s": time.perf_counter() - started,
        }
        terminal = self._terminal_fields(
            stop_reason="execution_state_unknown",
            status="failure",
            summary=error,
        )
        return ToolResult(
            data={
                "result": result,
                "state": self._safe_snapshot_state(
                    check_native_success=False,
                    fallback_observation_id=observation_id,
                ),
                **terminal,
            }
        )

    def _record_boundary_step(
        self,
        *,
        action_name: str,
        result_payload: dict[str, Any],
        elapsed_s: float,
    ) -> None:
        try:
            obs = self._observations.get()
            robot = obs.robot()
            with self._state.record_step(
                state={
                    "robot0_eef_pos": robot["eef_position_world_m"],
                    "robot0_eef_quat": robot["eef_quaternion_xyzw"],
                    "robot0_gripper_qpos": robot["gripper_qpos_m"],
                    "observation_id": obs.observation_id,
                },
                terminated=bool(self._primitives.env.terminated or self._solved),
                truncated=bool(self._primitives.env.truncated),
                command={"action": action_name},
                result=result_payload,
                elapsed_s=round(elapsed_s, 4),
                extras={"task_language": self._task_language},
            ):
                pass
        except Exception as exc:
            logger.warning("failed to record Lento step %s: %s", action_name, exc)

    def _finalize_motion_response(
        self,
        *,
        action_name: str,
        result: dict[str, Any],
        started: float,
        fallback_observation_id: str | None,
    ) -> ToolResult:
        """Package a post-motion receipt, failing closed if state/terminal queries fail."""
        self._actions_executed += 1
        result["elapsed_s"] = time.perf_counter() - started
        result.setdefault("motion_attempted", True)
        if result.get("observation_id") is None and fallback_observation_id is not None:
            result["observation_id"] = fallback_observation_id
        self._record_boundary_step(
            action_name=action_name,
            result_payload=result,
            elapsed_s=result["elapsed_s"],
        )
        is_infra = result.get("status") == "infrastructure_error"
        try:
            native_success = (
                self._solved
                if (is_infra or self._stop_reason == "execution_state_unknown")
                else self._check_native_success()
            )
            state = self._snapshot_state(
                check_native_success=False,
                native_success=native_success,
            )
            terminal = self._post_motion_terminal(
                result,
                native_success=native_success,
            )
        except ToolCancelled:
            raise
        except Exception as exc:
            prior_error = result.get("error")
            if prior_error is not None and "execution_error" not in result:
                result["execution_error"] = prior_error
            result["status"] = "infrastructure_error"
            result["error"] = (
                f"post-motion state/terminal query failed: {type(exc).__name__}: {exc}"
            )
            result["motion_attempted"] = True
            terminal = self._terminal_fields(
                stop_reason="execution_state_unknown",
                status="failure",
                summary=result["error"],
            )
            state = self._safe_snapshot_state(
                check_native_success=False,
                fallback_observation_id=result.get("observation_id")
                or fallback_observation_id,
            )
        payload: dict[str, Any] = {"result": result, "state": state}
        if terminal:
            payload.update(terminal)
        return ToolResult(data=payload)

    def _check_already_terminal_before_motion(
        self, started: float
    ) -> ToolResult | None:
        obs_id: str | None = None
        try:
            obs = self._observations.get()
            obs_id = obs.observation_id
            native_success = (
                self._solved
                if self._stop_reason == "execution_state_unknown"
                else self._check_native_success()
            )
            terminal = self._post_motion_terminal(native_success=native_success)
        except ToolCancelled:
            raise
        except Exception as exc:
            return self._infrastructure_error_result(
                error=f"{type(exc).__name__}: {exc}",
                observation_id=obs_id,
                started=started,
                motion_attempted=False,
            )
        if terminal is None:
            return None
        is_unknown = terminal.get("stop_reason") == "execution_state_unknown"
        try:
            state = (
                self._safe_snapshot_state(
                    check_native_success=False,
                    fallback_observation_id=obs_id,
                )
                if is_unknown
                else self._snapshot_state(
                    check_native_success=False,
                    native_success=native_success,
                )
            )
        except ToolCancelled:
            raise
        except Exception as exc:
            return self._infrastructure_error_result(
                error=f"{type(exc).__name__}: {exc}",
                observation_id=obs_id,
                started=started,
                motion_attempted=False,
            )
        return ToolResult(
            data={
                "result": {
                    "status": "infrastructure_error"
                    if is_unknown
                    else "execution_failed",
                    "error": (
                        "previous infrastructure error left physical state unknown; no control executed"
                        if is_unknown
                        else "episode terminal; no control executed"
                    ),
                    "motion_attempted": False,
                    "observation_id": obs_id,
                    "elapsed_s": time.perf_counter() - started,
                },
                "state": state,
                **terminal,
            }
        )

    def _apply_orientation_check(
        self,
        result: dict[str, Any],
        after_obs: LentoObservation,
        *,
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        ori_tol: float | None,
    ) -> None:
        tol = 0.05 if ori_tol is None else float(ori_tol)
        actual_quat = after_obs.robot()["eef_quaternion_xyzw"]
        if not _is_finite_vec(actual_quat, 4) or (
            float(np.linalg.norm(np.asarray(actual_quat, dtype=np.float64))) <= 1e-12
        ):
            raise ValueError(
                f"invalid post-motion eef_quaternion_xyzw: {actual_quat!r}"
            )
        if quaternion_xyzw is not None:
            geodesic = float(
                (
                    Rotation.from_quat(quaternion_xyzw)
                    * Rotation.from_quat(actual_quat).inv()
                ).magnitude()
            )
            if not math.isfinite(geodesic):
                raise ValueError(f"non-finite geodesic orientation error: {geodesic!r}")
            result["orientation_error_rad"] = {"geodesic": geodesic}
            if geodesic > tol:
                result["status"] = "execution_failed"
            return
        if target_pitch is not None or target_yaw is not None:
            errors: dict[str, float] = {}
            if target_pitch is not None:
                errors["target_pitch"] = wrap_angle(
                    float(target_pitch) - pitch_of_quat(actual_quat)
                )
            if target_yaw is not None:
                errors["target_yaw"] = wrap_angle(
                    float(target_yaw) - yaw_of_quat(actual_quat)
                )
            if not all(math.isfinite(val) for val in errors.values()):
                raise ValueError(f"non-finite orientation errors: {errors!r}")
            result["orientation_error_rad"] = errors
            if any(abs(val) > tol for val in errors.values()):
                result["status"] = "execution_failed"

    def _make_step_callback(
        self, *, target_pos: Sequence[float] | None = None
    ) -> Callable[[], None]:
        target_list = (
            [round(float(val), 4) for val in target_pos]
            if target_pos is not None
            else None
        )
        act_step = 0

        def _on_step() -> None:
            nonlocal act_step
            act_step += 1
            with self._state_lock:
                self._control_steps += 1
                control_steps = self._control_steps
            self._notify_control_step(
                step_index=act_step,
                control_steps=control_steps,
                target_pos=target_list,
            )

        return _on_step

    def _notify_control_step(
        self,
        *,
        step_index: int,
        control_steps: int,
        target_pos: list[float] | None,
    ) -> None:
        if not self.has_act_step_observer:
            return
        obs = self._primitives._last_obs
        if obs is None:
            return
        frames: list[dict[str, Any]] = []
        # LiberoEnv returns main_images/wrist_images rotated 180 deg (Pi0 convention);
        # horizontal flip aligns them with top-down LentoObservation reference frames.
        # Pass zero-copy strided views; the background observer materializes contiguously.
        main_img = obs.get("main_images")
        if main_img is not None:
            frames.append(
                {
                    "camera": "agentview",
                    "rgb": np.asarray(main_img, dtype=np.uint8)[:, ::-1],
                }
            )
        wrist_img = obs.get("wrist_images")
        if wrist_img is not None:
            frames.append(
                {
                    "camera": "eye_in_hand",
                    "rgb": np.asarray(wrist_img, dtype=np.uint8)[:, ::-1],
                }
            )
        states_arr = np.asarray(obs["states"], dtype=np.float64)
        payload: dict[str, Any] = {
            "step_index": step_index,
            "control_steps": control_steps,
            "eef_pos": [round(float(val), 4) for val in states_arr[:3]],
            "gripper_qpos": [round(float(val), 4) for val in states_arr[6:8]],
            "frames": frames,
        }
        if target_pos is not None:
            payload["target_pos"] = target_pos
        self.notify_act_step(payload)

    def _finalize_motion_capture(
        self,
        result: dict[str, Any],
        *,
        motion_attempted: bool,
        cancelled: bool,
        has_ori: bool = False,
        quaternion_xyzw: list[float] | None = None,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        ori_tol: float | None = None,
    ) -> None:
        result["motion_attempted"] = motion_attempted
        with self._scheduler.condition:
            is_closed = self._scheduler.closed
        if is_closed:
            return
        try:
            prev_cur = self._observations.current
            after_obs = self._observations.capture(control_steps=self._control_steps)
            if (
                prev_cur is not None
                and (after_obs.captured_at_monotonic - prev_cur.captured_at_monotonic)
                >= 0.20
            ):
                self._prev_boundary_obs = prev_cur
            if after_obs.control_steps is not None:
                self._control_steps = int(after_obs.control_steps)
        except Exception as exc:
            logger.warning("failed to capture post-motion observation: %s", exc)
            if not cancelled:
                prior_error = result.get("error")
                if prior_error is not None:
                    result["execution_error"] = prior_error
                result["status"] = "infrastructure_error"
                result["error"] = f"post-motion observation capture failed: {exc}"
                if "observation_id" not in result:
                    try:
                        result["observation_id"] = (
                            self._observations.get().observation_id
                        )
                    except Exception:
                        result["observation_id"] = None
            return
        result["observation_id"] = after_obs.observation_id
        if not cancelled and self._semantic_map is not None:
            try:
                self._semantic_map.refresh(after_obs)
                self._map_error = None
                result["semantic_refresh_s"] = self._semantic_map.last_timing[
                    "refresh_s"
                ]
            except Exception as exc:
                self._map_error = f"{type(exc).__name__}: {exc}"
                result["map_error"] = self._map_error
                logger.warning("semantic map refresh failed: %s", exc)
        if not cancelled and has_ori and "execution" in result:
            try:
                self._apply_orientation_check(
                    result,
                    after_obs,
                    quaternion_xyzw=quaternion_xyzw,
                    target_pitch=target_pitch,
                    target_yaw=target_yaw,
                    ori_tol=ori_tol,
                )
            except ToolCancelled:
                raise
            except Exception as exc:
                logger.warning("post-motion orientation check failed: %s", exc)
                prior_error = result.get("error")
                if prior_error is not None and "execution_error" not in result:
                    result["execution_error"] = prior_error
                result["status"] = "infrastructure_error"
                result["error"] = (
                    f"post-motion orientation check failed: {type(exc).__name__}: {exc}"
                )

    def _run_move_pose(
        self,
        *,
        xyz: list[float] | None,
        target: PixelTarget | MolmoTarget | None,
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        gripper: GripCommand,
        max_steps: int | None,
        tol: float,
        step_clip: float | None,
        action_scale: float | None,
        pitch_step: float | None,
        yaw_step: float | None,
        ori_tol: float | None,
        explanation: str | None,
    ) -> ToolResult:
        del explanation  # Logged by caller; never forwarded to controller.
        started = time.perf_counter()

        # Validate combinations and finiteness before touching hardware/sim.
        if self._pointing_mode == "molmo" and xyz is not None:
            return self._argument_error_result(
                "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
            )
        if xyz is not None and target is not None:
            return self._argument_error_result("supply exactly one of xyz or target")
        if xyz is not None and not _is_finite_vec(xyz, 3):
            return self._argument_error_result("xyz must be 3 finite numbers")
        if target is not None and not _is_finite_vec(target.offset_xyz, 3):
            return self._argument_error_result("offset_xyz must be 3 finite numbers")
        has_ori = (
            quaternion_xyzw is not None
            or target_pitch is not None
            or target_yaw is not None
        )
        if xyz is None and target is None and not has_ori:
            return self._argument_error_result(
                "supply a position or orientation target"
            )
        if quaternion_xyzw is not None:
            if target_pitch is not None or target_yaw is not None:
                return self._argument_error_result(
                    "choose quaternion_xyzw or legacy pitch/yaw"
                )
            if not _is_finite_vec(quaternion_xyzw, 4):
                return self._argument_error_result(
                    "quaternion_xyzw must be 4 finite numbers"
                )
            q_arr = np.asarray(quaternion_xyzw, dtype=float)
            if abs(float(np.linalg.norm(q_arr)) - 1.0) > 0.01:
                return self._argument_error_result(
                    "quaternion_xyzw must be unit length"
                )
        for name, val in (
            ("target_pitch", target_pitch),
            ("target_yaw", target_yaw),
        ):
            if val is not None and not _is_finite_number(val):
                return self._argument_error_result(f"{name} must be a finite number")
        for name, val in (
            ("tol", tol),
            ("step_clip", step_clip),
            ("action_scale", action_scale),
            ("pitch_step", pitch_step),
            ("yaw_step", yaw_step),
            ("ori_tol", ori_tol),
        ):
            if val is not None and (not _is_finite_number(val) or float(val) <= 0.0):
                return self._argument_error_result(
                    f"{name} must be a finite positive number"
                )
        if not has_ori and any(v is not None for v in (pitch_step, yaw_step, ori_tol)):
            return self._argument_error_result(
                "pitch_step, yaw_step and ori_tol require an orientation target"
            )
        try:
            resolve_gripper_cmd(gripper)
        except ValueError as exc:
            return self._argument_error_result(str(exc))

        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        result: dict[str, Any] = {}
        motion_attempted = False
        self._acts_since_observe = True

        # Resolve target XYZ.
        target_xyz: list[float]
        vel_prev_obs: LentoObservation | None = None
        ground_obs = before
        if target is not None:
            if self._dynamic_motion.dynamic_feedforward and isinstance(
                target, MolmoTarget
            ):
                age_s = (
                    time.monotonic() - float(before.captured_at_monotonic)
                    if before.captured_at_monotonic > 0.0
                    else 0.0
                )
                if age_s >= 0.15:
                    try:
                        vel_prev_obs = before
                        ground_obs = self._observations.capture(
                            control_steps=self._control_steps
                        )
                        if ground_obs.control_steps is not None:
                            self._control_steps = int(ground_obs.control_steps)
                        self._prev_boundary_obs = vel_prev_obs
                    except Exception as exc:
                        logger.warning("pre-ground fresh capture failed: %s", exc)
                        ground_obs = before
                else:
                    vel_prev_obs = self._prev_boundary_obs
            try:
                if isinstance(target, PixelTarget):
                    point = self._grounding.ground_pixel(
                        target.pixel_xy, target.camera, target.observation_id
                    )
                else:
                    point = self._grounding.ground(target.query, target.camera)
            except ToolCancelled:
                raise
            except (ValueError, TypeError) as exc:
                return self._argument_error_result(str(exc))
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=ground_obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            if not point["found"]:
                self._actions_executed += 1
                result = {
                    "status": "localization_failed",
                    "grounding": point,
                    "motion_attempted": False,
                    "observation_id": before.observation_id,
                    "elapsed_s": time.perf_counter() - started,
                }
                try:
                    state = self._snapshot_state()
                except ToolCancelled:
                    raise
                except Exception as exc:
                    return self._infrastructure_error_result(
                        error=f"{type(exc).__name__}: {exc}",
                        observation_id=before.observation_id,
                        started=started,
                        motion_attempted=False,
                    )
                return ToolResult(data={"result": result, "state": state})
            target_xyz = (
                np.asarray(point["world_xyz"], dtype=float)
                + np.asarray(target.offset_xyz, dtype=float)
            ).tolist()
            if (
                self._dynamic_motion.dynamic_feedforward
                and isinstance(target, MolmoTarget)
                and target.camera == "agentview"
                and vel_prev_obs is not None
                and isinstance(self._grounding, MolmoSurfaceGrounding)
            ):
                dt_s = float(
                    ground_obs.captured_at_monotonic
                    - vel_prev_obs.captured_at_monotonic
                )
                if 0.20 <= dt_s <= 4.0:
                    try:
                        prev_point = self._grounding.ground_on_observation(
                            vel_prev_obs, target.query, target.camera, record=False
                        )
                    except Exception as exc:
                        logger.debug(
                            "velocity-lead previous-frame grounding skipped: %s", exc
                        )
                        prev_point = {"found": False}
                    if prev_point.get("found") and "world_xyz" in prev_point:
                        lead_info = compute_xy_velocity_lead(
                            prev_point["world_xyz"],
                            point["world_xyz"],
                            dt_s,
                            ground_obs.robot()["eef_position_world_m"],
                        )
                        point["lead_feedforward"] = lead_info
                        if lead_info.get("applied"):
                            target_xyz[0] += float(lead_info["lead_xy_m"][0])
                            target_xyz[1] += float(lead_info["lead_xy_m"][1])
            result["grounding"] = point
        elif xyz is not None:
            target_xyz = [float(v) for v in xyz]
        else:
            target_xyz = list(before.robot()["eef_position_world_m"])

        # Execute native OSC servo.
        motion_attempted = True
        native_tool = "move_pose" if has_ori else "move_to"
        native_args: dict[str, Any] = {"xyz": target_xyz, "tol": float(tol)}
        if has_ori:
            native_args["gripper"] = 0.0 if gripper == "hold" else float(gripper)
            if quaternion_xyzw is not None:
                native_args["quaternion_xyzw"] = [float(v) for v in quaternion_xyzw]
            if target_pitch is not None:
                native_args["target_pitch"] = float(target_pitch)
            if target_yaw is not None:
                native_args["target_yaw"] = float(target_yaw)
            if max_steps is not None:
                native_args["max_steps"] = int(max_steps)
            if step_clip is not None:
                native_args["step_clip"] = float(step_clip)
            if action_scale is not None:
                native_args["action_scale"] = float(action_scale)
            if pitch_step is not None:
                native_args["pitch_step"] = float(pitch_step)
            if yaw_step is not None:
                native_args["yaw_step"] = float(yaw_step)
            if ori_tol is not None:
                native_args["ori_tol"] = float(ori_tol)
        else:
            native_args["gripper"] = gripper
            if max_steps is not None:
                native_args["max_steps"] = int(max_steps)
            if step_clip is not None:
                native_args["step_clip"] = float(step_clip)
            if action_scale is not None:
                native_args["action_scale"] = float(action_scale)

        cancelled = False
        step_cb = self._make_step_callback(target_pos=native_args["xyz"])
        try:
            coarse_kw = (
                {"coarse_step_clip": self._dynamic_motion.coarse_step_clip}
                if self._dynamic_motion.coarse_step_clip is not None
                else {}
            )
            if has_ori:
                raw = move_pose_lento(
                    self._primitives,
                    **native_args,
                    **coarse_kw,
                    on_step=step_cb,
                )
            else:
                raw = move_to_lento(
                    self._primitives,
                    **native_args,
                    **coarse_kw,
                    on_step=step_cb,
                )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool=native_tool,
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=motion_attempted,
                cancelled=cancelled,
                has_ori=has_ori,
                quaternion_xyzw=quaternion_xyzw,
                target_pitch=target_pitch,
                target_yaw=target_yaw,
                ori_tol=ori_tol,
            )

        return self._finalize_motion_response(
            action_name="move_pose",
            result=result,
            started=started,
            fallback_observation_id=before.observation_id,
        )

    # ------------------------------------------------------------------
    # Registered robo.* primitives
    # ------------------------------------------------------------------

    @tool(name="move_pose")
    def _move_pose_pixel(
        self,
        xyz: Vec3 | None = None,
        target: PixelTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        target_pitch: FiniteFloat | None = None,
        target_yaw: FiniteFloat | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] | None = None,
        tol: PositiveFiniteFloat = 0.012,
        step_clip: PositiveFiniteFloat | None = None,
        action_scale: PositiveFiniteFloat | None = None,
        pitch_step: PositiveFiniteFloat | None = None,
        yaw_step: PositiveFiniteFloat | None = None,
        ori_tol: PositiveFiniteFloat | None = None,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Absolute native OSC pose servo. Omit orientation to hold it; omit xyz/target to rotate in place.

        Args:
            xyz: Absolute world-frame target [x, y, z] in meters. Mutually exclusive with target.
            target: Pixel surface target {pixel_xy: [col, row], observation_id, camera, offset_xyz}. Mutually exclusive with xyz.
            quaternion_xyzw: Absolute world-from-EEF unit quaternion [x, y, z, w]. Mutually exclusive with target_pitch/target_yaw.
            target_pitch: Absolute native tilt radians atan2(R[1,2], -R[2,2]); not Euler Y pitch.
            target_yaw: Absolute world-Z heading radians atan2(R[1,0], R[0,0]).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 80 position-only, 150 with orientation).
            tol: Position tolerance in meters (default 0.012).
            step_clip: Per-step translation cap in meters (default 0.025 position-only, 0.02 with orientation).
            action_scale: OSC translation scale (default 0.05).
            pitch_step: Per-step pitch/rotation cap in radians (default 0.08).
            yaw_step: Per-step yaw/rotation cap in radians (default 0.08).
            ori_tol: Orientation tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=xyz,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            target_pitch=target_pitch,
            target_yaw=target_yaw,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            step_clip=step_clip,
            action_scale=action_scale,
            pitch_step=pitch_step,
            yaw_step=yaw_step,
            ori_tol=ori_tol,
            explanation=explanation,
        )

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: MolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        target_pitch: FiniteFloat | None = None,
        target_yaw: FiniteFloat | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] | None = None,
        tol: PositiveFiniteFloat = 0.012,
        step_clip: PositiveFiniteFloat | None = None,
        action_scale: PositiveFiniteFloat | None = None,
        pitch_step: PositiveFiniteFloat | None = None,
        yaw_step: PositiveFiniteFloat | None = None,
        ori_tol: PositiveFiniteFloat | None = None,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Absolute native OSC pose servo (Molmo mode: use target.query + offset_xyz; direct xyz is disabled).

        Args:
            target: Molmo surface target {query, camera, offset_xyz}. Omit for orientation-only motion.
            quaternion_xyzw: Absolute world-from-EEF unit quaternion [x, y, z, w]. Mutually exclusive with target_pitch/target_yaw.
            target_pitch: Absolute native tilt radians atan2(R[1,2], -R[2,2]); not Euler Y pitch.
            target_yaw: Absolute world-Z heading radians atan2(R[1,0], R[0,0]).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 80 position-only, 150 with orientation).
            tol: Position tolerance in meters (default 0.012).
            step_clip: Per-step translation cap in meters (default 0.025 position-only, 0.02 with orientation).
            action_scale: OSC translation scale (default 0.05).
            pitch_step: Per-step pitch/rotation cap in radians (default 0.08).
            yaw_step: Per-step yaw/rotation cap in radians (default 0.08).
            ori_tol: Orientation tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        return self._run_move_pose(
            xyz=None,
            target=target,
            quaternion_xyzw=quaternion_xyzw,
            target_pitch=target_pitch,
            target_yaw=target_yaw,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            step_clip=step_clip,
            action_scale=action_scale,
            pitch_step=pitch_step,
            yaw_step=yaw_step,
            ori_tol=ori_tol,
            explanation=explanation,
        )

    @tool
    def move_delta(
        self,
        dxyz: Vec3 | None = None,
        rotation_vector_world: Vec3 | None = None,
        delta_pitch: FiniteFloat | None = None,
        delta_yaw: FiniteFloat | None = None,
        pitch_step: PositiveFiniteFloat | None = None,
        yaw_step: PositiveFiniteFloat | None = None,
        ori_tol: PositiveFiniteFloat | None = None,
        gripper: GripCommand = "hold",
        max_steps: Annotated[int, Field(gt=0, le=1000)] = 120,
        step_clip: PositiveFiniteFloat = 0.008,
        tol: PositiveFiniteFloat = 0.003,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Relative world-XYZ and orientation increment, jointly executed via native OSC.

        Args:
            dxyz: World-axis displacement [dx, dy, dz] in meters (default [0, 0, 0]; norm <= 0.30 m; nonzero for pure translation).
            rotation_vector_world: World-axis rotation vector [rx, ry, rz] in radians; R_goal = Exp(v) @ R_start. Mutually exclusive with delta_pitch/delta_yaw.
            delta_pitch: Relative increment in native pitch (radians) added to start pitch.
            delta_yaw: Relative increment in world-Z yaw (radians) added to start yaw.
            pitch_step: Per-step pitch/rotation cap in radians (rotation only).
            yaw_step: Per-step yaw/rotation cap in radians (rotation only).
            ori_tol: Orientation tolerance in radians (rotation only).
            gripper: -1 opens, +1 closes, 0 or 'hold' preserves actuator preload (default 'hold').
            max_steps: Step budget (default 120; <= 1000 for pure translation).
            step_clip: Per-step translation cap in meters (default 0.008; <= 0.025 for pure translation).
            tol: Position tolerance in meters (default 0.003; <= 0.02 for pure translation).
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()

        if dxyz is not None and not _is_finite_vec(dxyz, 3):
            return self._argument_error_result("dxyz must be 3 finite numbers")
        if rotation_vector_world is not None and not _is_finite_vec(
            rotation_vector_world, 3
        ):
            return self._argument_error_result(
                "rotation_vector_world must be 3 finite numbers"
            )
        for name, val in (
            ("delta_pitch", delta_pitch),
            ("delta_yaw", delta_yaw),
        ):
            if val is not None and not _is_finite_number(val):
                return self._argument_error_result(f"{name} must be a finite number")
        for name, val in (
            ("pitch_step", pitch_step),
            ("yaw_step", yaw_step),
            ("ori_tol", ori_tol),
            ("step_clip", step_clip),
            ("tol", tol),
        ):
            if val is not None and (not _is_finite_number(val) or float(val) <= 0.0):
                return self._argument_error_result(
                    f"{name} must be a finite positive number"
                )

        dxyz_vec = [0.0, 0.0, 0.0] if dxyz is None else [float(v) for v in dxyz]
        delta = np.asarray(dxyz_vec, dtype=float)
        delta_norm = float(np.linalg.norm(delta))
        if not math.isfinite(delta_norm) or delta_norm > MAX_DELTA_NORM_M:
            return self._argument_error_result(
                f"dxyz norm {delta_norm:.4f} m exceeds maximum {MAX_DELTA_NORM_M:.2f} m"
            )
        if rotation_vector_world is not None and (
            delta_pitch is not None or delta_yaw is not None
        ):
            return self._argument_error_result(
                "choose rotation_vector_world or legacy pitch/yaw increments"
            )
        has_rot = (
            rotation_vector_world is not None
            or delta_pitch is not None
            or delta_yaw is not None
        )
        if not has_rot and any(v is not None for v in (pitch_step, yaw_step, ori_tol)):
            return self._argument_error_result(
                "rotation servo options require rotation_vector_world, delta_pitch, or delta_yaw"
            )
        try:
            resolve_gripper_cmd(gripper)
        except ValueError as exc:
            return self._argument_error_result(str(exc))

        if not has_rot:
            if (
                not 0.0 < delta_norm <= MAX_DELTA_NORM_M
                or not 1 <= max_steps <= 1000
                or not 0.0 < step_clip <= 0.025
                or not 0.0 < tol <= 0.02
            ):
                return self._argument_error_result(
                    "bounded finite nonzero XYZ increment (<= 0.30 m) and servo limits required"
                )

        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        self._acts_since_observe = True

        # Rotation-carrying move_delta rewrites to absolute move_pose from execution-start pose.
        if has_rot:
            robot = before.robot()
            start_pos = np.asarray(robot["eef_position_world_m"], dtype=float)
            start_quat = robot["eef_quaternion_xyzw"]
            target_xyz = (start_pos + delta).tolist()
            q_goal: list[float] | None = None
            t_pitch: float | None = None
            t_yaw: float | None = None
            if rotation_vector_world is not None:
                goal_rot = Rotation.from_rotvec(
                    np.asarray(rotation_vector_world, dtype=float)
                ) * Rotation.from_quat(start_quat)
                q_goal = goal_rot.as_quat().tolist()
            else:
                cur_pitch = pitch_of_quat(start_quat)
                cur_yaw = yaw_of_quat(start_quat)
                t_pitch = (
                    None if delta_pitch is None else cur_pitch + float(delta_pitch)
                )
                t_yaw = None if delta_yaw is None else cur_yaw + float(delta_yaw)
            # Note: in Molmo mode, move_delta -> move_pose uses internal _execute_absolute_pose
            # without triggering the external Molmo xyz ban (matches Lento native runtime).
            return self._execute_delta_pose(
                target_xyz=target_xyz,
                quaternion_xyzw=q_goal,
                target_pitch=t_pitch,
                target_yaw=t_yaw,
                gripper=gripper,
                max_steps=max_steps,
                step_clip=step_clip,
                tol=tol,
                pitch_step=pitch_step,
                yaw_step=yaw_step,
                ori_tol=ori_tol,
                started=started,
                fallback_observation_id=before.observation_id,
            )

        # Pure translation path.
        start_pos = np.asarray(before.robot()["eef_position_world_m"], dtype=float)
        target_xyz = (start_pos + delta).tolist()
        native_args = {
            "dxyz": dxyz_vec,
            "gripper": gripper,
            "max_steps": int(max_steps),
            "step_clip": float(step_clip),
            "tol": float(tol),
        }
        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = move_delta_lento(
                self._primitives,
                **native_args,
                **(
                    {"coarse_step_clip": self._dynamic_motion.coarse_step_clip}
                    if self._dynamic_motion.coarse_step_clip is not None
                    else {}
                ),
                on_step=self._make_step_callback(target_pos=target_xyz),
            )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool="move_delta",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
            )

        return self._finalize_motion_response(
            action_name="move_delta",
            result=result,
            started=started,
            fallback_observation_id=before.observation_id,
        )

    def _execute_delta_pose(
        self,
        *,
        target_xyz: list[float],
        quaternion_xyzw: list[float] | None,
        target_pitch: float | None,
        target_yaw: float | None,
        gripper: GripCommand,
        max_steps: int,
        step_clip: float,
        tol: float,
        pitch_step: float | None,
        yaw_step: float | None,
        ori_tol: float | None,
        started: float,
        fallback_observation_id: str | None = None,
    ) -> ToolResult:
        native_args: dict[str, Any] = {
            "xyz": target_xyz,
            "gripper": 0.0 if gripper == "hold" else float(gripper),
            "max_steps": int(max_steps),
            "step_clip": float(step_clip),
            "tol": float(tol),
        }
        if quaternion_xyzw is not None:
            native_args["quaternion_xyzw"] = quaternion_xyzw
        if target_pitch is not None:
            native_args["target_pitch"] = target_pitch
        if target_yaw is not None:
            native_args["target_yaw"] = target_yaw
        if pitch_step is not None:
            native_args["pitch_step"] = float(pitch_step)
        if yaw_step is not None:
            native_args["yaw_step"] = float(yaw_step)
        if ori_tol is not None:
            native_args["ori_tol"] = float(ori_tol)

        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = move_pose_lento(
                self._primitives,
                **native_args,
                **(
                    {"coarse_step_clip": self._dynamic_motion.coarse_step_clip}
                    if self._dynamic_motion.coarse_step_clip is not None
                    else {}
                ),
                on_step=self._make_step_callback(target_pos=target_xyz),
            )
            status = (
                "execution_failed"
                if raw.get("ok") is False or raw.get("error")
                else "completed"
            )
            if raw.get("final_dist_m") is not None and float(
                raw["final_dist_m"]
            ) > float(tol):
                status = "execution_failed"
            result.update(
                status=status,
                native_tool="move_pose",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
                has_ori=True,
                quaternion_xyzw=quaternion_xyzw,
                target_pitch=target_pitch,
                target_yaw=target_yaw,
                ori_tol=ori_tol,
            )

        return self._finalize_motion_response(
            action_name="move_delta",
            result=result,
            started=started,
            fallback_observation_id=fallback_observation_id,
        )

    @tool
    def set_gripper(
        self,
        gripper: GripFloat,
        steps: Annotated[int, Field(gt=0)] = 5,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Hold end-effector pose and drive fingers for ``steps`` controls: -1 opens, +1 closes, 0 holds. Use -1 with steps=20 to release.

        Args:
            gripper: Gripper command (-1 opens, +1 closes, 0 preserves actuator target).
            steps: Number of environment control steps (default 5).
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        try:
            gripper_val = resolve_gripper_cmd(gripper)
        except ValueError as exc:
            return self._argument_error_result(str(exc))

        if early := self._check_already_terminal_before_motion(started):
            return early

        before = self._observations.get()
        self._acts_since_observe = True
        native_args = {"gripper": gripper_val, "steps": int(steps)}
        result: dict[str, Any] = {}
        cancelled = False
        try:
            raw = set_gripper_lento(
                self._primitives,
                **native_args,
                on_step=self._make_step_callback(),
            )
            result.update(
                status="execution_failed" if raw.get("error") else "completed",
                native_tool="set_gripper",
                native_arguments=native_args,
                execution=raw,
            )
        except ToolCancelled:
            cancelled = True
            raise
        except (ValueError, TypeError) as exc:
            result.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._finalize_motion_capture(
                result,
                motion_attempted=True,
                cancelled=cancelled,
            )

        return self._finalize_motion_response(
            action_name="set_gripper",
            result=result,
            started=started,
            fallback_observation_id=before.observation_id,
        )

    @tool(name="ground", readonly=True)
    def _ground_pixel(
        self,
        pixel_xy: PixelXY,
        observation_id: Annotated[str, Field(min_length=1)],
        camera: CameraName = "agentview",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Back-project a selected [column, row] pixel from the current cached 512x512 RGB-D frame to world XYZ meters. Read-only; does not step or re-render.

        Args:
            pixel_xy: 0-based [column, row] pixel (origin top-left, col rightward, row downward).
            observation_id: Current observation_id matching the image where pixel_xy was selected.
            camera: Camera name ('agentview' or 'wrist', default 'agentview').
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            obs_id: str | None = None
            try:
                obs_id = self._observations.get().observation_id
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=None,
                    started=started,
                    motion_attempted=False,
                )
            if self._stop_reason == "execution_state_unknown":
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; no grounding executed",
                    observation_id=obs_id,
                    started=started,
                    motion_attempted=False,
                )
            self._acts_since_observe = True
            try:
                raw = self._grounding.ground_pixel(pixel_xy, camera, observation_id)
            except ToolCancelled:
                raise
            except (ValueError, TypeError) as exc:
                return self._argument_error_result(str(exc))
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs_id,
                    started=started,
                    motion_attempted=False,
                )
            raw["status"] = "completed" if raw["found"] else "localization_failed"
            raw["motion_attempted"] = False
            raw["elapsed_s"] = time.perf_counter() - started
            self._actions_executed += 1
            try:
                state = self._snapshot_state()
            except ToolCancelled:
                raise
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs_id,
                    started=started,
                    motion_attempted=False,
                )
        return ToolResult(data={"result": raw, "state": state})

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: CameraName = "agentview",
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Locate one visible surface point matching ``query`` in the current cached 512x512 RGB-D frame via Molmo and return world XYZ meters. Read-only.

        Args:
            query: Visual description of the target object/part.
            camera: Camera name ('agentview' or 'wrist', default 'agentview').
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            try:
                obs = self._observations.get()
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=None,
                    started=started,
                    motion_attempted=False,
                )
            if self._stop_reason == "execution_state_unknown":
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; no grounding executed",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            self._acts_since_observe = True
            try:
                raw = self._grounding.ground(query, camera)
            except ToolCancelled:
                raise
            except (ValueError, TypeError) as exc:
                return self._argument_error_result(str(exc))
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            raw["status"] = "completed" if raw["found"] else "localization_failed"
            raw["motion_attempted"] = False
            raw["elapsed_s"] = time.perf_counter() - started
            self._actions_executed += 1
            try:
                state = self._snapshot_state()
            except ToolCancelled:
                raise
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
        return ToolResult(data={"result": raw, "state": state})

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: ExplanationText | None = None,
    ) -> ToolResult:
        """Request task completion. ``status='success'`` requires native task_success=true; otherwise returns ``task_not_complete`` and continues.

        Args:
            status: success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains.
            summary: Concise final summary.
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        started = time.perf_counter()
        with self._state_lock:
            self._acts_since_observe = True
            try:
                obs = self._observations.get()
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=None,
                    started=started,
                    motion_attempted=False,
                )
            if self._stop_reason == "execution_state_unknown":
                return self._infrastructure_error_result(
                    error="previous infrastructure error left physical state unknown; cannot confirm finish",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            try:
                native_success = self._check_native_success()
            except ToolCancelled:
                raise
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            accepted = status != "success" or native_success
            result: dict[str, Any] = {
                "status": "completed" if accepted else "task_not_complete",
                "task_success": native_success,
                "finish_requested": status,
                "summary": summary,
                "motion_attempted": False,
                "observation_id": obs.observation_id,
                "elapsed_s": time.perf_counter() - started,
            }
            self._actions_executed += 1
            try:
                state = self._snapshot_state(
                    check_native_success=False,
                    native_success=native_success,
                )
            except ToolCancelled:
                raise
            except Exception as exc:
                return self._infrastructure_error_result(
                    error=f"{type(exc).__name__}: {exc}",
                    observation_id=obs.observation_id,
                    started=started,
                    motion_attempted=False,
                )
            payload: dict[str, Any] = {
                "result": result,
                "state": state,
            }
            if accepted:
                payload.update(
                    self._terminal_fields(
                        stop_reason="finish_requested",
                        status=status,
                        summary=summary,
                    )
                )
        return ToolResult(data=payload)

    # ------------------------------------------------------------------
    # data.* and host-only observe tools
    # ------------------------------------------------------------------

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: eef_position_world_m float[3] in world meters; eef_quaternion_xyzw float[4]; gripper_qpos_m finger joint positions in meters, not opening width; control_steps int or None.
        robot.contact: dict: available bool. When available, contacts.left/right are lists of {token: str, world_contact_xyz: float[3] in world meters, normal_force_n: float}. Tokens are not semantic-map IDs. These LIBERO simulator pad readings do not prove stable possession; unavailable does not mean no contact.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        """
        return ToolResult(data=self._snapshot_state())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._state_lock:
            encoded = self._refs.read_wire(ref)
        return ToolResult(data=encoded)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached Lento state and 512x512 agentview + wrist PNGs."""
        with self._state_lock:
            obs = self._observations.get()
            # Rotate observation refs on every turn boundary after any primitive
            # activity or observation update (matching Lento prepare() semantics),
            # while keeping consecutive observe() calls with no intervening acts
            # idempotent.
            if self._acts_since_observe or obs.observation_id != self._last_observed_id:
                self._refs.clear()
                self._refs.capture(obs)
                self._last_observed_id = obs.observation_id
                self._acts_since_observe = False
            state = self._snapshot_state()
            image_metas, pngs = obs.observe_images()
        return ToolResult(
            data={"state": state, "images": image_metas},
            images=pngs,
        )

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return metadata and PNG bytes for the latest cached observation without mutating refs."""
        with self._state_lock:
            obs = self._observations.get()
            image_metas, pngs = obs.observe_images()
        return image_metas, pngs

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Render live RGB camera PNGs without stepping physics or mutating refs."""
        with self._scheduler.condition:
            is_closed = self._scheduler.closed
        if is_closed:
            return self.snapshot_observation_images()
        with self._state_lock:
            return self._observations.capture_rgb_images()

    def refresh_observation_for_replan(self) -> bool:
        """Capture fresh boundary RGB-D state (and semantic map if enabled) for replanning."""
        with self._scheduler.condition:
            is_closed = self._scheduler.closed
        if is_closed:
            return False
        with self._state_lock:
            obs = self._observations.capture(control_steps=self._control_steps)
            if obs.control_steps is not None:
                self._control_steps = int(obs.control_steps)
            if self._semantic_map is not None:
                try:
                    self._semantic_map.refresh(obs)
                    self._map_error = None
                except Exception as exc:
                    self._map_error = f"{type(exc).__name__}: {exc}"
        return True

    def close(self) -> None:
        """Save the episode video on close."""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as exc:
            logger.warning("failed to save episode video: %s", exc)
