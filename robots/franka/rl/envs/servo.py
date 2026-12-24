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

"""Composable 6-DoF Cartesian pose and gripper servo primitives.

Designed as a standalone mixin (not inheriting ``RecordedPerception``) so it can
be composed both by single-arm ``RecordedPerception`` adapters (``libero``,
``robocasa``, ``robolab``) and by multi-arm per-arm controllers (``ManiSkillArm``).
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.franka.rl import geometry
from rpent.tools import ToolResult


@dataclass(frozen=True)
class ControlConfig:
    """Backend servo limits; planners never set these."""

    position_step_m: float = 0.03
    rotation_step_rad: float = 0.12
    position_tolerance_m: float = 0.004
    rotation_tolerance_rad: float = 0.02
    settle_speed_m: float = 0.001
    settle_speed_rad: float = 0.005
    max_motion_steps: int = 300
    stall_steps: int = 15
    stall_progress_m: float = 0.002
    stall_progress_rad: float = 0.01
    opening_tolerance: float = 0.08
    max_gripper_steps: int = 40
    settle_steps: int = 3
    settle_opening: float = 0.01
    segment_min_score: float = 0.2


@dataclass(frozen=True)
class Measurement:
    """Measured end-effector pose and optional normalized gripper opening."""

    xyz: np.ndarray
    rotation: np.ndarray
    opening: float | None

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pose": {
                "xyz": [round(float(value), 4) for value in self.xyz],
                "orientation_rpy": geometry.rpy_of(self.rotation),
            }
        }
        if self.opening is not None:
            out["opening"] = round(self.opening, 3)
        return out


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)


def _stalled(
    errors: Sequence[tuple[float, float]] | deque[tuple[float, float]],
    config: ControlConfig,
) -> bool:
    if len(errors) <= config.stall_steps:
        return False
    old_d, old_a = errors[-1 - config.stall_steps]
    d, a = errors[-1]
    return old_d - d < config.stall_progress_m and old_a - a < config.stall_progress_rad


class CartesianServoMixin:
    """Shared 6-DoF ``move_to`` and continuous ``set_gripper`` servo loops.

    Host classes must provide:
    - ``_config: ControlConfig``
    - ``coordinates: geometry.Coordinates``
    - ``tool_rotation: np.ndarray``
    - ``ended: bool`` property and ``_ended_reason() -> str``
    - ``_measure_native() -> Measurement``
    - ``_pose_action(current, xyz, rotation) -> tuple[np.ndarray, float, float]``
    - ``_step(action) -> None``
    """

    _config: ControlConfig
    coordinates: geometry.Coordinates
    tool_rotation: np.ndarray

    def measure(self) -> Measurement:
        native = self._measure_native()  # type: ignore[attr-defined]
        return Measurement(
            self.coordinates.points(native.xyz),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def _run_world_pose_servo(
        self,
        target: np.ndarray,
        goal: np.ndarray,
        *,
        check_ended_first: bool = False,
        tcp_world_fn: Callable[[], np.ndarray] | None = None,
        site_target_fn: Callable[[np.ndarray, np.ndarray, Measurement], np.ndarray]
        | None = None,
    ) -> ToolResult:
        """Servo native end-effector toward world ``(target, goal)`` pose."""
        config = self._config
        errors: deque[tuple[float, float]] = deque(maxlen=config.stall_steps + 1)
        reason: str | None = None
        previous = self._measure_native()  # type: ignore[attr-defined]
        distance = 0.0
        angle = 0.0
        steps = 0
        for steps in itertools.count():
            current = self._measure_native()  # type: ignore[attr-defined]
            pose_target = (
                site_target_fn(target, goal, current)
                if site_target_fn is not None
                else target
            )
            action, raw_distance, angle = self._pose_action(current, pose_target, goal)  # type: ignore[attr-defined]
            distance = (
                float(np.linalg.norm(target - tcp_world_fn()))
                if tcp_world_fn is not None
                else raw_distance
            )
            errors.append((distance, angle))
            settled = (
                np.linalg.norm(current.xyz - previous.xyz) < config.settle_speed_m
                and Rotation.from_matrix(
                    current.rotation @ previous.rotation.T
                ).magnitude()
                < config.settle_speed_rad
            )
            previous = current
            within = (
                distance < config.position_tolerance_m
                and angle < config.rotation_tolerance_rad
            )
            stalled = _stalled(errors, config)
            if check_ended_first:
                if self.ended:  # type: ignore[attr-defined]
                    reason = self._ended_reason()  # type: ignore[attr-defined]
                elif within and (
                    settled or stalled or steps >= config.max_motion_steps
                ):
                    break
                elif steps >= config.max_motion_steps:
                    reason = "max_steps"
                elif stalled:
                    reason = "stalled"
            else:
                if within and (settled or stalled or steps >= config.max_motion_steps):
                    break
                if self.ended:  # type: ignore[attr-defined]
                    reason = self._ended_reason()  # type: ignore[attr-defined]
                elif steps >= config.max_motion_steps:
                    reason = "max_steps"
                elif stalled:
                    reason = "stalled"
            if reason is not None:
                break
            self._step(action)  # type: ignore[attr-defined]
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "position_error_m": round(distance, 4),
                "rotation_error_rad": round(angle, 3),
            }
        )

    def _run_move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Standard ``move_to`` for adapters where ``_measure_native().xyz`` is the TCP."""
        if self.ended:  # type: ignore[attr-defined]
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        start = self.measure()
        target = self.coordinates.world_position(
            start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        )
        goal = (
            self.coordinates.world_orientation(start.rotation)
            if orientation_rpy is None
            else self.coordinates.world_orientation(
                Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
        ) @ self.tool_rotation.T
        return self._run_world_pose_servo(target, goal)

    def _run_set_gripper(
        self,
        opening: float,
        *,
        apply_gripper: Callable[[np.ndarray, float, float, bool], None] | None = None,
        extra_result_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> ToolResult:
        """Continuous check-first gripper servo loop holding the current TCP pose."""
        if self.ended:  # type: ignore[attr-defined]
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        hold = self._measure_native()  # type: ignore[attr-defined]
        hold_xyz = hold.xyz.copy()
        previous = float(hold.opening)
        still = 0
        reason: str | None = None
        error = 0.0
        steps = 0
        for steps in itertools.count():
            current = self._measure_native()  # type: ignore[attr-defined]
            cur_open = float(current.opening)
            error = opening - cur_open
            if steps > 0:
                still = (
                    still + 1 if abs(cur_open - previous) < config.settle_opening else 0
                )
            previous = cur_open
            settled = still >= config.settle_steps
            within = abs(error) <= config.opening_tolerance
            if within and settled:
                break
            if self.ended:  # type: ignore[attr-defined]
                reason = self._ended_reason()  # type: ignore[attr-defined]
            elif steps >= config.max_gripper_steps:
                reason = "max_steps"
            elif settled and error < 0:
                reason = "blocked"
            if reason is not None:
                break
            action, _, _ = self._pose_action(current, hold_xyz, hold.rotation)  # type: ignore[attr-defined]
            if apply_gripper is not None:
                apply_gripper(action, opening, error, within)
            self._step(action)  # type: ignore[attr-defined]
        data: dict[str, Any] = {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "env_steps": steps,
            "opening_error": round(error, 3),
        }
        if extra_result_fn is not None:
            data.update(extra_result_fn())
        return ToolResult(data=data)
