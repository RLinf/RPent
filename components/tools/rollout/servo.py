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

"""Cartesian motion and gripper control mixin for rollout robot adapters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.spatial.calibration import Coordinates
from rpent.spatial.orientation import rotmat_to_rotvec, rotmat_to_rpy, rpy_to_rotmat
from rpent.tools import ToolResult
from rpent.tools.motion import ServoConvergence, servo_gripper, servo_move_to

__all__ = [
    "CartesianServoMixin",
    "ControlConfig",
    "Measurement",
    "rpy_of",
]


def rpy_of(rotation: Sequence[Sequence[float]] | np.ndarray) -> list[float]:
    """Return canonical fixed-axis XYZ RPY angles in radians, rounded to 3 decimals."""
    return [round(float(value), 3) for value in rotmat_to_rpy(rotation)]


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
                "orientation_rpy": rpy_of(self.rotation),
            }
        }
        if self.opening is not None:
            out["opening"] = round(self.opening, 3)
        return out


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)


class CartesianServoMixin:
    """Close the servo loop using the arm's native measurements and controls."""

    _config: ControlConfig
    coordinates: Coordinates
    tool_rotation: np.ndarray

    if TYPE_CHECKING:

        @property
        def ended(self) -> bool: ...
        def ended_reason(self) -> str: ...
        def _measure_native(self) -> Measurement: ...
        def _pose_action(
            self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
        ) -> np.ndarray: ...
        def _step(self, action: np.ndarray) -> None: ...

    _check_ended_first: bool = False

    def _check_cancelled(self) -> None:
        """Default no-op overridden by ``BaseRobotAdapter.__init__``."""

    def _servo_xyz(self, measured: Measurement) -> np.ndarray:
        """Return the world-frame TCP position tracked by ``_run_world_pose_servo``."""
        return measured.xyz

    def measure(self) -> Measurement:
        native = self._measure_native()
        return Measurement(
            self.coordinates.points(self._servo_xyz(native)),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def _bounded_pose_step(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Clip world-frame translation and rotation increments to one step."""
        position = xyz - self._servo_xyz(current)
        angle = rotmat_to_rotvec(rotation @ current.rotation.T)
        return (
            _clip_norm(position, self._config.position_step_m),
            _clip_norm(angle, self._config.rotation_step_rad),
        )

    def _run_world_pose_servo(
        self,
        target: np.ndarray,
        goal: np.ndarray,
        *,
        check_ended_first: bool | None = None,
    ) -> ToolResult:
        """Closed-loop 6-DoF servo toward world ``(target, goal)`` via ``servo_move_to``."""
        config = self._config
        ended_first = (
            self._check_ended_first if check_ended_first is None else check_ended_first
        )
        convergence = ServoConvergence(
            settle_pos_speed=config.settle_speed_m,
            settle_rot_speed=config.settle_speed_rad,
            stall_steps=config.stall_steps,
            stall_pos_progress=config.stall_progress_m,
            stall_rot_progress=config.stall_progress_rad,
        )
        measured: Measurement | None = None

        def read_pose() -> tuple[np.ndarray, np.ndarray]:
            nonlocal measured
            measured = self._measure_native()
            return self._servo_xyz(measured), measured.rotation

        def step_towards(_pos_error: np.ndarray, _rot_error: np.ndarray) -> None:
            assert measured is not None
            self._check_cancelled()
            self._step(self._pose_action(measured, target, goal))

        outcome = servo_move_to(
            target,
            read_pose=read_pose,
            rotation=goal,
            step_towards=step_towards,
            max_steps=config.max_motion_steps,
            pos_tol=config.position_tolerance_m,
            rot_tol=config.rotation_tolerance_rad,
            is_done=lambda: self.ended,
            convergence=convergence,
        )
        assert outcome.rotation_error_rad is not None
        within = (
            outcome.position_error_m < config.position_tolerance_m
            and outcome.rotation_error_rad < config.rotation_tolerance_rad
        )
        if outcome.reached or (
            within and outcome.stop_reason in ("stalled", "max_steps")
        ):
            reason = self.ended_reason() if ended_first and self.ended else None
        elif outcome.stop_reason == "episode_ended":
            reason = self.ended_reason()
        else:
            reason = outcome.stop_reason

        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": outcome.steps_used,
                "position_error_m": round(outcome.position_error_m, 4),
                "rotation_error_rad": round(outcome.rotation_error_rad, 3),
            }
        )

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move the tracked TCP to absolute ``xyz`` and/or ``orientation_rpy``."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        start = self.measure()
        target = self.coordinates.world_position(
            start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        )
        rotation = (
            start.rotation
            if orientation_rpy is None
            else rpy_to_rotmat(orientation_rpy)
        )
        goal = self.coordinates.world_orientation(rotation) @ self.tool_rotation.T
        return self._run_world_pose_servo(target, goal)

    def _run_set_gripper(
        self,
        opening: float,
        *,
        apply_gripper: Callable[[np.ndarray, float, float, bool], None] | None = None,
    ) -> ToolResult:
        """Continuous check-first gripper servo loop holding the current TCP pose."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        hold_xyz: np.ndarray | None = None
        hold_rot: np.ndarray | None = None
        current: Measurement | None = None

        def read_opening() -> float:
            nonlocal current, hold_xyz, hold_rot
            current = self._measure_native()
            if hold_xyz is None:
                hold_xyz = self._servo_xyz(current).copy()
                hold_rot = current.rotation.copy()
            assert current.opening is not None
            return float(current.opening)

        def step_gripper(error: float, within: bool) -> None:
            assert current is not None and hold_xyz is not None and hold_rot is not None
            action = self._pose_action(current, hold_xyz, hold_rot)
            if apply_gripper is not None:
                apply_gripper(action, opening, error, within)
            self._check_cancelled()
            self._step(action)

        outcome = servo_gripper(
            opening,
            read_opening=read_opening,
            step_gripper=step_gripper,
            max_steps=config.max_gripper_steps,
            opening_tol=config.opening_tolerance,
            settle_steps=config.settle_steps,
            settle_opening=config.settle_opening,
            is_done=lambda: self.ended,
        )
        if outcome.reached:
            reason = (
                self.ended_reason() if self._check_ended_first and self.ended else None
            )
        elif outcome.stop_reason == "episode_ended":
            reason = self.ended_reason()
        else:
            reason = outcome.stop_reason
        data: dict[str, Any] = {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "env_steps": outcome.steps_used,
            "opening_error": round(outcome.opening_error, 3),
        }
        return ToolResult(data=data)
