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

"""Closed-loop servo, waypoint planning, and arrival checks for ``move_to``."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np

from rpent.spatial.orientation import (
    normalize_rotmat,
    quat_angle_rad,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    to_wxyz,
    wrap_angle_rad,
)
from rpent.spatial.transforms import validate_xyz
from rpent.tools import ToolResult


def positive_finite(value: float, name: str) -> float:
    """Validate that a numeric tolerance or threshold is finite and positive."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and greater than zero, got {value!r}")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero, got {value!r}")
    return number


def _resample_path(path: np.ndarray, substeps: int) -> np.ndarray:
    """Downsample a planned joint-space path ``[N, D]`` to at most ``substeps`` points."""
    waypoints = np.asarray(path, dtype=np.float64)
    if waypoints.ndim != 2 or len(waypoints) == 0:
        raise ValueError(
            f"planned path must have shape [N, D] with N >= 1, got {waypoints.shape}"
        )
    if substeps == 1:
        return waypoints[-1:]
    if substeps >= 2 and len(waypoints) > substeps:
        indices = np.linspace(0, len(waypoints) - 1, substeps).astype(int)
        return waypoints[indices]
    return waypoints


@dataclass(frozen=True, kw_only=True)
class ServoConvergence:
    """Optional settling and stall checks for closed-loop motion.

    After the initial observation, motion must stay below each enabled speed
    limit to count as settled. A stall requires both error reductions to be at
    or below their thresholds over the same window.

    Attributes:
        settle_pos_speed: Linear speed limit in metres per step.
        settle_rot_speed: Angular speed limit in radians per step.
        stall_steps: Window length in steps. None disables stall detection.
        stall_pos_progress: Position error reduction threshold in metres.
        stall_rot_progress: Angular error reduction threshold in radians.
    """

    settle_pos_speed: float | None = None
    settle_rot_speed: float | None = None
    stall_steps: int | None = None
    stall_pos_progress: float = 0.002
    stall_rot_progress: float = 0.01

    def __post_init__(self) -> None:
        if self.settle_pos_speed is not None:
            positive_finite(self.settle_pos_speed, "settle_pos_speed")
        if self.settle_rot_speed is not None:
            positive_finite(self.settle_rot_speed, "settle_rot_speed")
        if self.stall_steps is not None and (
            type(self.stall_steps) is not int or self.stall_steps < 1
        ):
            raise ValueError(
                f"stall_steps must be a positive integer, got {self.stall_steps!r}"
            )
        for name, value in (
            ("stall_pos_progress", self.stall_pos_progress),
            ("stall_rot_progress", self.stall_rot_progress),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be finite and non-negative, got {value!r}"
                )


@dataclass(frozen=True)
class ServoResult:
    """State measured at the last check, including the check after the final action.

    ``servo_move_to`` leaves ``stop_reason`` unset only when the target is reached.
    """

    status: Literal["reached", "not_reached", "episode_ended", "degenerate_orientation"]
    final_xyz: list[float]
    position_error_m: float
    steps_used: int
    yaw_error_rad: float | None
    rotation_error_rad: float | None = None
    final_quat_wxyz: list[float] | None = None
    stop_reason: (
        Literal["max_steps", "stalled", "episode_ended", "degenerate_orientation"]
        | None
    ) = None

    @property
    def reached(self) -> bool:
        """Whether all requested tolerances and settle checks passed."""
        return self.status == "reached"


@overload
def servo_move_to(
    xyz: Sequence[float] | np.ndarray,
    *,
    read_position: Callable[[], np.ndarray],
    step_towards: Callable[[np.ndarray, float | None], None],
    max_steps: int,
    pos_tol: float,
    is_done: Callable[[], bool] | None = ...,
    read_yaw_error: Callable[[], float | None] | None = ...,
    yaw_tol: float = ...,
    convergence: ServoConvergence = ...,
) -> ServoResult: ...


@overload
def servo_move_to(
    xyz: Sequence[float] | np.ndarray | None,
    *,
    read_pose: Callable[[], tuple[np.ndarray, np.ndarray]],
    step_towards: Callable[[np.ndarray, np.ndarray], None],
    rotation: np.ndarray | None = ...,
    max_steps: int,
    pos_tol: float,
    rot_tol: float = ...,
    is_done: Callable[[], bool] | None = ...,
    convergence: ServoConvergence = ...,
) -> ServoResult: ...


def servo_move_to(
    xyz: Sequence[float] | np.ndarray | None,
    *,
    step_towards: Callable[[np.ndarray, Any], None],
    max_steps: int,
    pos_tol: float,
    is_done: Callable[[], bool] | None = None,
    read_position: Callable[[], np.ndarray] | None = None,
    read_yaw_error: Callable[[], float | None] | None = None,
    yaw_tol: float = 0.02,
    read_pose: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
    rotation: np.ndarray | None = None,
    rot_tol: float = 0.02,
    convergence: ServoConvergence = ServoConvergence(),
) -> ServoResult:
    """Drive an end effector using one observation and at most one action per iteration.

    With read_position, step_towards receives a position error in metres and
    either a signed yaw error in radians or None. An undefined requested yaw
    ends the move. Position-only moves never read orientation.

    With read_pose, read (xyz, rotation matrix) together. Set one target to
    None to hold its initial value. step_towards receives the position error
    and the shortest rotation vector in radians, both in the target frame.
    The adapter clips the action and checks cancellation.

    Pass convergence to require settling or stop when progress stalls.
    Arrival takes priority if the episode ends on the same step.
    """
    if (read_position is None) == (read_pose is None):
        raise ValueError("Supply exactly one of read_position and read_pose")
    if read_pose is not None:
        if read_yaw_error is not None:
            raise ValueError("read_yaw_error requires read_position")
        if xyz is None and rotation is None:
            raise ValueError("Supply xyz, rotation, or both")
        angle_tol = positive_finite(rot_tol, "rot_tol")
    else:
        if xyz is None or rotation is not None:
            raise ValueError(
                "read_position requires xyz only, use read_pose for rotation"
            )
        if read_yaw_error is None and convergence.settle_rot_speed is not None:
            raise ValueError("settle_rot_speed requires read_pose or read_yaw_error")
        angle_tol = positive_finite(yaw_tol, "yaw_tol")

    if type(max_steps) is not int or max_steps < 0:
        raise ValueError(f"max_steps must be a non-negative integer, got {max_steps!r}")
    pos_tol = positive_finite(pos_tol, "pos_tol")

    goal_xyz = None if xyz is None else validate_xyz(xyz).copy()
    goal_rot = None if rotation is None else normalize_rotmat(rotation)

    history = deque(maxlen=convergence.stall_steps) if convergence.stall_steps else None
    previous_xyz = previous_rot = current_rot = None
    previous_yaw = yaw_error = None
    correction: np.ndarray | float | None
    stop_reason = None
    steps_used = 0

    while True:
        angular_step = 0.0
        if read_pose is not None:
            raw_xyz, raw_rot = read_pose()
            position = validate_xyz(raw_xyz)
            current_rot = normalize_rotmat(raw_rot)
            if goal_rot is None:
                goal_rot = current_rot
            correction = rotmat_to_rotvec(goal_rot @ current_rot.T)
            angle = float(np.linalg.norm(correction))
            if previous_rot is not None:
                angular_step = float(
                    np.linalg.norm(rotmat_to_rotvec(current_rot @ previous_rot.T))
                )
        else:
            position = np.asarray(read_position(), dtype=np.float64)
            yaw_error = read_yaw_error() if read_yaw_error is not None else None
            correction = yaw_error
            angle = 0.0 if yaw_error is None else abs(yaw_error)
            if previous_yaw is not None and yaw_error is not None:
                angular_step = abs(wrap_angle_rad(yaw_error - previous_yaw))

        if goal_xyz is None:
            goal_xyz = position.copy()
        error = goal_xyz - position
        distance = float(np.linalg.norm(error))
        if read_yaw_error is not None and yaw_error is None:
            status = stop_reason = "degenerate_orientation"
            break

        position_settled = (
            convergence.settle_pos_speed is None
            or previous_xyz is None
            or np.linalg.norm(position - previous_xyz) < convergence.settle_pos_speed
        )
        rotation_settled = (
            convergence.settle_rot_speed is None
            or angular_step < convergence.settle_rot_speed
        )
        reached = (
            distance < pos_tol
            and angle < angle_tol
            and position_settled
            and rotation_settled
        )

        if reached:
            status = "reached"
            break
        if is_done is not None and is_done():
            status = stop_reason = "episode_ended"
            break
        if steps_used >= max_steps:
            status, stop_reason = "not_reached", "max_steps"
            break

        if history is not None:
            if len(history) == history.maxlen:
                old_distance, old_angle = history[0]
                if (
                    old_distance - distance <= convergence.stall_pos_progress
                    and old_angle - angle <= convergence.stall_rot_progress
                ):
                    status, stop_reason = "not_reached", "stalled"
                    break
            history.append((distance, angle))

        # Some simulators mutate the observation buffer in place during a step.
        if convergence.settle_pos_speed is not None:
            previous_xyz = position.copy()
        if convergence.settle_rot_speed is not None:
            previous_rot, previous_yaw = current_rot, yaw_error
        step_towards(error, correction)
        steps_used += 1

    return ServoResult(
        status=status,
        final_xyz=position.tolist(),
        position_error_m=distance,
        steps_used=steps_used,
        yaw_error_rad=yaw_error,
        rotation_error_rad=angle if current_rot is not None else None,
        final_quat_wxyz=rotmat_to_wxyz(current_rot).tolist()
        if current_rot is not None
        else None,
        stop_reason=stop_reason,
    )


def planned_move_to(
    xyz: Sequence[float],
    quat: Sequence[float] | None,
    *,
    substeps: int,
    read_pose: Callable[[], np.ndarray],
    plan_path: Callable[[np.ndarray], dict[str, Any]],
    execute_path: Callable[[np.ndarray], tuple[ToolResult, bool]],
    check_cancelled: Callable[[], None],
    pos_tol: float = 0.02,
    rot_tol: float = 0.1,
) -> ToolResult:
    """Plan, execute and measure a world-frame move.

    execute_path returns the native receipt and episode-ended flag. Its data
    must include completed. Once returned, the receipt survives cancellation
    and reports invalid or unavailable final pose feedback in feedback_error.

    A completed move counts as reached if the final position error is at most
    pos_tol (default 0.02 m) and the orientation error is at most rot_tol
    (default 0.1 rad). Both tolerances must be finite and positive.
    """
    position = validate_xyz(xyz)
    pos_tol = positive_finite(pos_tol, "pos_tol")
    rot_tol = positive_finite(rot_tol, "rot_tol")
    if isinstance(substeps, bool) or int(substeps) != substeps or substeps < 0:
        raise ValueError("substeps must be non-negative")
    check_cancelled()
    orientation = to_wxyz(read_pose()[3:] if quat is None else quat)
    plan = plan_path(np.concatenate([position, orientation]))
    check_cancelled()
    status = str(plan["status"])
    if status != "Success" or plan.get("position") is None:
        return ToolResult(
            data={
                "plan_status": status,
                "stop_reason": "plan_failed",
                "success": False,
                "move_status": "plan_failed",
                "completed": False,
                "reached": False,
                "requested_steps": 0,
                "executed_steps": 0,
            }
        )

    path = _resample_path(plan["position"], int(substeps))
    receipt, episode_ended = execute_path(path)
    data = receipt.data
    data.update(plan_status=status, waypoints=len(path))
    reached = False
    try:
        final = read_pose()
        final_xyz = validate_xyz(final[:3])
        distance = float(np.linalg.norm(final_xyz - position))
        angle = quat_angle_rad(final[3:], orientation)
    except Exception as exc:
        data["feedback_error"] = str(exc)
    else:
        data.update(
            final_eef_xyz=final_xyz.tolist(),
            final_dist_m=distance,
            orientation_error_rad=angle,
        )
        reached = data["completed"] and distance <= pos_tol and angle <= rot_tol
    data["reached"] = reached
    data["move_status"] = (
        "reached" if reached else "episode_ended" if episode_ended else "not_reached"
    )
    return receipt


@dataclass(frozen=True)
class GripperServoResult:
    """Measured gripper opening and stop state after ``servo_gripper`` completes."""

    status: Literal["reached", "partial"]
    opening: float
    opening_error: float
    steps_used: int
    stop_reason: Literal["episode_ended", "max_steps", "blocked"] | None = None

    @property
    def reached(self) -> bool:
        """Whether the gripper reached ``opening_tol`` and settled."""
        return self.status == "reached"


def servo_gripper(
    target_opening: float,
    *,
    read_opening: Callable[[], float],
    step_gripper: Callable[[float, bool], None],
    max_steps: int,
    opening_tol: float = 0.08,
    settle_steps: int = 3,
    settle_opening: float = 0.01,
    is_done: Callable[[], bool] | None = None,
) -> GripperServoResult:
    """Drive a continuous gripper check-first until settled, blocked, or capped.

    ``step_gripper`` receives ``(opening_error, within_tolerance)`` where
    ``opening_error = target_opening - current_opening``. When ``settle_steps > 0``
    and closing (``opening_error < 0``) stalls for ``settle_steps`` outside
    tolerance, stops with ``stop_reason="blocked"``. Arrival takes priority if
    the episode ends on the same step.
    """
    if isinstance(target_opening, (bool, np.bool_)):
        raise ValueError(f"target_opening must be finite, got {target_opening!r}")
    target = float(target_opening)
    if not np.isfinite(target):
        raise ValueError(f"target_opening must be finite, got {target_opening!r}")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError(f"max_steps must be a non-negative integer, got {max_steps!r}")
    opening_tol = positive_finite(opening_tol, "opening_tol")
    settle_opening = positive_finite(settle_opening, "settle_opening")
    if type(settle_steps) is not int or settle_steps < 0:
        raise ValueError(
            f"settle_steps must be a non-negative integer, got {settle_steps!r}"
        )

    previous = 0.0
    still = 0
    reason: Literal["episode_ended", "max_steps", "blocked"] | None = None
    for steps in itertools.count():
        current = float(read_opening())
        if not np.isfinite(current):
            raise ValueError(
                f"measured gripper opening must be finite, got {current!r}"
            )
        error = target - current
        if steps > 0:
            still = still + 1 if abs(current - previous) < settle_opening else 0
        previous = current
        settled = still >= settle_steps
        within = abs(error) <= opening_tol
        if within and settled:
            break
        if is_done is not None and is_done():
            reason = "episode_ended"
            break
        if steps >= max_steps:
            reason = "max_steps"
            break
        if settle_steps > 0 and settled and error < 0:
            reason = "blocked"
            break
        step_gripper(error, within)
    return GripperServoResult(
        status="reached" if reason is None else "partial",
        opening=current,
        opening_error=error,
        steps_used=steps,
        stop_reason=reason,
    )
