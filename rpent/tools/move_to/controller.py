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

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import numpy as np

from rpent.tools import ToolResult
from rpent.tools.move_to.orientation import (
    _normalize_rotmat,
    quat_angle_rad,
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    to_wxyz,
)

_TargetT = TypeVar("_TargetT", bound="MoveTarget")


def _normalize_xyz(xyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate and return a 3D position as float64."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"xyz must contain 3 finite numbers, got {arr.tolist()!r}")
    return arr


def positive_finite(value: float, name: str) -> float:
    """Validate that a numeric tolerance or threshold is finite and positive."""
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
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


@dataclass(frozen=True)
class MoveTarget:
    """Extensible target point for ``move_to`` controllers.

    ``xyz`` is a 3D target position in metres, and ``quat_wxyz`` is an optional
    unit target orientation in ``[qw, qx, qy, qz]`` order. Omit either field to
    hold the current position or orientation where supported by the controller.
    Robot adapters subclass ``MoveTarget`` to carry environment- or policy-specific
    parameters (such as ``target_yaw``, ``orientation_rpy``, ``arm``, or ``gripper``).
    """

    xyz: tuple[float, float, float] | None = None
    quat_wxyz: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.xyz is not None:
            arr = _normalize_xyz(self.xyz)
            object.__setattr__(
                self, "xyz", (float(arr[0]), float(arr[1]), float(arr[2]))
            )
        if self.quat_wxyz is not None:
            q = to_wxyz(self.quat_wxyz, "wxyz")
            object.__setattr__(
                self, "quat_wxyz", (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            )

    @classmethod
    def from_rotmat(
        cls: type[_TargetT],
        xyz: Sequence[float] | np.ndarray | None = None,
        rotation: Sequence[Sequence[float]] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> _TargetT:
        """Construct a ``MoveTarget`` from an optional position and 3x3 rotation matrix."""
        quat = None if rotation is None else tuple(rotmat_to_wxyz(rotation).tolist())
        return cls(
            xyz=None if xyz is None else tuple(float(v) for v in _normalize_xyz(xyz)),
            quat_wxyz=quat,
            **kwargs,
        )

    def xyz_array(self) -> np.ndarray | None:
        """Return ``xyz`` as a ``float64`` NumPy array, or ``None`` if omitted."""
        return None if self.xyz is None else np.asarray(self.xyz, dtype=np.float64)

    def rotation_matrix(self) -> np.ndarray | None:
        """Return the target 3x3 rotation matrix, or ``None`` when orientation is omitted."""
        return None if self.quat_wxyz is None else quat_to_rotmat(self.quat_wxyz)


def _extract_target_xyz(
    xyz: MoveTarget | Sequence[float] | np.ndarray, caller: str
) -> np.ndarray:
    if isinstance(xyz, MoveTarget):
        target_arr = xyz.xyz_array()
        if target_arr is None:
            raise ValueError(f"MoveTarget.xyz is required for {caller}")
        return target_arr
    return _normalize_xyz(xyz)


@dataclass(frozen=True)
class PoseServoConfig:
    """Convergence, settle, and stall settings for ``pose_servo_move_to``.

    Attributes:
        max_steps: Maximum ``step_towards`` invocations before stopping with
            ``stop_reason="max_steps"`` (non-negative integer).
        pos_tol: Position convergence tolerance in metres (``distance < pos_tol``).
        rot_tol: Orientation convergence tolerance in radians (``angle < rot_tol``).
        settle_pos_speed: Optional maximum per-step linear displacement in
            ``m/step`` required to count as settled once within tolerance.
        settle_rot_speed: Optional maximum per-step angular displacement in
            ``rad/step`` required to count as settled once within tolerance.
        stall_steps: Optional lookback window in steps for stall detection;
            ``None`` disables stall stopping.
        stall_pos_progress: Minimum position error reduction in metres over
            ``stall_steps`` (stalled when reduction ``<= stall_pos_progress``
            and rotational reduction ``<= stall_rot_progress``).
        stall_rot_progress: Minimum orientation error reduction in radians over
            ``stall_steps``.
        check_ended_first: When ``True``, check ``is_done()`` before reporting
            ``status="reached"`` on the same step.
    """

    max_steps: int = 300
    pos_tol: float = 0.004
    rot_tol: float = 0.02
    settle_pos_speed: float | None = None
    settle_rot_speed: float | None = None
    stall_steps: int | None = None
    stall_pos_progress: float = 0.002
    stall_rot_progress: float = 0.01
    check_ended_first: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 0
        ):
            raise ValueError(
                f"max_steps must be a non-negative integer, got {self.max_steps!r}"
            )
        positive_finite(self.pos_tol, "pos_tol")
        positive_finite(self.rot_tol, "rot_tol")
        if self.settle_pos_speed is not None:
            positive_finite(self.settle_pos_speed, "settle_pos_speed")
        if self.settle_rot_speed is not None:
            positive_finite(self.settle_rot_speed, "settle_rot_speed")
        if self.stall_steps is not None and (
            isinstance(self.stall_steps, bool)
            or not isinstance(self.stall_steps, int)
            or self.stall_steps < 1
        ):
            raise ValueError(
                f"stall_steps must be a positive integer, got {self.stall_steps!r}"
            )
        for name, value in (
            ("stall_pos_progress", self.stall_pos_progress),
            ("stall_rot_progress", self.stall_rot_progress),
        ):
            num = float(value)
            if not np.isfinite(num) or num < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class PoseServoResult:
    """Measured 6-DoF end-effector state after ``pose_servo_move_to`` finishes."""

    status: Literal["reached", "not_reached", "episode_ended"]
    final_xyz: list[float]
    final_quat_wxyz: list[float]
    position_error_m: float
    rotation_error_rad: float
    steps_used: int
    stop_reason: Literal["max_steps", "stalled", "episode_ended"] | None = None

    @property
    def reached(self) -> bool:
        """Whether the measured pose converged within position and rotation tolerances."""
        return self.status == "reached"


@dataclass(frozen=True)
class ServoResult:
    """Measured end-effector state after the last servo action."""

    status: Literal["reached", "not_reached", "episode_ended", "degenerate_orientation"]
    final_xyz: list[float]
    position_error_m: float
    steps_used: int
    yaw_error_rad: float | None

    @property
    def reached(self) -> bool:
        """Whether the measured position and requested yaw are within tolerance."""
        return self.status == "reached"


def servo_move_to(
    xyz: MoveTarget | Sequence[float] | np.ndarray,
    *,
    read_position: Callable[[], np.ndarray],
    step_towards: Callable[[np.ndarray, float | None], None],
    max_steps: int,
    pos_tol: float,
    is_done: Callable[[], bool] | None = None,
    read_yaw_error: Callable[[], float | None] | None = None,
    yaw_tol: float = 0.02,
) -> ServoResult:
    """Drive the end effector toward a world-frame target in metres.

    Accepts either a ``MoveTarget`` (or subclass) with a non-``None`` ``xyz`` or a
    3-element sequence. ``MoveTarget.quat_wxyz`` is ignored because ``servo_move_to``
    controls position and optional yaw via ``read_yaw_error`` (use
    ``pose_servo_move_to`` for 6-DoF quaternion orientation). Each step receives the
    unclipped position error and optional signed yaw error in radians. The caller
    maps these to one native action and checks cancellation. A yaw reader returns
    None when yaw is undefined.
    """
    target = _extract_target_xyz(xyz, "servo_move_to")
    pos_tol = positive_finite(pos_tol, "pos_tol")
    yaw_tol = positive_finite(yaw_tol, "yaw_tol")
    if isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps!r}")

    steps_used = 0
    while True:
        position = np.asarray(read_position(), dtype=np.float64)
        error = target - position
        distance = float(np.linalg.norm(error))
        yaw_error = read_yaw_error() if read_yaw_error is not None else None
        if read_yaw_error is not None and yaw_error is None:
            status = "degenerate_orientation"
            break
        if distance < pos_tol and (yaw_error is None or abs(yaw_error) < yaw_tol):
            status = "reached"
            break
        if is_done is not None and is_done():
            status = "episode_ended"
            break
        if steps_used == max_steps:
            status = "not_reached"
            break
        step_towards(error, yaw_error)
        steps_used += 1

    return ServoResult(status, position.tolist(), distance, steps_used, yaw_error)


def _is_stalled(
    errors: deque[tuple[float, float]],
    config: PoseServoConfig,
) -> bool:
    if config.stall_steps is None or len(errors) <= config.stall_steps:
        return False
    old_d, old_a = errors[-1 - config.stall_steps]
    cur_d, cur_a = errors[-1]
    return (
        old_d - cur_d <= config.stall_pos_progress
        and old_a - cur_a <= config.stall_rot_progress
    )


def pose_servo_move_to(
    target: MoveTarget,
    *,
    read_pose: Callable[[], tuple[np.ndarray, np.ndarray]],
    step_towards: Callable[[np.ndarray, np.ndarray], None],
    config: PoseServoConfig = PoseServoConfig(),
    is_done: Callable[[], bool] | None = None,
) -> PoseServoResult:
    """Drive a 6-DoF end effector toward ``target`` with optional settle and stall checks.

    ``read_pose()`` returns ``(xyz, rotation_matrix)`` in the controller's frame
    (metres and 3x3 proper rotation matrix). ``step_towards(pos_error, rot_error)``
    receives the unclipped position error (metres) and shortest-arc rotation vector
    error (radians); the caller clips step sizes, applies frame transforms, checks
    cancellation, and steps the environment.
    """
    if not isinstance(target, MoveTarget):
        raise TypeError(f"target must be a MoveTarget, got {type(target).__name__}")
    if target.xyz is None and target.quat_wxyz is None:
        raise ValueError(
            "MoveTarget requires xyz, quat_wxyz, or both for pose_servo_move_to"
        )

    init_xyz_raw, init_rot_raw = read_pose()
    prev_xyz = _normalize_xyz(init_xyz_raw).copy()
    prev_rot = _normalize_rotmat(init_rot_raw).copy()
    target_xyz = target.xyz_array()
    target_rot = target.rotation_matrix()
    goal_xyz = prev_xyz.copy() if target_xyz is None else target_xyz
    goal_rot = prev_rot.copy() if target_rot is None else target_rot

    errors: deque[tuple[float, float]] = deque(
        maxlen=(config.stall_steps + 1) if config.stall_steps is not None else 1
    )
    status: Literal["reached", "not_reached", "episode_ended"] = "not_reached"
    stop_reason: Literal["max_steps", "stalled", "episode_ended"] | None = "max_steps"
    steps_used = 0

    while True:
        if steps_used == 0:
            cur_xyz, cur_rot = prev_xyz, prev_rot
        else:
            cur_xyz_raw, cur_rot_raw = read_pose()
            cur_xyz = _normalize_xyz(cur_xyz_raw).copy()
            cur_rot = _normalize_rotmat(cur_rot_raw).copy()

        pos_error = goal_xyz - cur_xyz
        rot_error = rotmat_to_rotvec(goal_rot @ cur_rot.T)
        distance = float(np.linalg.norm(pos_error))
        angle = float(np.linalg.norm(rot_error))
        errors.append((distance, angle))

        pos_settled = (
            config.settle_pos_speed is None
            or float(np.linalg.norm(cur_xyz - prev_xyz)) < config.settle_pos_speed
        )
        rot_settled = (
            config.settle_rot_speed is None
            or float(np.linalg.norm(rotmat_to_rotvec(cur_rot @ prev_rot.T)))
            < config.settle_rot_speed
        )
        settled = pos_settled and rot_settled
        prev_xyz, prev_rot = cur_xyz, cur_rot

        within = distance < config.pos_tol and angle < config.rot_tol
        stalled = _is_stalled(errors, config)
        reached = within and settled

        if reached and not config.check_ended_first:
            status, stop_reason = "reached", None
            break
        if is_done is not None and is_done():
            status, stop_reason = "episode_ended", "episode_ended"
            break
        if reached:
            status, stop_reason = "reached", None
            break
        if steps_used >= config.max_steps:
            status, stop_reason = "not_reached", "max_steps"
            break
        if stalled:
            status, stop_reason = "not_reached", "stalled"
            break

        step_towards(pos_error, rot_error)
        steps_used += 1

    return PoseServoResult(
        status=status,
        final_xyz=cur_xyz.tolist(),
        final_quat_wxyz=rotmat_to_wxyz(cur_rot).tolist(),
        position_error_m=distance,
        rotation_error_rad=angle,
        steps_used=steps_used,
        stop_reason=stop_reason,
    )


def planned_move_to(
    xyz: MoveTarget | Sequence[float] | np.ndarray,
    quat: Sequence[float] | np.ndarray | None = None,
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

    Accepts either a ``MoveTarget`` (or subclass) with a non-``None`` ``xyz`` or
    a 3-element position with optional ``quat`` in ``[qw, qx, qy, qz]`` order.
    execute_path returns the native receipt and episode-ended flag. Its data
    must include completed. Once returned, the receipt survives cancellation
    and reports invalid or unavailable final pose feedback in feedback_error.

    A completed move counts as reached if the final position error is at most
    pos_tol (default 0.02 m) and the orientation error is at most rot_tol
    (default 0.1 rad). Both tolerances must be finite and positive.
    """
    position = _extract_target_xyz(xyz, "planned_move_to")
    if isinstance(xyz, MoveTarget) and xyz.quat_wxyz is not None:
        if quat is not None:
            raise ValueError(
                "pass orientation via MoveTarget.quat_wxyz or quat, not both"
            )
        target_quat: Sequence[float] | np.ndarray | None = xyz.quat_wxyz
    else:
        target_quat = quat
    pos_tol = positive_finite(pos_tol, "pos_tol")
    rot_tol = positive_finite(rot_tol, "rot_tol")
    if isinstance(substeps, bool) or int(substeps) != substeps or substeps < 0:
        raise ValueError("substeps must be non-negative")
    check_cancelled()
    orientation = to_wxyz(read_pose()[3:] if target_quat is None else target_quat)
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
        final_xyz = _normalize_xyz(final[:3])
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
