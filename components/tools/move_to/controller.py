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

"""Shared closed-loop servo and plan-and-execute ``move_to`` controllers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from components.tools.move_to.orientation import (
    quat_angle_rad,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from components.tools.move_to.spec import (
    MoveOutcome,
    MoveRequest,
    MoveToSpec,
    PlannedMotionAdapter,
    ServoMotionAdapter,
)

DEGENERATE_YAW_ERROR = (
    "Cannot control yaw: EEF local X axis is nearly vertical "
    "(horizontal projection < 1e-6). Reorient the EEF before retrying."
)


def _normalize_xyz(xyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate and return a 3D target vector as float64."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"xyz must contain 3 finite numbers, got {arr.tolist()!r}")
    return arr


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate that a numeric tolerance or threshold is finite and positive."""
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return number


def resample_path(path: np.ndarray, substeps: int) -> np.ndarray:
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


def _run_servo(
    spec: MoveToSpec,
    adapter: ServoMotionAdapter,
    request: MoveRequest,
) -> MoveOutcome:
    """Run closed-loop incremental servoing until arrival, budget, or termination."""
    pos_tol = _validate_positive_finite(
        spec.pos_tol_m if request.pos_tol_m is None else request.pos_tol_m,
        "pos_tol_m",
    )
    yaw_tol = _validate_positive_finite(
        spec.rot_tol_rad if request.rot_tol_rad is None else request.rot_tol_rad,
        "yaw_tol",
    )
    target = _normalize_xyz(request.xyz)
    raw_max_steps = spec.max_steps if request.max_steps is None else request.max_steps
    if (
        isinstance(raw_max_steps, bool)
        or int(raw_max_steps) != raw_max_steps
        or raw_max_steps < 0
    ):
        raise ValueError(f"max_steps must be non-negative, got {raw_max_steps!r}")
    max_steps = int(raw_max_steps)
    step_clip = _validate_positive_finite(
        spec.step_clip_m if request.step_clip_m is None else request.step_clip_m,
        "step_clip_m",
    )
    yaw_step_clip = _validate_positive_finite(
        spec.yaw_step_clip_rad
        if request.yaw_step_clip_rad is None
        else request.yaw_step_clip_rad,
        "yaw_step_clip_rad",
    )
    action_scale = _validate_positive_finite(
        spec.action_scale if request.action_scale is None else request.action_scale,
        "action_scale",
    )
    control_yaw = request.target_yaw is not None
    if control_yaw and not np.isfinite(float(request.target_yaw)):
        raise ValueError(f"target_yaw must be finite, got {request.target_yaw!r}")

    def read_yaw_error() -> float | None:
        """Read the wrapped world-yaw error, or ``None`` near vertical singularity."""
        quat_wxyz = to_wxyz(adapter.get_orientation(), spec.quat_order)
        yaw = yaw_from_quat_wxyz(quat_wxyz)
        if yaw is None:
            return None
        return wrap_angle_rad(float(request.target_yaw) - yaw)

    def degenerate_outcome(steps_used: int) -> MoveOutcome:
        """Build a failure outcome when end-effector yaw becomes singular."""
        final_pos = np.asarray(adapter.get_position(), dtype=np.float64)
        return MoveOutcome(
            reached=False,
            status="degenerate_orientation",
            target_xyz=target.tolist(),
            final_xyz=final_pos.tolist(),
            position_error_m=float(np.linalg.norm(target - final_pos)),
            steps_used=steps_used,
            max_steps=max_steps,
            frame_id=spec.frame_id,
            error=DEGENERATE_YAW_ERROR,
            diagnostics=adapter.diagnostics(),
        )

    steps_used = 0
    if max_steps > 0 and not adapter.is_done():
        adapter.prepare(gripper=request.gripper)
    for _ in range(max_steps):
        cur = np.asarray(adapter.get_position(), dtype=np.float64)
        diff = target - cur
        dist = float(np.linalg.norm(diff))
        if control_yaw:
            yaw_err = read_yaw_error()
            if yaw_err is None:
                return degenerate_outcome(steps_used)
        else:
            yaw_err = 0.0
        if dist < pos_tol and abs(yaw_err) < yaw_tol:
            break
        if adapter.is_done():
            break
        if spec.step_norm == "l2":
            step_dxyz = diff if dist <= step_clip else (diff / dist) * step_clip
        else:
            step_dxyz = np.clip(diff, -step_clip, step_clip)
        step_dyaw = (
            float(np.clip(yaw_err, -yaw_step_clip, yaw_step_clip))
            if control_yaw
            else None
        )
        adapter.check_cancelled()
        adapter.step_towards(
            step_dxyz,
            step_dyaw=step_dyaw,
            action_scale=action_scale,
            yaw_action_scale=spec.yaw_action_scale,
            gripper=request.gripper,
        )
        steps_used += 1
        if adapter.is_done():
            break

    final_pos = np.asarray(adapter.get_position(), dtype=np.float64)
    final_dist = float(np.linalg.norm(target - final_pos))
    final_yaw_err: float | None = None
    if control_yaw:
        final_yaw_err = read_yaw_error()
        if final_yaw_err is None:
            return degenerate_outcome(steps_used)

    reached = final_dist < pos_tol and (
        final_yaw_err is None or abs(final_yaw_err) < yaw_tol
    )
    status = (
        "reached"
        if reached
        else ("episode_ended" if adapter.is_done() else "not_reached")
    )
    return MoveOutcome(
        reached=reached,
        status=status,
        target_xyz=target.tolist(),
        final_xyz=final_pos.tolist(),
        position_error_m=final_dist,
        steps_used=steps_used,
        max_steps=max_steps,
        yaw_error_rad=final_yaw_err,
        frame_id=spec.frame_id,
        diagnostics=adapter.diagnostics(),
    )


def _run_planned(
    spec: MoveToSpec,
    adapter: PlannedMotionAdapter,
    request: MoveRequest,
) -> MoveOutcome:
    """Plan a joint-space path, execute resampled waypoints, and grade arrival."""
    target_xyz = _normalize_xyz(request.xyz)
    substeps = spec.substeps if request.substeps is None else request.substeps
    if isinstance(substeps, bool) or int(substeps) != substeps or substeps < 0:
        raise ValueError("substeps must be non-negative")
    arm = request.arm
    if spec.arms:
        if arm not in spec.arms:
            raise ValueError(f"arm must be one of {spec.arms}, got {arm!r}")
    else:
        arm = arm or ""
    pos_tol = _validate_positive_finite(
        spec.pos_tol_m if request.pos_tol_m is None else request.pos_tol_m,
        "pos_tol_m",
    )
    rot_tol = _validate_positive_finite(
        spec.rot_tol_rad if request.rot_tol_rad is None else request.rot_tol_rad,
        "rot_tol_rad",
    )

    adapter.check_cancelled()
    if request.quat_wxyz is None:
        current_pose = adapter.get_pose(arm)
        if current_pose.quat_wxyz is None:
            raise ValueError(
                f"adapter did not provide current orientation for arm {arm!r}"
            )
        target_quat = to_wxyz(current_pose.quat_wxyz, "wxyz")
    else:
        target_quat = to_wxyz(request.quat_wxyz, "wxyz")

    target_pose = np.concatenate([target_xyz, target_quat])
    planned = adapter.plan_path(arm, target_pose)
    adapter.check_cancelled()
    if planned.status != "Success" or planned.path is None:
        return MoveOutcome(
            reached=False,
            status="plan_failed",
            target_xyz=target_xyz.tolist(),
            final_xyz=None,
            position_error_m=None,
            steps_used=0,
            target_quat_wxyz=target_quat.tolist(),
            arm=arm or None,
            frame_id=spec.frame_id,
            error=planned.reason,
            diagnostics={"plan_status": planned.status, "reason": planned.reason},
        )

    waypoints = resample_path(planned.path, int(substeps))
    feedback = adapter.execute_path(arm, waypoints, gripper=request.gripper)
    if not feedback.cancelled:
        adapter.check_cancelled()

    try:
        final_pose = adapter.get_pose(arm)
    except Exception as exc:
        return MoveOutcome(
            reached=False,
            status="episode_ended" if feedback.episode_ended else "not_reached",
            target_xyz=target_xyz.tolist(),
            final_xyz=None,
            position_error_m=None,
            steps_used=feedback.executed_steps,
            target_quat_wxyz=target_quat.tolist(),
            waypoints=len(waypoints),
            arm=arm or None,
            frame_id=spec.frame_id,
            error=str(exc),
            diagnostics={
                "plan_status": planned.status,
                "execution": feedback.details,
                "feedback_error": str(exc),
            },
        )
    final_xyz = np.asarray(final_pose.xyz, dtype=np.float64)
    pos_err = float(np.linalg.norm(final_xyz - target_xyz))
    final_quat: list[float] | None = None
    ori_err: float | None = None
    if final_pose.quat_wxyz is not None:
        unit_final_quat = to_wxyz(final_pose.quat_wxyz, "wxyz")
        final_quat = unit_final_quat.tolist()
        ori_err = quat_angle_rad(unit_final_quat, target_quat)

    reached = (
        not feedback.failed
        and not feedback.cancelled
        and feedback.executed_steps == feedback.requested_steps
        and pos_err <= pos_tol
        and (ori_err is None or ori_err <= rot_tol)
    )
    status = (
        "reached"
        if reached
        else ("episode_ended" if feedback.episode_ended else "not_reached")
    )
    return MoveOutcome(
        reached=reached,
        status=status,
        target_xyz=target_xyz.tolist(),
        final_xyz=final_xyz.tolist(),
        position_error_m=pos_err,
        steps_used=feedback.executed_steps,
        target_quat_wxyz=target_quat.tolist(),
        final_quat_wxyz=final_quat,
        orientation_error_rad=ori_err,
        waypoints=len(waypoints),
        arm=arm or None,
        frame_id=spec.frame_id,
        error=(
            str(feedback.details["error"])
            if feedback.failed and feedback.details.get("error") is not None
            else None
        ),
        diagnostics={
            "plan_status": planned.status,
            "execution": feedback.details,
        },
    )


def run_move_to(
    spec: MoveToSpec,
    adapter: ServoMotionAdapter | PlannedMotionAdapter,
    request: MoveRequest,
) -> MoveOutcome:
    """Execute a ``move_to`` request using the controller selected by ``spec.mode``."""
    if spec.mode not in ("servo", "planned"):
        raise ValueError(f"unsupported move_to mode: {spec.mode!r}")
    if request.target_yaw is not None and spec.orientation_mode != "yaw":
        raise ValueError(
            f"target_yaw is not supported when orientation_mode={spec.orientation_mode!r}"
        )
    if request.quat_wxyz is not None and spec.orientation_mode != "quat":
        raise ValueError(
            f"quat_wxyz is not supported when orientation_mode={spec.orientation_mode!r}"
        )
    disallowed = (
        (
            ("arm", request.arm),
            ("quat_wxyz", request.quat_wxyz),
            ("substeps", request.substeps),
        )
        if spec.mode == "servo"
        else (
            ("target_yaw", request.target_yaw),
            ("step_clip_m", request.step_clip_m),
            ("yaw_step_clip_rad", request.yaw_step_clip_rad),
            ("action_scale", request.action_scale),
            ("max_steps", request.max_steps),
        )
    )
    for field_name, value in disallowed:
        if value is not None:
            raise ValueError(f"{field_name} is not supported when mode={spec.mode!r}")
    if spec.mode == "servo":
        return _run_servo(spec, cast(ServoMotionAdapter, adapter), request)
    return _run_planned(spec, cast(PlannedMotionAdapter, adapter), request)
