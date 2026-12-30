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

"""Closed-loop servo re-exports, waypoint planning, and arrival checks for ``move_to``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from rpent.spatial.orientation import quat_angle_rad, to_wxyz
from rpent.spatial.transforms import validate_xyz
from rpent.tools import ToolResult
from rpent.tools.robot.motion import (
    ServoConvergence,
    ServoResult,
    positive_finite,
    servo_move_to,
)

__all__ = [
    "ServoConvergence",
    "ServoResult",
    "_resample_path",
    "planned_move_to",
    "positive_finite",
    "servo_move_to",
]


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
