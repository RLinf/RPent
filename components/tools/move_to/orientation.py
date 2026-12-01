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

"""Pure-NumPy quaternion and world-yaw utilities shared by ``move_to`` backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

MIN_YAW_HORIZONTAL_PROJECTION = 1e-6


def to_wxyz(
    quat: Sequence[float] | np.ndarray,
    order: Literal["wxyz", "xyzw"] = "wxyz",
) -> np.ndarray:
    """Validate and normalize a quaternion into ``[qw, qx, qy, qz]`` order."""
    arr = np.asarray(quat, dtype=np.float64)
    if arr.shape != (4,) or not np.isfinite(arr).all():
        raise ValueError(f"quaternion must be 4 finite numbers, got {arr.tolist()!r}")
    if order == "xyzw":
        arr = np.array([arr[3], arr[0], arr[1], arr[2]], dtype=np.float64)
    elif order != "wxyz":
        raise ValueError(
            f"unsupported quaternion order {order!r}; expected 'wxyz' or 'xyzw'"
        )
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("quaternion must be non-zero")
    return arr / norm


def quat_to_rotmat(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a ``wxyz`` quaternion to a 3x3 rotation matrix."""
    w, x, y, z = to_wxyz(quat_wxyz, "wxyz")
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def yaw_from_quat_wxyz(
    quat_wxyz: Sequence[float] | np.ndarray,
    *,
    min_horizontal_proj: float = MIN_YAW_HORIZONTAL_PROJECTION,
) -> float | None:
    """Return world yaw of the local X axis, or ``None`` near vertical singularity.

    Euler ``zyx`` flips sign for gripper-down poses, so heading is extracted from
    the local X axis projected onto the world XY plane.
    """
    matrix = quat_to_rotmat(quat_wxyz)
    if float(np.hypot(matrix[0, 0], matrix[1, 0])) < min_horizontal_proj:
        return None
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi)``."""
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def quat_angle_rad(
    left_wxyz: Sequence[float] | np.ndarray,
    right_wxyz: Sequence[float] | np.ndarray,
) -> float:
    """Return the geodesic angular distance in radians between two quaternions."""
    left = to_wxyz(left_wxyz, "wxyz")
    right = to_wxyz(right_wxyz, "wxyz")
    if float(np.dot(left, right)) < 0.0:
        right = -right
    return float(
        4.0
        * np.arctan2(
            float(np.linalg.norm(left - right)),
            float(np.linalg.norm(left + right)),
        )
    )


def rotate_quat_z_wxyz(
    quat_wxyz: Sequence[float] | np.ndarray,
    delta_yaw_rad: float,
) -> np.ndarray:
    """Rotate a ``wxyz`` quaternion about world Z by ``delta_yaw_rad`` radians."""
    w2, x2, y2, z2 = to_wxyz(quat_wxyz, "wxyz")
    half = float(delta_yaw_rad) / 2.0
    w1, z1 = float(np.cos(half)), float(np.sin(half))
    return np.array(
        [
            w1 * w2 - z1 * z2,
            w1 * x2 - z1 * y2,
            w1 * y2 + z1 * x2,
            w1 * z2 + z1 * w2,
        ],
        dtype=np.float64,
    )
