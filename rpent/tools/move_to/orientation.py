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
    """Return world yaw of the local X axis projected onto XY, or ``None`` near vertical."""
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


def _normalize_rotmat(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError(
            f"rotation matrix must be a finite 3x3 array, got shape {arr.shape}"
        )
    if not (
        np.allclose(arr.T @ arr, np.eye(3), atol=1e-4)
        and np.isclose(float(np.linalg.det(arr)), 1.0, atol=1e-4)
    ):
        raise ValueError("rotation matrix must be a proper 3x3 orthogonal matrix")
    u, _, vt = np.linalg.svd(arr)
    return u @ vt


def rotmat_to_wxyz(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a unit ``[qw, qx, qy, qz]`` quaternion."""
    r = _normalize_rotmat(matrix)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array(
            [
                0.25 * s,
                (r[2, 1] - r[1, 2]) / s,
                (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array(
            [
                (r[2, 1] - r[1, 2]) / s,
                0.25 * s,
                (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array(
            [
                (r[0, 2] - r[2, 0]) / s,
                (r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                (r[1, 2] + r[2, 1]) / s,
            ],
            dtype=np.float64,
        )
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array(
            [
                (r[1, 0] - r[0, 1]) / s,
                (r[0, 2] + r[2, 0]) / s,
                (r[1, 2] + r[2, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    return to_wxyz(q, "wxyz")


def rotmat_to_rotvec(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its shortest-arc rotation vector in radians."""
    q = rotmat_to_wxyz(matrix)
    if q[0] < 0.0:
        q = -q
    vec = q[1:]
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return 2.0 * vec
    angle = 2.0 * float(np.arctan2(norm, q[0]))
    return vec * (angle / norm)
