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

"""Quaternion, rotation matrix and world yaw conversions in NumPy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

QuaternionOrder = Literal["wxyz", "xyzw"]
MIN_YAW_HORIZONTAL_PROJECTION = 1e-6


def _wxyz_components(quat: np.ndarray, order: QuaternionOrder) -> np.ndarray:
    if order == "wxyz":
        return quat
    if order == "xyzw":
        x, y, z, w = quat
        return np.array([w, x, y, z], dtype=np.float64)
    raise ValueError(
        f"unsupported quaternion order {order!r}; expected 'wxyz' or 'xyzw'"
    )


def to_wxyz(
    quat: Sequence[float] | np.ndarray,
    order: QuaternionOrder = "wxyz",
) -> np.ndarray:
    """Validate and normalize a quaternion into ``[qw, qx, qy, qz]`` order."""
    arr = np.asarray(quat, dtype=np.float64)
    if arr.shape != (4,) or not np.isfinite(arr).all():
        raise ValueError(f"quaternion must be 4 finite numbers, got {arr.tolist()!r}")
    arr = _wxyz_components(arr, order)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("quaternion must be non-zero")
    return arr / norm


def to_xyzw(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Reorder a wxyz quaternion without changing its sign or magnitude."""
    w, x, y, z = quat_wxyz
    return np.array([x, y, z, w], dtype=np.float64)


def quat_multiply_wxyz(
    left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Return the Hamilton product in wxyz order, without normalizing either operand."""
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rotmat(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a ``wxyz`` quaternion to a 3x3 rotation matrix."""
    return unit_quat_to_rotmat(to_wxyz(quat_wxyz, "wxyz"))


def unit_quat_to_rotmat(
    quat: Sequence[float] | np.ndarray, *, quat_order: QuaternionOrder = "wxyz"
) -> np.ndarray:
    """Build a 3x3 rotation matrix from an already normalized quaternion."""
    w, x, y, z = _wxyz_components(np.asarray(quat, dtype=np.float64), quat_order)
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


def normalize_rotmat(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Project a near-orthogonal right-handed 3x3 matrix onto a rotation."""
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


def rotmat_to_wxyz(
    matrix: Sequence[Sequence[float]] | np.ndarray, *, orthogonalize: bool = True
) -> np.ndarray:
    """Return a unit wxyz quaternion, optionally projecting a noisy matrix onto SO(3).

    Callers that have already checked the rotation can skip the projection.
    """
    r = (
        normalize_rotmat(matrix)
        if orthogonalize
        else np.asarray(matrix, dtype=np.float64)
    )
    # For a unit quaternion q, these rows form 4 q qᵀ. The largest diagonal
    # selects the best-conditioned row, including at half turns where w is zero.
    xx, xy, xz = r[0]
    yx, yy, yz = r[1]
    zx, zy, zz = r[2]
    rows = np.array(
        [
            [1 + xx + yy + zz, zy - yz, xz - zx, yx - xy],
            [zy - yz, 1 + xx - yy - zz, xy + yx, xz + zx],
            [xz - zx, xy + yx, 1 - xx + yy - zz, yz + zy],
            [yx - xy, xz + zx, yz + zy, 1 - xx - yy + zz],
        ]
    )
    return to_wxyz(rows[np.argmax(rows.diagonal())])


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


def rpy_to_rotmat(rpy: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation matrix from fixed-axis (extrinsic) ``[roll, pitch, yaw]`` radians.

    Matches ``scipy.spatial.transform.Rotation.from_euler("xyz", rpy).as_matrix()``,
    i.e. ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """
    arr = np.asarray(rpy, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(
            f"rpy must be 3 finite angles in radians, got {arr.tolist()!r}"
        )
    roll, pitch, yaw = float(arr[0]), float(arr[1]), float(arr[2])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotmat_to_rpy(
    matrix: Sequence[Sequence[float]] | np.ndarray, *, orthogonalize: bool = True
) -> np.ndarray:
    """Extract fixed-axis (extrinsic) ``[roll, pitch, yaw]`` radians from a 3x3 rotation matrix.

    Matches ``scipy.spatial.transform.Rotation.from_matrix(matrix).as_euler("xyz")``,
    setting yaw to ``0.0`` at gimbal lock (``|pitch| == pi / 2``).
    """
    if orthogonalize:
        r = normalize_rotmat(matrix)
    else:
        r = np.asarray(matrix, dtype=np.float64)
        if r.shape != (3, 3) or not np.isfinite(r).all():
            raise ValueError(
                f"rotation matrix must be a finite 3x3 array, got shape {r.shape}"
            )
    cos_pitch = float(np.hypot(r[0, 0], r[1, 0]))
    pitch = float(np.arctan2(-r[2, 0], cos_pitch))
    if cos_pitch >= 1e-7:
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    elif pitch > 0.0:
        roll = float(np.arctan2(r[0, 1], r[1, 1]))
        yaw = 0.0
    else:
        roll = float(np.arctan2(-r[0, 1], r[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def rotvec_to_rotmat(rotvec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a rotation vector in radians to a 3x3 rotation matrix (Rodrigues)."""
    arr = np.asarray(rotvec, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"rotvec must be 3 finite numbers, got {arr.tolist()!r}")
    angle = float(np.linalg.norm(arr))
    if angle < 1e-12:
        kx, ky, kz = arr
        return np.array(
            [
                [1.0, -kz, ky],
                [kz, 1.0, -kx],
                [-ky, kx, 1.0],
            ],
            dtype=np.float64,
        )
    kx, ky, kz = arr / angle
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * kx * kx + c, t * kx * ky - s * kz, t * kx * kz + s * ky],
            [t * kx * ky + s * kz, t * ky * ky + c, t * ky * kz - s * kx],
            [t * kx * kz - s * ky, t * ky * kz + s * kx, t * kz * kz + c],
        ],
        dtype=np.float64,
    )


def rpy_of(rotation: Sequence[Sequence[float]] | np.ndarray) -> list[float]:
    """Return canonical fixed-axis XYZ RPY angles in radians, rounded to 3 decimals."""
    return [round(float(value), 3) for value in rotmat_to_rpy(rotation)]
