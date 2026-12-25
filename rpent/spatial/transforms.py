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

"""Rigid transforms, independent of robot frames and calibration storage.

``T_target_source`` maps source-frame coordinates into the target frame.
Poses contain xyz in metres followed by a quaternion in the specified order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rpent.spatial.orientation import (
    QuaternionOrder,
    quat_multiply_wxyz,
    rotmat_to_wxyz,
    to_wxyz,
    to_xyzw,
    unit_quat_to_rotmat,
)


def validate_xyz(xyz: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate and return a 3D position as float64."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"xyz must contain 3 finite numbers, got {arr.tolist()!r}")
    return arr


def validate_se3(transform: np.ndarray) -> np.ndarray:
    """Return a finite 4x4 rigid transform with a proper rotation."""
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected a finite 4x4 rigid transform")
    rotation = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
    ):
        raise ValueError("expected an SE(3) transform (proper rotation, no scaling)")
    return matrix


def _rotate(matrix: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite vectors with shape (..., 3)")
    return values @ matrix[:3, :3].T


def transform_vectors(transform: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate direction/displacement vectors (..., 3), without translation."""
    return _rotate(validate_se3(transform), vectors)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform one point (3,) or a batch (..., 3), including translation."""
    matrix = validate_se3(transform)
    return _rotate(matrix, points) + matrix[:3, 3]


def pose_to_se3(
    pose: Sequence[float] | np.ndarray, *, quat_order: QuaternionOrder
) -> np.ndarray:
    """Build a transform from xyz and a nonzero quaternion.

    The adapter decides whether a recorded pose may contain missing values.
    """
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,):
        raise ValueError(
            f"expected xyz+{quat_order} pose with shape (7,), got {values.shape}"
        )
    quat = values[3:]
    norm = np.linalg.norm(quat)
    if norm == 0:
        raise ValueError("zero-norm quaternion")
    matrix = np.eye(4)
    matrix[:3, :3] = unit_quat_to_rotmat(quat / norm, quat_order=quat_order)
    matrix[:3, 3] = values[:3]
    return matrix


def _ordered_quat(quat: np.ndarray, order: QuaternionOrder) -> np.ndarray:
    if order == "xyzw":
        return to_xyzw(quat)
    if order == "wxyz":
        return quat
    raise ValueError(
        f"unsupported quaternion order {order!r}; expected 'wxyz' or 'xyzw'"
    )


def se3_to_pose(transform: np.ndarray, *, quat_order: QuaternionOrder) -> np.ndarray:
    """Read xyz and a unit quaternion from a caller-validated rigid transform.

    The caller owns calibration tolerances. This conversion uses the given
    rotation without projecting it onto SO(3).
    """
    quat = rotmat_to_wxyz(transform[:3, :3], orthogonalize=False)
    return np.concatenate([transform[:3, 3], _ordered_quat(quat, quat_order)])


def transform_pose(
    transform: np.ndarray, pose: np.ndarray, *, quat_order: QuaternionOrder
) -> np.ndarray:
    """Apply a rigid transform and return the pose in the input quaternion order."""
    matrix = validate_se3(transform)
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError(f"expected a finite xyz+{quat_order} pose with shape (7,)")
    if np.linalg.norm(values[3:]) < 1e-12:
        raise ValueError("pose quaternion must be nonzero")
    rotation = rotmat_to_wxyz(matrix[:3, :3])
    quat = quat_multiply_wxyz(rotation, to_wxyz(values[3:], quat_order))
    xyz = matrix[:3, :3] @ values[:3] + matrix[:3, 3]
    return np.concatenate([xyz, _ordered_quat(quat, quat_order)])


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Return T_source_target from T_target_source."""
    matrix = validate_se3(transform)
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def compose_transforms(
    target_from_intermediate: np.ndarray, intermediate_from_source: np.ndarray
) -> np.ndarray:
    """Return T_target_source = T_target_intermediate @ T_intermediate_source."""
    return validate_se3(target_from_intermediate) @ validate_se3(
        intermediate_from_source
    )
