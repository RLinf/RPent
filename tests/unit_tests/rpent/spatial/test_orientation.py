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

"""Rotation conventions and numerical limits against SciPy."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rpent.spatial.orientation import (
    quat_angle_rad,
    quat_multiply_wxyz,
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_rpy,
    rotmat_to_wxyz,
    rotvec_to_rotmat,
    rpy_of,
    rpy_to_rotmat,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)


def test_orientation_math_matches_scipy_and_flags_singularity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(3):
        r1 = Rotation.random(random_state=rng)
        r2 = Rotation.random(random_state=rng)
        q1, q2 = to_wxyz(r1.as_quat(), "xyzw"), to_wxyz(r2.as_quat(), "xyzw")
        np.testing.assert_allclose(quat_to_rotmat(q1), r1.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(
            quat_multiply_wxyz(q1, q2), to_wxyz((r1 * r2).as_quat(), "xyzw"), atol=1e-12
        )
        assert quat_angle_rad(q1, q2) == pytest.approx(
            (r1.inv() * r2).magnitude(), abs=1e-12
        )
        assert quat_angle_rad(q1, -q1) == pytest.approx(0.0, abs=1e-12)

    rot = Rotation.from_euler("z", -2.4) * Rotation.from_euler("x", np.pi)
    yaw = yaw_from_quat_wxyz(to_wxyz(rot.as_quat(), "xyzw"))
    assert yaw is not None and abs(wrap_angle_rad(yaw - (-2.4))) < 1e-12
    assert (
        yaw_from_quat_wxyz(
            to_wxyz(Rotation.from_euler("y", np.pi / 2).as_quat(), "xyzw")
        )
        is None
    )


@pytest.mark.parametrize(
    "vector",
    [np.zeros(3), [1e-10, -2e-10, 3e-10], *list(np.pi * np.eye(3)), [2, -3, 4]],
)
def test_shortest_rotation_vector_and_quaternion_match_scipy(vector) -> None:
    rotation = Rotation.from_rotvec(vector)
    matrix = rotation.as_matrix()
    np.testing.assert_allclose(
        quat_to_rotmat(rotmat_to_wxyz(matrix)), matrix, atol=1e-12
    )
    correction = rotmat_to_rotvec(matrix)
    np.testing.assert_allclose(
        Rotation.from_rotvec(correction).as_matrix(), matrix, atol=1e-12
    )
    np.testing.assert_allclose(rotvec_to_rotmat(vector), matrix, atol=1e-12)
    assert np.linalg.norm(correction) == pytest.approx(rotation.magnitude(), abs=1e-12)


def test_extrinsic_rpy_matches_scipy_including_gimbal_lock() -> None:
    rng = np.random.default_rng(19)
    for _ in range(10):
        rpy = rng.uniform(
            [-np.pi, -np.pi / 2 + 0.05, -np.pi], [np.pi, np.pi / 2 - 0.05, np.pi]
        )
        expected_matrix = Rotation.from_euler("xyz", rpy).as_matrix()
        matrix = rpy_to_rotmat(rpy)
        np.testing.assert_allclose(matrix, expected_matrix, atol=1e-12)
        np.testing.assert_allclose(
            rotmat_to_rpy(matrix),
            Rotation.from_matrix(matrix).as_euler("xyz"),
            atol=1e-12,
        )

    for pitch in (np.pi / 2, -np.pi / 2):
        for roll, yaw in ((0.0, 0.0), (0.3, 0.7), (-1.2, 0.4)):
            matrix = rpy_to_rotmat([roll, pitch, yaw])
            np.testing.assert_allclose(
                matrix,
                Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix(),
                atol=1e-12,
            )
            extracted = rotmat_to_rpy(matrix)
            assert extracted[2] == 0.0
            np.testing.assert_allclose(rpy_to_rotmat(extracted), matrix, atol=1e-12)

    for bad_rpy in ([0.0, 0.0], [0.0, np.nan, 0.0], [0.0, np.inf, 0.0]):
        with pytest.raises(ValueError, match="rpy must be 3 finite angles"):
            rpy_to_rotmat(bad_rpy)

    bad_nan = np.eye(3)
    bad_nan[0, 0] = np.nan
    bad_inf = np.eye(3)
    bad_inf[0, 0] = np.inf
    for bad_matrix in (np.eye(4), np.eye(2), bad_nan, bad_inf):
        with pytest.raises(ValueError, match="finite 3x3 array"):
            rotmat_to_rpy(bad_matrix, orthogonalize=False)
    with pytest.raises(ValueError, match="proper 3x3 orthogonal"):
        rotmat_to_rpy(np.diag([1.0, 1.0, -1.0]))
    assert rpy_of(rpy_to_rotmat([0.4, np.pi / 2, 0.2])) == [0.2, 1.571, 0.0]
    with pytest.raises(ValueError, match="rotvec"):
        rotvec_to_rotmat([0.0, 1.0])
