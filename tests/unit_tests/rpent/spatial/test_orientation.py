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
    rotmat_to_wxyz,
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
    assert np.linalg.norm(correction) == pytest.approx(rotation.magnitude(), abs=1e-12)
