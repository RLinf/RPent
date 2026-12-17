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

"""Check the MuJoCo measurements shared by LIBERO, RoboCasa and MetaWorld."""

from types import SimpleNamespace

import numpy as np

from rpent.components.env.mujoco import (
    body_subtree,
    depth_coefficients,
    jaw_slide_axes,
    support_point,
)


def test_reversed_depth_preserves_the_near_plane_and_float32_background():
    # The MetaWorld reach-v3 renderer returns 28.302675 m for a background pixel.
    near, far = 0.01 * 0.5662028, 50 * 0.5662028
    scale, offset = depth_coefficients(near, far)
    np.testing.assert_allclose(scale / (1 + offset), near, rtol=1e-6)
    np.testing.assert_allclose(scale / offset, 28.302675, rtol=1e-6)


def test_support_excludes_neighbouring_bodies_visuals_and_tilted_surfaces():
    model = SimpleNamespace(
        nbody=5,
        body_parentid=[0, 0, 1, 2, 0],
        geom_type=[6, 6, 6, 0],
        geom_size=[[0.2, 0.3, 0.1]] * 4,
        geom_contype=[1, 1, 0, 0],
        geom_conaffinity=[0, 0, 0, 1],
    )
    assert body_subtree(model, 1) == {1, 2, 3}
    sideways = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    a = 1 / np.sqrt(2)
    tilted = [[a, 0, -a], [0, 1, 0], [a, 0, a]]
    data = SimpleNamespace(
        geom_xpos=np.tile([1.0, 2.0, 0.5], (4, 1)),
        geom_xmat=[sideways, tilted, np.eye(3), np.eye(3)],
    )
    np.testing.assert_allclose(
        support_point(model, data, 0, allow_plane=False), [1, 2, 0.7]
    )
    for i in (1, 2, 3):
        assert support_point(model, data, i, allow_plane=False) is None
    np.testing.assert_equal(
        support_point(model, data, 3, allow_plane=True), [1, 2, 0.5]
    )
    assert data.geom_xpos[0, 2] == 0.5


def test_jaw_axes_follow_the_rotated_body_then_the_grip_site():
    yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    gripper = SimpleNamespace(joints=["left", "right"])
    sim = SimpleNamespace(
        model=SimpleNamespace(
            joint_name2id=gripper.joints.index,
            jnt_bodyid=[0, 1],
            jnt_axis=[[1, 0, 0], [0, -1, 0]],
        ),
        data=SimpleNamespace(body_xmat=[yaw, np.eye(3)]),
    )
    np.testing.assert_equal(jaw_slide_axes(sim, gripper, yaw), [[1, 0, 0], [-1, 0, 0]])
