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

"""Offline CPU unit tests for shared Isaac and MuJoCo environment helpers."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from rpent.components.env import mujoco as mj
from rpent.components.env.isaac import require_isaac_eula


def test_isaac_eula_and_mujoco_helpers(monkeypatch):
    for ok in ("Y", "YES", "y", " yes "):
        monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", ok)
        require_isaac_eula()
    for bad in (None, "", "N", "NO", "1"):
        if bad is None:
            monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
        else:
            monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", bad)
        with pytest.raises(RuntimeError, match="OMNI_KIT_ACCEPT_EULA=Y"):
            require_isaac_eula()

    near, far = 0.01 * 0.5662028, 50 * 0.5662028
    s, o = mj.depth_coefficients(near, far)
    np.testing.assert_allclose([s / (1 + o), s / o], [near, 28.302675], rtol=1e-6)
    clipped = mj.mask_clipped_depth(
        np.array([1.0, 1.5, 2.0]), {"depth_near": 1.0, "depth_far": 2.0}
    )
    assert np.isnan(clipped[0]) and clipped[1] == 1.5 and np.isnan(clipped[2])

    m = NS(
        nbody=5,
        body_parentid=[0, 0, 1, 2, 0],
        geom_type=[6, 6, 6, 0],
        geom_size=[[0.2, 0.3, 0.1]] * 4,
        geom_contype=[1, 1, 0, 0],
        geom_conaffinity=[0, 0, 0, 1],
    )
    assert mj.body_subtree(m, 1) == {1, 2, 3}
    a, eye = 1 / np.sqrt(2), np.eye(3)
    s0 = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    s1 = [[a, 0, -a], [0, 1, 0], [a, 0, a]]
    d = NS(geom_xpos=np.tile([1.0, 2.0, 0.5], (4, 1)), geom_xmat=[s0, s1, eye, eye])
    pt = mj.support_point(m, d, 0, allow_plane=False)
    np.testing.assert_allclose(pt, [1, 2, 0.7])
    assert all(mj.support_point(m, d, i, allow_plane=False) is None for i in (1, 2, 3))
    np.testing.assert_equal(mj.support_point(m, d, 3, allow_plane=True), [1, 2, 0.5])

    yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    g = NS(joints=["l", "r"])
    axes = [[1, 0, 0], [0, -1, 0]]
    sm = NS(joint_name2id=g.joints.index, jnt_bodyid=[0, 1], jnt_axis=axes)
    sim = NS(model=sm, data=NS(body_xmat=[yaw, eye]))
    np.testing.assert_equal(mj.jaw_slide_axes(sim, g, yaw), [[1, 0, 0], [-1, 0, 0]])
