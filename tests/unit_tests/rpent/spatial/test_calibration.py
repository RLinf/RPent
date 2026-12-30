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

"""Pure-NumPy contracts for mounting frames, grasp axes, and pad calibration."""

from __future__ import annotations

import numpy as np
import pytest

from rpent.spatial.calibration import (
    Coordinates,
    calibrate_finger_pads,
    finger_contact_centres,
    grasp_axes,
    jaw_width_mm,
    mounting_calibration,
    pose_matrix,
)
from rpent.spatial.orientation import rpy_to_rotmat


def test_mounting_calibration_coordinates_and_pose_matrix() -> None:
    cal = mounting_calibration([1.0, 2.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.8])
    np.testing.assert_array_equal(cal["base_xyz"], [1, 1, 1])
    np.testing.assert_array_equal(
        pose_matrix([0, 0, 0, 0, 0, 0, 1]), np.diag([-1, -1, 1, 1])
    )
    with pytest.raises(ValueError, match="unit"):
        pose_matrix([0] * 7)

    yaw = rpy_to_rotmat([0.0, 0.0, np.pi / 2])

    def mk(x: float = 1.0, rot: np.ndarray = yaw) -> Coordinates:
        cc = {"base_xyz": [x, 0, 1], "base_rotation": rot, "floor_top_xyz": [0, 0, 0]}
        return Coordinates.from_control({"coordinate_calibration": cc})

    c0 = mk()
    assert not c0.origin.flags.writeable and not c0.rotation.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        c0.origin[0] = 99.0
    np.testing.assert_allclose(c0.world_position([0.5, 0, 0]), [1, 0.5, 1])
    assert c0.floor_height_m == -1 and mk(1 + 1e-7).after(c0).version == 0
    assert mk(2).after(c0).version == 1
    with pytest.raises(ValueError, match="proper base rotation"):
        mk(rot=-np.eye(3))


def test_grasp_axes_and_finger_pad_calibration() -> None:
    axes = grasp_axes(np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(axes, np.eye(3), atol=1e-12)
    with pytest.raises(ValueError, match="perpendicular"):
        grasp_axes(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))

    pts = [(x, y, z) for x in (-0.01, 0.01) for y in (-0.04, -0.03) for z in (0, 0.02)]
    left = np.array(pts)
    pads = finger_contact_centres(left, left * [1, -1, 1])
    np.testing.assert_allclose(pads, [[0, -0.03, 0.01], [0, 0.03, 0.01]])

    yaw = rpy_to_rotmat([0.0, 0.0, np.pi / 2])
    w = np.eye(4)
    w[:3, :3], w[:3, 3] = yaw, [0.4, -0.2, 0.05]
    xs, ys, zs = (-0.01, 0.01), (-0.005, 0.005), (0, 0.02)
    box = np.array([(x, y, z) for x in xs for y in ys for z in zs])
    f0, f1 = w.copy(), w.copy()
    f0[0, 3], f1[0, 3] = f0[0, 3] + 0.035, f1[0, 3] - 0.035
    _, offs = calibrate_finger_pads(w, [(f0, box), (f1, box)])
    assert jaw_width_mm([f0, f1], offs) == pytest.approx(60)
