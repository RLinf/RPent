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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.r1.geometry import (
    Coordinates,
    finger_contact_centres,
    grasp_axes,
    mask_clipped_depth,
    rpy_of,
)


def test_depth_clipping_discards_both_planes_without_changing_the_frame():
    depth = np.array([1.0, 1.00005, 1.5, 1.99999, 2.0, np.nan])
    valid = mask_clipped_depth(depth, {"depth_near": 1.0, "depth_far": 2.0})
    np.testing.assert_equal(valid, [np.nan, np.nan, 1.5, np.nan, np.nan, np.nan])
    assert depth[0] == 1 and depth[-2] == 2


def test_measured_grasp_frame_uses_opposed_faces_and_is_independent_of_pad_order():
    left = np.array(
        [[x, y, z] for x in (-0.01, 0.01) for y in (-0.04, -0.03) for z in (0, 0.02)]
    )
    pads = finger_contact_centres(left, left * [1, -1, 1])
    np.testing.assert_allclose(pads, [[0, -0.03, 0.01], [0, 0.03, 0.01]])
    axis = pads[1] - pads[0]
    wrist = [0.0, 0.0, 1.0]
    np.testing.assert_allclose(grasp_axes(-axis, wrist), grasp_axes(axis, wrist))
    with pytest.raises(ValueError, match="perpendicular"):
        grasp_axes(axis, axis)
    with pytest.raises(ValueError, match="inner contact"):
        finger_contact_centres(left[:2], -left)


def test_calibration_follows_the_mobile_mount_but_ignores_small_sensor_noise():
    yaw = Rotation.from_euler("z", np.pi / 2).as_matrix()

    def measure(x=1.0, rotation=yaw):
        return Coordinates.from_control(
            {
                "coordinate_calibration": {
                    "base_xyz": [x, 0, 1],
                    "base_rotation": rotation,
                    "floor_top_xyz": [0, 0, 0],
                }
            }
        )

    first = measure()
    np.testing.assert_allclose(first.world_position([0.5, 0, 0]), [1, 0.5, 1])
    np.testing.assert_allclose(first.points([1, 0.5, 1]), [0.5, 0, 0], atol=1e-9)
    assert first.floor_height_m == -1 and first.table_height_m is None
    assert measure(1 + 1e-7).after(first).version == 0
    assert measure(2).after(first).version == 1
    assert measure(rotation=np.eye(3)).after(first).version == 1
    with pytest.raises(ValueError, match="proper base rotation"):
        measure(rotation=-np.eye(3))


def test_singular_pose_has_a_stable_roll_pitch_yaw_representation():
    pose = Rotation.from_euler("xyz", [0.4, np.pi / 2, 0.2]).as_matrix()
    assert rpy_of(pose) == [0.2, 1.571, 0.0]
