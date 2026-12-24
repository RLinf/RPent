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

from rpent.spatial import projection as proj


def test_resize_maps_pixel_centres_and_rounds_boxes_outward():
    assert proj.map_pixel((1, 2), (3, 5), (8, 7)) == (4, 3)
    assert proj.map_box((1, 2, 3, 4), (3, 5), (8, 7)) == (2, 2, 8, 6)


@pytest.mark.parametrize("axes", ["opencv", "opengl"])
def test_equivalent_poses_project_to_the_same_world_points(axes):
    pose = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    if axes == "opengl":
        pose = pose @ np.diag([1, -1, -1, 1])
    k = np.array([[2, 0, 1], [0, 4, 0], [0, 0, 1]])
    depth = np.array([[0, np.nan, 2], [4, -1, np.inf]])
    rows, cols = np.array([0, 1]), np.array([2, 0])
    expected = [[10, 21, 32], [9, 18, 34]]
    dense = proj.world_from_depth(depth, k, pose, camera_axes=axes)
    assert dense.dtype == np.float64
    np.testing.assert_allclose(dense[rows, cols], expected)
    assert np.isnan(dense[~(np.isfinite(depth) & (depth > 0))]).all()


def test_projection_rejects_depth_with_a_channel_dimension():
    depth = np.ones((2, 3, 1))
    with pytest.raises(ValueError, match=r"depth_m must have shape \[H, W\]"):
        proj.world_from_depth(depth, np.eye(3), np.eye(4), camera_axes="opencv")


def test_projection_accepts_rounded_simulator_extrinsics():
    pose = np.eye(4, dtype=np.float32)
    pose[0, 1] = 2e-5
    world = proj.world_from_depth(
        np.ones((1, 1)), np.eye(3), pose, camera_axes="opencv"
    )
    np.testing.assert_array_equal(world, [[[0, 0, 1]]])


def test_unknown_axes_do_not_silently_select_a_camera_frame():
    with pytest.raises(ValueError, match="camera_axes"):
        proj.world_from_depth(
            np.ones((1, 1)), np.eye(3), np.eye(4), camera_axes="unknown"
        )


@pytest.mark.parametrize(
    "intrinsic, pose, message",
    [
        (np.eye(2), np.eye(4), "intrinsic"),
        (np.diag([0, 1, 1]), np.eye(4), "positive focal lengths"),
        (np.diag([1, -1, 1]), np.eye(4), "positive focal lengths"),
        (np.diag([1, 1, np.nan]), np.eye(4), "intrinsic"),
        (np.eye(3), np.eye(3), "cam2world"),
        (np.eye(3), np.diag([1, 1, 1, np.inf]), "cam2world"),
    ],
)
def test_invalid_calibration_is_rejected_before_projection(intrinsic, pose, message):
    with pytest.raises(ValueError, match=message):
        proj.world_from_depth(np.ones((1, 2)), intrinsic, pose, camera_axes="opencv")
