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

from rpent.utils import projection as proj


def test_resize_maps_pixel_centres_and_rounds_boxes_outward():
    assert proj.map_pixel((1, 2), (3, 5), (8, 7)) == (4, 3)
    assert proj.map_box((1, 2, 3, 4), (3, 5), (8, 7)) == (2, 2, 8, 6)


@pytest.mark.parametrize(
    ("axes", "expected"),
    [("opencv", [4, 2, 2]), ("opengl", [4, -2, -2])],
)
def test_camera_axes_control_the_sign_of_y_and_z(axes, expected):
    depth = np.full((2, 3), 2.0)
    pose = np.eye(4)
    k = np.eye(3)
    dense = proj.world_from_depth(depth, k, pose, camera_axes=axes)
    samples = proj.back_project_pixels(
        depth, np.array([1]), np.array([2]), k, pose, camera_axes=axes
    )
    np.testing.assert_array_equal(dense[1, 2], expected)
    np.testing.assert_array_equal(samples, [expected])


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
    rr, cc = np.indices(depth.shape)
    samples = proj.back_project_pixels(depth, rr, cc, k, pose, camera_axes=axes)
    np.testing.assert_allclose(samples, dense.reshape(-1, 3), equal_nan=True)


def test_empty_selection_returns_no_world_points():
    empty = np.array([], dtype=np.intp)
    points = proj.back_project_pixels(
        np.ones((2, 3)), empty, empty, np.eye(3), np.eye(4), camera_axes="opencv"
    )
    assert points.shape == (0, 3)


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1), (3, 3, 1), (1, 1, 1)])
def test_projection_requires_a_2d_depth_raster(shape):
    depth = np.ones(shape)
    message = f"depth_m must have shape [H, W], got {shape}"
    with pytest.raises(ValueError) as dense_error:
        proj.world_from_depth(depth, np.eye(3), np.eye(4), camera_axes="opencv")
    assert str(dense_error.value) == message
    with pytest.raises(ValueError) as sparse_error:
        proj.back_project_pixels(
            depth,
            np.array([0]),
            np.array([0]),
            np.eye(3),
            np.eye(4),
            camera_axes="opencv",
        )
    assert str(sparse_error.value) == message


def test_unknown_axes_do_not_silently_select_a_camera_frame():
    with pytest.raises(ValueError, match="camera_axes"):
        proj.world_from_depth(
            np.ones((1, 1)), np.eye(3), np.eye(4), camera_axes="unknown"
        )
