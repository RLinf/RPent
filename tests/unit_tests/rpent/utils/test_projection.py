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

"""Pixel and camera conventions shared by sparse and dense depth queries."""

import numpy as np
import pytest

from rpent.utils.projection import (
    back_project_pixels,
    map_box,
    map_pixel,
    world_from_depth,
)


def test_resize_maps_pixel_centres_and_expands_box_edges():
    assert map_pixel((1, 2), (3, 5), (8, 7)) == (4, 3)
    assert map_box((1, 2, 3, 4), (3, 5), (8, 7)) == (2, 2, 8, 6)


@pytest.mark.parametrize("usd", [False, True])
def test_back_projection_uses_optical_depth_and_camera_axes(usd):
    pose = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    intrinsic = [[2, 0, 1], [0, 4, 0], [0, 0, 1]]
    if usd:
        meta = {
            "intrinsic_matrix": intrinsic,
            "camera_to_world": pose @ np.diag([1, -1, -1, 1]),
        }
    else:
        meta = {"intrinsic_K": intrinsic, "extrinsic_cam2world": pose}
    depth = np.array([[0, np.nan, 2], [4, -1, np.inf]])
    rows, cols = np.array([0, 1]), np.array([2, 0])
    expected = [[10, 21, 32], [9, 18, 34]]
    dense = world_from_depth(depth, meta)
    np.testing.assert_allclose(dense[rows, cols], expected)
    np.testing.assert_allclose(back_project_pixels(depth, rows, cols, meta), expected)
    assert np.isnan(dense[~(np.isfinite(depth) & (depth > 0))]).all()
