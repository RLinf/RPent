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

"""Shared behavior of recorded views and world-map queries."""

import numpy as np
import pytest

from rpent.session import EnvState
from rpent.tools.world_coordinates import (
    WorldMapQueries,
    prepare_view_artifacts,
    query_world_map,
)


@pytest.mark.parametrize(
    ("per_axis", "expected", "counts"),
    [(False, [1, 2, 3], [1, 1, 1]), (True, [1, 6, 10], [1, 2, 2])],
)
def test_pixel_window_clips_at_edge_and_counts_partial_points(
    tmp_path, per_axis, expected, counts
):
    state = EnvState(tmp_path)
    world = np.array([[[1, 2, 3], [np.nan, 10, 17], [99, 99, 99]]])
    with state.record_step(state={"step_idx": 0, "artifacts": {"head": {}}}) as step:
        state.save("head_world_xyz.npy", world, step=step)

    queries = WorldMapQueries(per_axis_median=per_axis)
    result = queries.sample_world_xyz(state, view="head", pixels=[[0, 0]])
    assert result.data["samples"] == [
        {
            "pixel": [0, 0],
            "valid": True,
            "xyz": expected,
            "valid_points": 1,
            "valid_coordinates": counts,
        }
    ]


def test_box_returns_absolute_pixels_and_statistics_before_sampling(tmp_path):
    state = EnvState(tmp_path)
    world = np.full((4, 5, 3), 99.0)
    world[1:3, 1:4] = [
        [[1, 2, 3], [4, np.nan, 6], [3, 4, 5]],
        [[5, 6, 7], [8, 9, np.inf], [15, 16, 17]],
    ]
    with state.record_step(state={"step_idx": 0, "artifacts": {"head": {}}}) as step:
        state.save("head_world_xyz.npy", world, step=step)

    box = query_world_map(state, view="head", bbox=[1, 1, 3, 4], max_points=2).data
    assert box["valid_points"] == 4
    assert box["returned_points"] == 2
    assert box["xyz_median"] == [4, 5, 6]
    assert box["points"] == [
        {"pixel": [1, 1], "xyz": [1, 2, 3]},
        {"pixel": [2, 3], "xyz": [15, 16, 17]},
    ]


def test_view_artifacts_preserve_write_order_and_borrow_arrays(tmp_path):
    state = EnvState(tmp_path)
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    depth = np.ones((4, 5))
    world = np.ones((6, 7, 3))
    views = {
        "color": {"depth": depth, "world_xyz": world, "rgb": rgb},
        "points": {"depth": depth, "world_xyz": world},
        "meta": {"camera_meta": {"name": "fixed"}},
    }
    paths, specs, files = prepare_view_artifacts(state, views, step=3)

    assert list(specs) == ["color", "points"]
    assert specs["color"]["image_shape"] == [2, 3]
    assert specs["points"]["image_shape"] == [6, 7]
    assert paths["meta"] == {
        "camera_meta": str(state.artifact_path("meta_camera_meta.json", step=3))
    }
    assert [name for name, _ in files] == [
        "color_rgb.png",
        "color_depth.npy",
        "color_world_xyz.npy",
        "points_depth.npy",
        "points_world_xyz.npy",
        "meta_camera_meta.json",
    ]
    assert files[0][1] is rgb and files[1][1] is depth and files[2][1] is world
    assert state.latest_step is None
    assert not state.artifact_path("color_rgb.png", step=3).exists()
