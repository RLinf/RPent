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

"""Unit tests for recovering grounding pixels that have no valid depth."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from components.tools.lento.state_format import (
    ground_on_step,
    snap_to_nearest_valid_depth,
)


@pytest.mark.parametrize("invalid", [0.0, np.nan, np.inf])
def test_invalid_pixel_snaps_to_closest_surface_not_the_nearest_in_depth(
    invalid: float,
) -> None:
    # A wall hole at (10, 10) with an unrelated object 3 px away and much closer
    # to the camera. The wall pixel next to the hole is the clicked surface.
    depth = np.full((32, 32), 2.05, dtype=np.float32)
    depth[:, 13:] = 0.33
    depth[9:12, 9:12] = invalid
    depth[10, 9] = 2.05
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (9, 10)


@pytest.mark.parametrize("near_col, far_col", [(9, 11), (11, 9)])
def test_equally_close_pixels_prefer_smaller_depth(near_col: int, far_col: int) -> None:
    depth = np.zeros((32, 32), dtype=np.float32)
    depth[10, near_col], depth[10, far_col] = 0.6, 0.9
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (near_col, 10)


def test_search_stops_at_three_pixels() -> None:
    depth = np.zeros((32, 32), dtype=np.float32)
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (10, 10)
    depth[10, 14] = 0.6
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (10, 10)
    depth[13, 10] = 0.6
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (10, 13)


def test_search_window_is_clipped_at_image_corners() -> None:
    depth = np.zeros((16, 16), dtype=np.float32)
    depth[0, 1] = depth[15, 14] = 0.6
    assert snap_to_nearest_valid_depth(depth, 0, 0) == (1, 0)
    assert snap_to_nearest_valid_depth(depth, 15, 15) == (14, 15)


def test_valid_pixel_next_to_closer_object_is_unchanged() -> None:
    depth = np.full((32, 32), 1.0, dtype=np.float32)
    depth[:, 11:] = 0.8
    assert snap_to_nearest_valid_depth(depth, 10, 10) == (10, 10)


def _ground(depth: np.ndarray, point_xy: tuple[int, int]) -> dict:
    arrays = {
        "rgb": np.zeros((*depth.shape, 3), dtype=np.uint8),
        "depth": depth,
        "intrinsics": np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 8.0], [0.0, 0.0, 1.0]]),
        "world_from_camera": np.eye(4),
    }
    answer = SimpleNamespace(found=True, point_xy=point_xy, image_size=(16, 16))
    return ground_on_step(
        SimpleNamespace(
            step_idx=0, state={"observation_id": "obs0", "episode_id": "ep0"}
        ),
        SimpleNamespace(get_array=lambda _step, _camera, kind: arrays[kind]),
        camera="head",
        cameras=("head",),
        molmo_client=SimpleNamespace(ground=lambda _rgb, _query: answer),
        query="mug",
        is_still_current=lambda: True,
    )


def test_ground_on_step_reports_the_snapped_and_original_pixels() -> None:
    depth = np.zeros((16, 16), dtype=np.float32)
    depth[8, 7] = 0.8
    direct = _ground(depth, (7, 8))
    assert direct["found"] is True
    assert "depth_edge_snapped" not in direct
    assert "original_pixel_xy" not in direct

    snapped = _ground(depth, (8, 8))
    assert snapped["found"] is True
    assert snapped["pixel_xy"] == [7, 8]
    assert snapped["world_xyz"] == direct["world_xyz"]
    assert snapped["depth_edge_snapped"] is True
    assert snapped["original_pixel_xy"] == [8, 8]


@pytest.mark.parametrize(
    "point_xy, error",
    [
        ((2, 2), "selected pixel has no valid measured depth"),
        ((16, 8), "pixel outside source image"),
    ],
)
def test_ground_on_step_still_fails_without_a_pixel_to_snap_to(
    point_xy: tuple[int, int], error: str
) -> None:
    depth = np.zeros((16, 16), dtype=np.float32)
    depth[8, 15] = 0.8
    result = _ground(depth, point_xy)
    assert result["found"] is False
    assert result["error"] == error
    assert "depth_edge_snapped" not in result
