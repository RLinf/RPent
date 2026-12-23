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

"""Unit tests for invalid-depth edge snapping in Lento state_format."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from components.tools.lento.state_format import (
    ground_on_step,
    snap_foreground_depth_pixel,
)


def test_snap_invalid_depth_recovers_and_valid_clicks_never_shift() -> None:
    # Invalid zero-depth void pixel snaps to nearest valid foreground pixel.
    depth_void = np.zeros((64, 64), dtype=np.float32)
    depth_void[30:35, 30:35] = 0.60
    col_v, row_v, snapped_v = snap_foreground_depth_pixel(depth_void, 35, 32)
    assert snapped_v is True
    assert (col_v, row_v) == (34, 32)

    # NaN and +inf center pixels also recover on small images (no 64px cutoff).
    tiny = np.full((16, 16), 0.75, dtype=np.float32)
    tiny[5, 5] = np.nan
    tiny[5, 6] = np.inf
    col_n, row_n, snapped_n = snap_foreground_depth_pixel(tiny, 5, 5)
    assert snapped_n is True
    assert abs(col_n - 5) + abs(row_n - 5) == 1

    # Valid table click next to a taller box MUST NOT shift onto the box edge.
    depth_table_box = np.full((64, 64), 1.0, dtype=np.float32)
    depth_table_box[30:35, 30:35] = 0.80
    col_t, row_t, snapped_t = snap_foreground_depth_pixel(depth_table_box, 35, 32)
    assert snapped_t is False
    assert (col_t, row_t) == (35, 32)

    # Valid bowl interior click next to a rim MUST NOT shift onto the rim.
    depth_bowl = np.full((64, 64), 0.95, dtype=np.float32)
    depth_bowl[20:25, 20:25] = 0.90
    col_b, row_b, snapped_b = snap_foreground_depth_pixel(depth_bowl, 25, 22)
    assert snapped_b is False
    assert (col_b, row_b) == (25, 22)


def test_ground_on_step_records_original_pixel_provenance() -> None:
    depth = np.zeros((16, 16), dtype=np.float32)
    depth[8, 7] = 0.8
    intrinsics = np.array([[10.0, 0.0, 8.0], [0.0, 10.0, 8.0], [0.0, 0.0, 1.0]])
    world_from_camera = np.eye(4)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)

    class _Refs:
        def get_array(self, _step, _cam, kind):
            return {
                "rgb": rgb,
                "depth": depth,
                "intrinsics": intrinsics,
                "world_from_camera": world_from_camera,
            }[kind]

    class _Molmo:
        def __init__(self, point):
            self._point = point

        def ground(self, _rgb, _query):
            return SimpleNamespace(
                found=True,
                point_xy=self._point,
                image_size=(16, 16),
            )

    rec = SimpleNamespace(
        step_idx=0, state={"observation_id": "obs0", "episode_id": "ep0"}
    )
    snapped_res = ground_on_step(
        rec,
        _Refs(),
        camera="head",
        cameras=("head",),
        molmo_client=_Molmo((8, 8)),
        query="mug",
        is_still_current=lambda: True,
    )
    assert snapped_res["found"] is True
    assert snapped_res["pixel_xy"] == [7, 8]
    assert snapped_res["original_pixel_xy"] == [8, 8]
    assert snapped_res["depth_edge_snapped"] is True

    direct_res = ground_on_step(
        rec,
        _Refs(),
        camera="head",
        cameras=("head",),
        molmo_client=_Molmo((7, 8)),
        query="mug",
        is_still_current=lambda: True,
    )
    assert direct_res["found"] is True
    assert direct_res["pixel_xy"] == [7, 8]
    assert "original_pixel_xy" not in direct_res
    assert "depth_edge_snapped" not in direct_res
