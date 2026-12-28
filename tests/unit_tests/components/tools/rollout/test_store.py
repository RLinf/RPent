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

"""Offline CPU unit tests for in-memory ``RGBDFrame`` and ``ObservationStore``."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from components.tools.rollout.frame import (
    MIN_SURFACE_POINTS,
    RGBDFrame,
    display_shape,
    encode_png,
    segment_box,
    surface_geometry,
)
from components.tools.rollout.store import ObservationStore
from rpent.session import EnvState
from rpent.spatial.projection import world_from_depth


def test_rgbd_frame_depth_sampling_png_and_surface_helpers() -> None:
    depth = np.array([[0.0, np.nan, 1.5], [2.0, -1.0, np.inf]], np.float32)
    k = [[4, 0, 1], [0, 4, 1], [0, 0, 1]]
    cal = {"intrinsic_K": k, "extrinsic_cam2world": np.eye(4)}
    raw = np.zeros((2, 3, 3), np.uint8)
    ann = np.ones((2, 3, 3), np.uint8)
    frame = RGBDFrame(raw, ann, calibration=cal, depth_m=depth)
    mask = np.array([[True, False, True], [True, True, False]])
    np.testing.assert_allclose(
        frame.sample_mask(mask),
        world_from_depth(depth, np.asarray(k), np.eye(4), camera_axes="opencv")[mask],
        equal_nan=True,
    )
    # Explicit camera_axes is required for camera_to_world and honored for both conventions.
    with pytest.raises(KeyError, match="camera_axes"):
        RGBDFrame(
            raw,
            ann,
            calibration={"intrinsic_matrix": k, "camera_to_world": np.eye(4)},
            depth_m=depth,
        ).sample_pixel(0, 2)
    with pytest.raises(ValueError, match="camera_axes"):
        RGBDFrame(
            raw,
            ann,
            calibration={
                "intrinsic_matrix": k,
                "camera_to_world": np.eye(4),
                "camera_axes": "usd",
            },
            depth_m=depth,
        ).sample_pixel(0, 2)
    for axes in ("opencv", "opengl"):
        cal_c2w = {
            "intrinsic_matrix": k,
            "camera_to_world": np.eye(4),
            "camera_axes": axes,
        }
        np.testing.assert_allclose(
            RGBDFrame(raw, ann, calibration=cal_c2w, depth_m=depth).sample_mask(mask),
            world_from_depth(depth, np.asarray(k), np.eye(4), camera_axes=axes)[mask],
            equal_nan=True,
        )
    frame.release_uncompressed_rgb(keep_png=True)
    assert frame._raw_png is not None and frame._annotated_png is None
    assert frame.raw_rgb is None and frame.annotated_rgb is None

    raw_png = encode_png(np.full((6, 8, 3), 120, dtype=np.uint8))
    resized_png = encode_png(raw_png, size=(4, 3))
    with Image.open(io.BytesIO(resized_png)) as im:
        assert im.size == (4, 3)

    assert display_shape((40, 80), 20) == (10, 20)
    assert display_shape((40, 80), None) == (40, 80)
    with pytest.raises(ValueError, match="positive"):
        display_shape((40, 80), 0)

    t = np.linspace(-0.1, 0.1, 100)
    surf = surface_geometry(np.column_stack((t, t, t * 0 + 0.5)))
    assert surf is not None and surf["axis_yaw"] == round(np.pi / 4, 3)
    assert surface_geometry(np.zeros((10, 3)))["axis_yaw"] is None
    assert surface_geometry(np.zeros((MIN_SURFACE_POINTS - 1, 3))) is None

    m = np.zeros((5, 8), bool)
    m[2:4, 1:6] = True
    assert segment_box(m, None) == [2, 1, 4, 6]
    assert segment_box(m, [-1, 1.5, 5.1, 6]) == [1, 0, 5, 6]


def test_observation_store_lazy_capture_masks_and_optional_env_state(tmp_path) -> None:
    captures = 0

    def _capture(cam: str):
        nonlocal captures
        captures += 1
        rgb = np.full((8, 8, 3), captures, dtype=np.uint8)
        world = np.ones((8, 8, 3), dtype=np.float32)
        return rgb, world, {"camera": cam}

    store = ObservationStore(
        cameras=("front", "wrist"),
        capture=_capture,
        display_size=8,
        keep_raw_png=True,
    )
    store.record({"step": 0}, frame_version=0, terminated=False, truncated=False)
    assert captures == 0
    imgs, summaries = store.collect_views("wrist")
    assert (
        captures == 1
        and len(imgs) == 1
        and summaries == [{"camera": "wrist", "size": [8, 8]}]
    )

    mask = np.zeros((8, 8), dtype=bool)
    mask[1:4, 2:5] = True
    mid = store.register_mask(0, "wrist", mask)
    entry = store.get_mask(mid)
    assert entry is not None and entry[:2] == (0, "wrist")
    unpacked = np.unpackbits(entry[2], count=64).view(bool).reshape(8, 8)
    np.testing.assert_array_equal(unpacked, mask)

    # Bounded RGB release keeps step[-3] raw PNG when keep_raw_png=True.
    for idx in range(1, 3):
        store.record({"step": idx}, frame_version=0, terminated=False, truncated=False)
    assert store.steps[0].cameras["wrist"].raw_rgb is None
    assert store.steps[0].cameras["wrist"].raw_png()

    # Optional EnvState persistence captures eagerly and writes PNGs.
    env_state = EnvState(tmp_path)
    persisted = ObservationStore(
        cameras=("front",),
        capture=_capture,
        state=env_state,
        record_artifacts=True,
    )
    rec = persisted.record(
        {"step": 0}, frame_version=0, terminated=False, truncated=False
    )
    assert rec is not None and len(persisted.frames) == 1
    assert any(p.name == "front.png" for p in tmp_path.rglob("*.png"))
