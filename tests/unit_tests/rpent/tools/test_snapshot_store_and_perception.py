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

"""Offline contracts for lazy RGB-D projection, diskless/batched segmentation, and in-memory storage."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

import rpent.tools.robot.frame as observation_mod
from components.models.sam3.client import Sam3Result
from rpent.session import EnvState
from rpent.tools.perception import SegmentTool, back_project
from rpent.tools.robot import CalibratedFrame as GeometryObservation
from rpent.tools.robot import InMemoryObservationStore
from rpent.tools.toolkit import ToolCancelled


def _pinhole_observation(
    *,
    camera: str = "overhead",
    step: int = 0,
    shape: tuple[int, int] = (8, 10),
    depth_value: float = 1.5,
    world_frame_id: str = "table_world",
    camera_axes: str = "opencv",
    intrinsics: np.ndarray | None = None,
    pose: np.ndarray | None = None,
    depth_m: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> GeometryObservation:
    h, w = shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(w, dtype=np.uint8) * 10
    rgb[:, :, 1] = (np.arange(h, dtype=np.uint8) * 10)[:, None]
    depth = (
        np.full((h, w), depth_value, dtype=np.float64) if depth_m is None else depth_m
    )
    k = (
        np.array([[20.0, 0.0, w / 2], [0.0, 20.0, h / 2], [0.0, 0.0, 1.0]])
        if intrinsics is None
        else intrinsics
    )
    cam2world = np.eye(4, dtype=np.float64) if pose is None else pose
    return GeometryObservation(
        camera=camera,
        step=step,
        world_frame_id=world_frame_id,
        rgb=rgb,
        depth_m=depth,
        intrinsics=k,
        camera_to_world=cam2world,
        up_direction=np.array([0.0, 0.0, 1.0]),
        valid_mask=valid_mask,
        camera_axes=camera_axes,
    )


def test_depth_backed_observation_projects_lazily_for_back_project_and_segment(
    monkeypatch,
):
    full_calls = 0
    orig_world_from_depth = observation_mod.world_from_depth

    def counting_world_from_depth(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_world_from_depth(*args, **kwargs)

    monkeypatch.setattr(observation_mod, "world_from_depth", counting_world_from_depth)

    obs = _pinhole_observation(shape=(8, 10), depth_value=2.0)
    assert full_calls == 0
    assert obs.optical_depth() is obs.depth_m
    assert full_calls == 0

    provider = SimpleNamespace(get_observation=lambda **_: obs)
    pts_res = back_project(
        camera="overhead",
        step=0,
        selection={
            "image_shape": [8, 10],
            "points_rc": [[1, 2], [4, 6]],
            "height_m": [1.5, 2.5],
        },
        observations=provider,
    ).data
    assert pts_res["status"] == "sampled"
    assert full_calls == 0

    box_res = back_project(
        camera="overhead",
        step=0,
        selection={"image_shape": [8, 10], "box_rc": [1, 2, 5, 7]},
        observations=provider,
    ).data
    assert box_res["status"] == "sampled"
    assert box_res["n_valid"] == 20
    assert full_calls == 0

    mask = np.zeros((8, 10), dtype=bool)
    mask[2:6, 3:7] = True
    seg = SegmentTool(
        observations=provider,
        segmenter=SimpleNamespace(
            segment=lambda image, **_: Sam3Result(found=True, score=0.9, mask=mask)
        ),
        state=None,
        render_overlay=False,
    )
    seg_res = seg.segment(camera="overhead", step=0, prompt="cup")
    assert seg_res.data["found"] is True
    assert seg_res.data["n_valid"] == 16
    assert seg_res.images == []
    assert full_calls == 0

    # Full projection materializes once on demand and matches every sparse sample.
    full = obs.world_xyz
    assert full_calls == 1
    assert full is obs.world_xyz
    assert full_calls == 1
    assert not full.flags.writeable
    np.testing.assert_allclose(pts_res["samples_xyz"][0], full[1, 2])
    np.testing.assert_allclose(pts_res["samples_xyz"][1], full[4, 6])
    np.testing.assert_allclose(seg_res.data["world_xyz"], np.median(full[mask], axis=0))


def test_geometry_observation_opengl_skew_overflow_numpy_ints_and_empty_queries():
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pose_gl = np.eye(4)
    pose_gl[:3, :3] = rot
    pose_gl[:3, 3] = [1.0, 2.0, 3.0]
    obs_gl = _pinhole_observation(
        step=np.int64(0),
        shape=(4, 4),
        depth_value=2.0,
        camera_axes="opengl",
        intrinsics=np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]),
        pose=pose_gl,
    )
    pts, valid = obs_gl.sample_pixels([2], [1])
    assert valid.tolist() == [True]
    np.testing.assert_allclose(pts[0], [2.0, 2.0, 1.0])
    np.testing.assert_allclose(obs_gl.world_xyz[2, 1], [2.0, 2.0, 1.0])

    # world_xyz + camera_axes="opengl" normalizes camera_to_world for optical depth checks.
    world_gl = np.tile(np.array([1.0, 2.0, 1.0]), (2, 2, 1))
    obs_world_gl = GeometryObservation(
        "overhead",
        0,
        "world",
        np.zeros((2, 2, 3), dtype=np.uint8),
        world_xyz=world_gl,
        camera_to_world=pose_gl,
        camera_axes="opengl",
    )
    assert obs_world_gl.valid_mask.all()
    np.testing.assert_allclose(obs_world_gl.optical_depth(), 2.0)

    # Non-zero skew intrinsics stay exact across sparse and lazy full projection.
    skewed_k = np.array([[10.0, 1.5, 2.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]])
    obs_skew = _pinhole_observation(shape=(4, 4), depth_value=1.5, intrinsics=skewed_k)
    skew_pts, skew_valid = obs_skew.sample_pixels([1, 3], [2, 0])
    assert skew_valid.tolist() == [True, True]
    np.testing.assert_allclose(skew_pts[0], obs_skew.world_xyz[1, 2])
    np.testing.assert_allclose(skew_pts[1], obs_skew.world_xyz[3, 0])

    # Overflowing depths stay excluded consistently before and after .world_xyz materialization.
    overflow_depth = np.full((3, 3), 1.0, dtype=np.float64)
    overflow_depth[0, 0] = 1e308
    small_f = np.array([[1e-2, 0.0, 1.0], [0.0, 1e-2, 1.0], [0.0, 0.0, 1.0]])
    obs_ovf = _pinhole_observation(
        shape=(3, 3), depth_m=overflow_depth, intrinsics=small_f
    )
    _, before_valid = obs_ovf.sample_pixels([0, 1], [0, 1])
    before_box = obs_ovf.sample_box(0, 0, 3, 3)
    before_mask = obs_ovf.sample_mask(np.ones((3, 3), dtype=bool))
    _ = obs_ovf.world_xyz
    _, after_valid = obs_ovf.sample_pixels([0, 1], [0, 1])
    after_box = obs_ovf.sample_box(0, 0, 3, 3)
    after_mask = obs_ovf.sample_mask(np.ones((3, 3), dtype=bool))
    assert before_valid.tolist() == after_valid.tolist() == [False, True]
    assert len(before_box) == len(after_box) == 8
    assert len(before_mask) == len(after_mask) == 8

    # Empty queries and numpy integer bounds.
    empty_pts, empty_valid = obs_gl.sample_pixels([], [])
    assert empty_pts.shape == (0, 3) and empty_valid.shape == (0,)
    assert obs_gl.sample_box(
        np.int64(1), np.int64(1), np.int64(1), np.int64(3)
    ).shape == (0, 3)
    assert obs_gl.sample_mask(np.zeros((4, 4), dtype=bool)).shape == (0, 3)

    # Caller valid_mask excludes masked-out pixels even with positive depth.
    partial_valid = np.ones((4, 4), dtype=bool)
    partial_valid[1, 1] = False
    obs_masked = _pinhole_observation(shape=(4, 4), valid_mask=partial_valid)
    _, pv = obs_masked.sample_pixels([1, 2], [1, 2])
    assert pv.tolist() == [False, True]

    with pytest.raises(AttributeError):
        obs_gl.step = 1  # type: ignore[misc]
    with pytest.raises(ValueError, match="camera_axes"):
        _pinhole_observation(camera_axes="invalid")
    with pytest.raises(ValueError, match="camera_to_world"):
        GeometryObservation(
            "overhead",
            0,
            "world",
            np.zeros((2, 2, 3), dtype=np.uint8),
            world_xyz=np.ones((2, 2, 3)),
            camera_axes="opengl",
        )
    with pytest.raises(ValueError, match="recorded step"):
        GeometryObservation(
            "overhead",
            True,  # type: ignore[arg-type]
            "world",
            np.zeros((2, 2, 3), dtype=np.uint8),
            world_xyz=np.ones((2, 2, 3)),
        )
    with pytest.raises(IndexError):
        obs_gl.sample_pixels([4], [0])
    with pytest.raises(ValueError, match="box"):
        obs_gl.sample_box(2, 0, 1, 2)
    with pytest.raises(ValueError, match="mask"):
        obs_gl.sample_mask(np.ones((2, 2), dtype=bool))


def test_png_caching_compaction_and_concurrent_lazy_properties():
    obs = _pinhole_observation(shape=(6, 8), depth_value=1.2)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pngs = list(pool.map(lambda _: obs.png_bytes(), range(8)))
        worlds = list(pool.map(lambda _: obs.world_xyz, range(8)))
    assert all(p is pngs[0] and p.startswith(b"\x89PNG") for p in pngs)
    assert all(w is worlds[0] for w in worlds)

    compact_png = obs.compact_rgb(keep_png=True)
    assert compact_png.image_shape == (6, 8)
    assert compact_png.png_bytes() is pngs[0]
    np.testing.assert_array_equal(compact_png.rgb, obs.rgb)
    pts, valid = compact_png.sample_pixels([2], [3])
    assert valid.tolist() == [True]
    np.testing.assert_allclose(pts[0], obs.world_xyz[2, 3])
    assert compact_png.compact_rgb(keep_png=True) is compact_png

    compact_drop = compact_png.compact_rgb(keep_png=False)
    assert compact_drop.image_shape == (6, 8)
    assert compact_drop.compact_rgb(keep_png=False) is compact_drop
    with pytest.raises(RuntimeError, match="released"):
        _ = compact_drop.rgb
    with pytest.raises(RuntimeError, match="released"):
        compact_drop.png_bytes()
    with pytest.raises(RuntimeError, match="already released"):
        compact_drop.compact_rgb(keep_png=True)
    res = back_project(
        camera="overhead",
        step=0,
        selection={"image_shape": [6, 8], "points_rc": [[2, 3]]},
        observations=SimpleNamespace(get_observation=lambda **_: compact_drop),
    ).data
    assert res["status"] == "sampled"
    np.testing.assert_allclose(res["samples_xyz"][0], obs.world_xyz[2, 3])


def test_segment_tool_diskless_mode_and_overlay_toggle(tmp_path):
    obs = _pinhole_observation(shape=(6, 8), depth_value=1.0)
    mask = np.zeros((6, 8), dtype=bool)
    mask[1:5, 1:5] = True
    provider = SimpleNamespace(get_observation=lambda **_: obs)
    segmenter = SimpleNamespace(
        segment=lambda image, **_: Sam3Result(found=True, score=0.88, mask=mask)
    )

    with_overlay = SegmentTool(
        observations=provider, segmenter=segmenter, state=None, render_overlay=True
    )
    res_overlay = with_overlay.segment(camera="overhead", prompt="cup")
    assert res_overlay.data["found"] is True
    assert res_overlay.data["mask_artifact"] is None
    assert res_overlay.data["segment_artifact"] is None
    assert "overlay_artifact" not in res_overlay.data
    assert len(res_overlay.images) == 1
    assert res_overlay.images[0].startswith(b"\x89PNG")
    assert len(res_overlay.image_metadata) == 1
    overlay_meta = res_overlay.image_metadata[0]
    assert overlay_meta.camera == "overhead"
    assert overlay_meta.step == 0
    assert overlay_meta.image_shape == (6, 8)
    assert overlay_meta.media_type == "image/png"
    assert overlay_meta.artifact is None
    assert overlay_meta.role == "segmentation_overlay"

    # Diskless mode still enforces recorded_observation step and raster checks before inference.
    strict_diskless = SegmentTool(
        observations=provider,
        segmenter=SimpleNamespace(
            segment=lambda *a, **kw: pytest.fail("invalid reference reached inference")
        ),
        state=None,
    )
    assert strict_diskless.segment(camera="overhead", step=True, prompt="cup").is_error
    assert strict_diskless.segment(
        camera="overhead", step=0, prompt="cup", image_shape=[4, 5]
    ).is_error

    no_overlay = SegmentTool(
        observations=provider, segmenter=segmenter, state=None, render_overlay=False
    )
    res_fast = no_overlay.segment(camera="overhead", prompt="cup")
    assert res_fast.data["found"] is True
    assert res_fast.data["world_xyz"] == res_overlay.data["world_xyz"]
    assert res_fast.images == []
    assert res_fast.image_metadata == ()

    # With EnvState and render_overlay=False: mask and JSON persist, overlay is skipped.
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    disk_no_overlay = SegmentTool(
        observations=provider, segmenter=segmenter, state=state, render_overlay=False
    )
    res_disk = disk_no_overlay.segment(camera="overhead", prompt="cup")
    assert res_disk.data["mask_artifact"] is not None
    assert res_disk.data["segment_artifact"] is not None
    assert "overlay_artifact" not in res_disk.data
    assert res_disk.images == []
    assert res_disk.image_metadata == ()


def test_segment_tool_batch_text_queries_multithreaded_validation_and_errors():
    obs_a = _pinhole_observation(camera="overhead", step=0, shape=(6, 8))
    obs_b = _pinhole_observation(camera="wrist", step=0, shape=(6, 8))
    obs_a_alt = _pinhole_observation(camera="overhead", step=1, shape=(6, 8))
    # Change one pixel on obs_a_alt so its PNG bytes differ from obs_a.
    alt_rgb = obs_a_alt.rgb.copy()
    alt_rgb[0, 0] = [255, 255, 255]
    obs_a_alt = GeometryObservation(
        "overhead",
        1,
        "table_world",
        alt_rgb,
        depth_m=obs_a_alt.depth_m,
        intrinsics=obs_a_alt.intrinsics,
        camera_to_world=obs_a_alt.camera_to_world,
    )
    views = {"overhead": obs_a, "wrist": obs_b}
    provider = SimpleNamespace(get_observation=lambda *, camera, step: views[camera])

    mask_cup = np.zeros((6, 8), dtype=bool)
    mask_cup[0:4, 0:4] = True
    mask_bowl = np.zeros((6, 8), dtype=bool)
    mask_bowl[2:6, 4:8] = True
    masks = {"cup": mask_cup, "bowl": mask_bowl}

    class _FakeBatchSegmenter:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.single_calls: list[tuple[str | None, list[int] | None, float]] = []
            self.batch_calls: list[tuple[list[str], float]] = []
            self.mode = "ok"

        def segment(
            self,
            image: bytes,
            *,
            text_prompt: str | None = None,
            point: list[int] | None = None,
            min_score: float = 0.2,
        ) -> Sam3Result:
            with self._lock:
                self.single_calls.append((text_prompt, point, min_score))
            if text_prompt is not None:
                return Sam3Result(
                    found=text_prompt in masks, score=0.9, mask=masks.get(text_prompt)
                )
            return Sam3Result(found=True, score=0.9, mask=mask_cup)

        def segment_texts(
            self,
            image: bytes,
            prompts: list[str],
            *,
            min_score: float = 0.2,
        ) -> list[Sam3Result]:
            with self._lock:
                self.batch_calls.append((list(prompts), min_score))
            if self.mode == "error":
                raise RuntimeError("sam3 unavailable")
            if self.mode == "cancel":
                raise ToolCancelled("cancelled")
            if self.mode == "short":
                return [Sam3Result(found=True, score=0.9, mask=mask_cup)]
            return [
                Sam3Result(found=p in masks, score=0.9, mask=masks.get(p))
                for p in prompts
            ]

    seg_client = _FakeBatchSegmenter()
    tool = SegmentTool(
        observations=provider,
        segmenter=seg_client,
        state=None,
        render_overlay=False,
    )

    # Coalescing works across ThreadPoolExecutor worker threads (not just caller thread).
    calls = [
        ("segment", {"camera": "overhead", "prompt": " cup "}),
        (
            "segment",
            {
                "camera": "overhead",
                "prompt": "bowl",
                "point": [3, 5],
                "image_shape": [6, 8],
            },
        ),
        ("segment", {"camera": "overhead", "prompt": "cup"}),
        ("segment", {"camera": "wrist", "prompt": "cup"}),
        ("segment", {"camera": "overhead", "prompt": "cup", "min_score": 0.5}),
        ("segment", {"camera": "overhead", "point": [1, 1], "image_shape": [6, 8]}),
    ]
    with tool.batch_text_queries(calls), ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: tool.segment(**item[1]), calls))

    assert all(r.data["found"] is True for r in results)
    assert seg_client.batch_calls == [(["cup", "bowl"], 0.2)]
    assert sorted(seg_client.single_calls, key=lambda x: str(x)) == sorted(
        [("cup", None, 0.2), ("cup", None, 0.5), (None, [1, 1], 0.2)],
        key=lambda x: str(x),
    )

    # Invalid sibling calls (overlong prompt or out-of-bounds point) cannot poison a bucket.
    seg_client.batch_calls.clear()
    seg_client.single_calls.clear()
    poisoned_calls = [
        ("segment", {"camera": "overhead", "prompt": "cup"}),
        ("segment", {"camera": "overhead", "prompt": "x" * 1025}),
        (
            "segment",
            {
                "camera": "overhead",
                "prompt": "bowl",
                "point": [99, 99],
                "image_shape": [6, 8],
            },
        ),
    ]
    with tool.batch_text_queries(poisoned_calls):
        valid_res = tool.segment(**poisoned_calls[0][1])
    assert valid_res.data["found"] is True
    assert seg_client.batch_calls == []
    assert seg_client.single_calls == [("cup", None, 0.2)]

    # Duplicate identical prompts share one single-prompt call.
    seg_client.single_calls.clear()
    dup_calls = [
        ("segment", {"camera": "overhead", "prompt": "cup"}),
        ("segment", {"camera": "overhead", "prompt": "cup"}),
    ]
    with tool.batch_text_queries(dup_calls):
        dup_results = [tool.segment(**args) for _, args in dup_calls]
    assert all(r.data["found"] is True for r in dup_results)
    assert seg_client.batch_calls == []
    assert seg_client.single_calls == [("cup", None, 0.2)]

    # Frame change between calls with step=-1 falls back instead of reusing stale masks.
    seg_client.batch_calls.clear()
    seg_client.single_calls.clear()
    pair_calls = [
        ("segment", {"camera": "overhead", "prompt": "cup"}),
        ("segment", {"camera": "overhead", "prompt": "bowl"}),
    ]
    with tool.batch_text_queries(pair_calls):
        first = tool.segment(**pair_calls[0][1])
        views["overhead"] = obs_a_alt
        second = tool.segment(**pair_calls[1][1])
    views["overhead"] = obs_a
    assert first.data["found"] is True and second.data["found"] is True
    assert seg_client.batch_calls == [(["cup", "bowl"], 0.2)]
    assert seg_client.single_calls == [("bowl", None, 0.2)]

    # Multi-threaded batch failures cache the error once and raise fresh exceptions per thread.
    seg_client.batch_calls.clear()
    seg_client.mode = "error"
    with tool.batch_text_queries(pair_calls), ThreadPoolExecutor(max_workers=2) as pool:
        err_results = list(pool.map(lambda item: tool.segment(**item[1]), pair_calls))
    assert len(seg_client.batch_calls) == 1
    assert all(
        r.data["status"] == "error" and "sam3 unavailable" in r.data["error"]
        for r in err_results
    )

    # Wrong-length segment_texts response reports an error cleanly.
    seg_client.batch_calls.clear()
    seg_client.mode = "short"
    with tool.batch_text_queries(pair_calls):
        short_res = tool.segment(**pair_calls[0][1])
    assert short_res.data["status"] == "error"
    assert "wrong number of masks" in short_res.data["error"]

    # ToolCancelled propagates immediately and is never cached as a bucket error.
    seg_client.batch_calls.clear()
    seg_client.mode = "cancel"
    with tool.batch_text_queries(pair_calls):
        with pytest.raises(ToolCancelled):
            tool.segment(**pair_calls[0][1])
        seg_client.mode = "ok"
        recovered = tool.segment(**pair_calls[1][1])
    assert recovered.data["found"] is True
    assert len(seg_client.batch_calls) == 2

    # Legacy segmenters without segment_texts work transparently inside batch_text_queries.
    legacy_calls: list[str | None] = []
    legacy = SimpleNamespace(
        segment=lambda image, *, text_prompt=None, point=None, min_score=0.2: (
            legacy_calls.append(text_prompt)
            or Sam3Result(found=True, score=0.8, mask=mask_cup)
        )
    )
    legacy_tool = SegmentTool(
        observations=provider, segmenter=legacy, state=None, render_overlay=False
    )
    with legacy_tool.batch_text_queries(pair_calls):
        for _, args in pair_calls:
            assert legacy_tool.segment(**args).data["found"] is True
    assert legacy_calls == ["cup", "bowl"]


def test_in_memory_store_lazy_capture_compaction_multiview_and_packed_masks():
    store = InMemoryObservationStore(
        cameras=("agentview", "wrist"), keep_rgb_steps=2, keep_png=True
    )
    with pytest.raises(LookupError):
        _ = store.latest_step
    with pytest.raises(LookupError):
        store.get_observation(camera="agentview", step=-1)

    capture_log: list[tuple[str, int]] = []

    def lazy_capture(camera: str, step: int) -> GeometryObservation:
        capture_log.append((camera, step))
        return _pinhole_observation(camera=camera, step=step, shape=(5, 7))

    assert store.record_step(capture=lazy_capture) == 0
    obs0 = store.get_observation(camera="agentview", step=-1)
    assert obs0 is store.get_observation(camera="agentview", step=np.int64(0))
    assert capture_log == [("agentview", 0)]

    others = list(store.additional_observations(obs0))
    assert [o.camera for o in others] == ["wrist"]
    assert capture_log == [("agentview", 0), ("wrist", 0)]

    assert (
        store.record_step(
            {
                "agentview": _pinhole_observation(
                    camera="agentview", step=1, shape=(5, 7)
                )
            }
        )
        == 1
    )
    assert (
        store.record_step(
            {
                "agentview": _pinhole_observation(
                    camera="agentview", step=2, shape=(5, 7)
                ),
                "wrist": _pinhole_observation(camera="wrist", step=2, shape=(5, 7)),
            }
        )
        == 2
    )
    assert store.step_count == 3
    assert store.latest_step == 2
    with pytest.raises(LookupError, match="not captured"):
        store.get_observation(camera="wrist", step=1)

    # Step 0 aged out of keep_rgb_steps=2 while retaining PNG and sparse depth queries.
    step0_after = store.get_observation(camera="agentview", step=0)
    assert step0_after.png_bytes().startswith(b"\x89PNG")
    assert len(step0_after.sample_box(0, 0, 5, 7)) == 35

    # Bit-packed mask round-trip on a non-byte-aligned 5x7 shape integrates with sample_mask.
    mask = np.zeros((5, 7), dtype=bool)
    mask[1:4, 2:6] = True
    mask[4, 6] = True
    mask_id = store.register_mask(step=np.int64(0), camera="agentview", mask=mask)
    stored = store.get_mask(mask_id)
    assert stored is not None
    assert stored.step == 0 and stored.camera == "agentview"
    assert not stored.mask.flags.writeable
    np.testing.assert_array_equal(stored.mask, mask)
    assert len(step0_after.sample_mask(stored.mask)) == int(mask.sum())
    assert store.get_mask("missing") is None

    # Validation checks and episode reset.
    with pytest.raises(ValueError, match="sequence of camera names"):
        InMemoryObservationStore(cameras="wrist")
    with pytest.raises(TypeError, match="callable"):
        store.record_step(capture="not_callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown camera"):
        store.get_observation(camera="side", step=0)
    with pytest.raises(ValueError, match="unknown camera"):
        store.register_mask(step=0, camera="side", mask=mask)
    with pytest.raises(ValueError, match="step"):
        store.get_observation(camera="agentview", step=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mask"):
        store.register_mask(
            step=0, camera="agentview", mask=np.ones((2, 2), dtype=bool)
        )
    with pytest.raises(ValueError, match="observation mismatch"):
        store.record_step(
            {
                "agentview": _pinhole_observation(
                    camera="agentview", step=0, shape=(5, 7)
                )
            }
        )

    # Reset drops steps and masks; stale primary from prior episode yields nothing.
    store.reset()
    assert store.step_count == 0
    assert store.get_mask(mask_id) is None
    store.record_step(
        {
            "agentview": _pinhole_observation(
                camera="agentview", step=0, shape=(5, 7), world_frame_id="new_episode"
            ),
            "wrist": _pinhole_observation(
                camera="wrist", step=0, shape=(5, 7), world_frame_id="new_episode"
            ),
        }
    )
    assert list(store.additional_observations(obs0)) == []


def test_in_memory_store_concurrency_compaction_modes_and_atomicity():
    # Concurrent lazy capture: single-flight per camera and parallel across distinct cameras.
    store = InMemoryObservationStore(
        cameras=("agentview", "wrist"), keep_rgb_steps=None
    )
    entered_both = threading.Barrier(2, timeout=5.0)
    counts = {"agentview": 0, "wrist": 0}
    count_lock = threading.Lock()

    def parallel_capture(camera: str, step: int) -> GeometryObservation:
        with count_lock:
            counts[camera] += 1
        # Both cameras must enter capture concurrently, proving the store lock is not held.
        entered_both.wait()
        return _pinhole_observation(camera=camera, step=step, shape=(4, 4))

    store.record_step(capture=parallel_capture)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(store.get_observation, camera="agentview", step=0),
            pool.submit(store.get_observation, camera="agentview", step=0),
            pool.submit(store.get_observation, camera="wrist", step=0),
            pool.submit(store.get_observation, camera="wrist", step=0),
        ]
        results = [f.result() for f in futs]
    assert counts == {"agentview": 1, "wrist": 1}
    assert results[0] is results[1]
    assert results[2] is results[3]

    # keep_png=False releases RGB+PNG on aged steps while preserving depth back-projection.
    drop_store = InMemoryObservationStore(
        cameras=None, keep_rgb_steps=1, keep_png=False
    )
    drop_store.record_step(
        {
            "cam0": _pinhole_observation(camera="cam0", step=0, shape=(4, 4)),
            "cam1": _pinhole_observation(camera="cam1", step=0, shape=(4, 4)),
        }
    )
    drop_store.record_step(
        {"cam0": _pinhole_observation(camera="cam0", step=1, shape=(4, 4))}
    )
    aged = drop_store.get_observation(camera="cam0", step=0)
    with pytest.raises(RuntimeError, match="released"):
        aged.png_bytes()
    assert len(aged.sample_box(0, 0, 4, 4)) == 16
    assert [o.camera for o in drop_store.additional_observations(aged)] == ["cam1"]

    # Atomicity: if compacting step 0 fails, step 1 is not committed and step 0 stays intact.
    atomic_store = InMemoryObservationStore(keep_rgb_steps=1, keep_png=True)
    released_obs = _pinhole_observation(
        camera="cam0", step=0, shape=(4, 4)
    ).compact_rgb(keep_png=False)
    atomic_store.record_step(
        {"cam0": released_obs},
        capture=lambda cam, step: _pinhole_observation(
            camera=cam, step=step, shape=(4, 4)
        ),
    )
    with pytest.raises(RuntimeError, match="already released"):
        atomic_store.record_step(
            {"cam0": _pinhole_observation(camera="cam0", step=1, shape=(4, 4))}
        )
    assert atomic_store.step_count == 1
    # Step 0's lazy capture callback was preserved despite the failed record_step.
    assert atomic_store.get_observation(camera="cam1", step=0).camera == "cam1"


def test_in_memory_store_wakes_waiters_when_post_capture_compaction_fails():
    store = InMemoryObservationStore(
        cameras=("agentview",), keep_rgb_steps=1, keep_png=True
    )
    entered = threading.Event()
    proceed = threading.Event()

    def failing_compact_capture(camera: str, step: int) -> GeometryObservation:
        entered.set()
        assert proceed.wait(timeout=5.0)
        return _pinhole_observation(camera=camera, step=step, shape=(4, 4)).compact_rgb(
            keep_png=False
        )

    store.record_step(capture=failing_compact_capture)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(store.get_observation, camera="agentview", step=0)
        assert entered.wait(timeout=5.0)
        second = pool.submit(store.get_observation, camera="agentview", step=0)
        # Age step 0 out of keep_rgb_steps=1 while capture is in flight.
        store.record_step(
            {
                "agentview": _pinhole_observation(
                    camera="agentview", step=1, shape=(4, 4)
                )
            }
        )
        proceed.set()
        with pytest.raises(RuntimeError, match="already released"):
            first.result(timeout=5.0)
        # Waiter must wake up cleanly rather than deadlocking forever.
        with pytest.raises(LookupError, match="not captured"):
            second.result(timeout=5.0)


def test_additional_observations_never_leaks_across_episode_reset():
    store = InMemoryObservationStore(cameras=("agentview", "wrist", "side"))
    ep1_primary = _pinhole_observation(
        camera="agentview", step=0, shape=(4, 4), world_frame_id="ep1"
    )
    store.record_step(
        {
            "agentview": ep1_primary,
            "wrist": _pinhole_observation(
                camera="wrist", step=0, shape=(4, 4), world_frame_id="ep1"
            ),
            "side": _pinhole_observation(
                camera="side", step=0, shape=(4, 4), world_frame_id="ep1"
            ),
        }
    )

    # Case 1: mid-iteration reset + new episode stops instead of yielding ep2 views.
    it = store.additional_observations(ep1_primary)
    first_other = next(it)
    assert first_other.world_frame_id == "ep1"
    store.reset()
    ep2_captures: list[str] = []
    store.record_step(
        capture=lambda cam, step: (
            ep2_captures.append(cam)
            or _pinhole_observation(
                camera=cam, step=step, shape=(4, 4), world_frame_id="ep2"
            )
        )
    )
    assert list(it) == []
    assert ep2_captures == []

    # Case 2: stale ep1 primary against a lazy new episode yields nothing and never captures.
    assert list(store.additional_observations(ep1_primary)) == []
    assert ep2_captures == []

    # Case 3: stale ep1 primary when new episode omitted primary.camera yields nothing.
    store.reset()
    store.record_step(
        {
            "wrist": _pinhole_observation(
                camera="wrist", step=0, shape=(4, 4), world_frame_id="ep3"
            )
        }
    )
    assert list(store.additional_observations(ep1_primary)) == []


def test_batch_text_queries_overlapping_nested_scopes_and_non_runtime_bugs():
    obs = _pinhole_observation(camera="overhead", step=0, shape=(6, 8))
    provider = SimpleNamespace(get_observation=lambda **_: obs)
    mask = np.zeros((6, 8), dtype=bool)
    mask[1:5, 1:5] = True

    class _CountingBatchSegmenter:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.batch_calls: list[list[str]] = []
            self.single_calls: list[str | None] = []
            self.raise_type_error = False

        def segment(
            self,
            image: bytes,
            *,
            text_prompt: str | None = None,
            point: list[int] | None = None,
            min_score: float = 0.2,
        ) -> Sam3Result:
            with self._lock:
                self.single_calls.append(text_prompt)
            return Sam3Result(found=True, score=0.9, mask=mask)

        def segment_texts(
            self,
            image: bytes,
            prompts: list[str],
            *,
            min_score: float = 0.2,
        ) -> list[Sam3Result]:
            with self._lock:
                self.batch_calls.append(list(prompts))
            if self.raise_type_error:
                raise TypeError("internal programming bug")
            return [Sam3Result(found=True, score=0.9, mask=mask) for _ in prompts]

    seg = _CountingBatchSegmenter()
    tool = SegmentTool(
        observations=provider, segmenter=seg, state=None, render_overlay=False
    )

    # Overlapping concurrent scopes exiting out of LIFO order must not clobber each other.
    scope_a = [
        ("segment", {"camera": "overhead", "prompt": "a1"}),
        ("segment", {"camera": "overhead", "prompt": "a2"}),
    ]
    scope_b = [
        ("segment", {"camera": "overhead", "prompt": "b1"}),
        ("segment", {"camera": "overhead", "prompt": "b2"}),
    ]
    ctx_a = tool.batch_text_queries(scope_a)
    ctx_b = tool.batch_text_queries(scope_b)
    ctx_a.__enter__()
    ctx_b.__enter__()
    # Exit A before B (non-LIFO), while also testing an empty inner scope over B.
    assert tool.segment(**scope_a[0][1]).data["found"] is True
    ctx_a.__exit__(None, None, None)
    with tool.batch_text_queries([("segment", {"camera": "overhead", "prompt": "x"})]):
        assert tool.segment(**scope_b[0][1]).data["found"] is True
        assert tool.segment(**scope_b[1][1]).data["found"] is True
    ctx_b.__exit__(None, None, None)
    assert seg.batch_calls == [["a1", "a2"], ["b1", "b2"]]
    assert seg.single_calls == []

    # Non-runtime programming bugs (TypeError) propagate directly instead of returning error payloads.
    seg.batch_calls.clear()
    seg.raise_type_error = True
    with tool.batch_text_queries(scope_a):
        with pytest.raises(TypeError, match="internal programming bug"):
            tool.segment(**scope_a[0][1])
        seg.raise_type_error = False
        recovered = tool.segment(**scope_a[1][1])
    assert recovered.data["found"] is True
    assert seg.batch_calls == [["a1", "a2"], ["a1", "a2"]]


def test_pr1b_import_purity_no_heavy_deps_in_core() -> None:
    """Importing rpent.tools.perception and rpent.tools.robot must not pull scipy/pydantic_ai/torch."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import rpent.tools.perception\n"
        "import rpent.tools.robot\n"
        "forbidden = {'scipy', 'pydantic_ai', 'torch', 'mujoco'}\n"
        "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_disk_snapshot_store_f9_rollback_eviction_world_xyz_and_reset(tmp_path) -> None:
    """DiskSnapshotStore rolls back on save() returning None, restores evicted world_xyz/PNG, and resets."""
    from rpent.tools.robot import (
        CalibratedFrame,
        DiskSnapshotStore,
        RobotSnapshot,
        SnapshotStore,
    )

    with pytest.raises(ValueError, match="valid non-empty PNG"):
        CalibratedFrame.from_png(
            camera="head",
            step=0,
            world_frame_id="world",
            png_bytes=b"not-a-png",
            require_3d=False,
        )

    # F9: failed required artifact save rolls back the step cleanly.
    env_state_f9 = EnvState(tmp_path / "f9")
    store_f9 = DiskSnapshotStore(env_state_f9, cameras=("head",))
    assert isinstance(store_f9, SnapshotStore)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    world = np.ones((4, 4, 3), dtype=np.float64) * 0.5
    valid_mask = np.ones((4, 4), dtype=bool)
    valid_mask[0, 0] = False
    frame_masked = CalibratedFrame(
        camera="head",
        step=0,
        world_frame_id="world",
        rgb=rgb,
        world_xyz=world,
        valid_mask=valid_mask,
    )
    real_save = env_state_f9.save

    for failing_suffix in (".png", "_world_xyz.npy", "_valid_mask.npz"):

        def _fail_save(
            name: str,
            data: object,
            *,
            step: int | None = None,
            _suffix: str = failing_suffix,
        ):
            if name.endswith(_suffix):
                return None
            return real_save(name, data, step=step)

        env_state_f9.save = _fail_save  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match=failing_suffix):
            store_f9.record(
                RobotSnapshot(step=0, proprio={}, frames={"head": frame_masked})
            )
        assert store_f9.latest_step_index() is None
        assert env_state_f9.latest_record() is None

    # Eviction + reload preserves world_xyz without intrinsics and keep_png=False.
    env_state = EnvState(tmp_path / "evict")
    store = DiskSnapshotStore(
        env_state,
        cameras=("head",),
        keep_rgb_steps=1,
        max_cached_steps=1,
        keep_png=False,
    )
    depth = np.ones((4, 4), dtype=np.float32)
    for step_i in range(3):
        frame = CalibratedFrame(
            camera="head",
            step=step_i,
            world_frame_id="world",
            rgb=rgb,
            world_xyz=world + step_i,
            depth_m=depth,
        )
        store.record(
            RobotSnapshot(step=0, proprio={"i": step_i}, frames={"head": frame})
        )
    snap0 = store.get_snapshot(0)
    assert snap0.frames["head"].png_bytes().startswith(b"\x89PNG")
    pts, valid = snap0.frames["head"].sample_pixels([1], [1])
    assert bool(valid[0]) is True and np.allclose(pts[0], [0.5, 0.5, 0.5])

    store.reset()
    assert (
        store.record(
            RobotSnapshot(
                step=0,
                proprio={},
                frames={
                    "head": CalibratedFrame(
                        camera="head",
                        step=0,
                        world_frame_id="world",
                        rgb=rgb,
                        world_xyz=world,
                    )
                },
            )
        )
        == 0
    )


def test_snapshot_store_lazy_capture_observation_provider_and_rgb_only_segment(
    tmp_path,
) -> None:
    """SnapshotStore lazy_capture, ObservationToolProvider, BatchScopeProvider SAM3 coalescing, and RGB-only segment."""
    from rpent.tools import Toolkit
    from rpent.tools.perception import PerceptionToolProvider
    from rpent.tools.robot import (
        CalibratedFrame,
        DiskSnapshotStore,
        ObservationToolProvider,
        RobotSnapshot,
        SnapshotStore,
    )

    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    renders: list[tuple[str, int]] = []

    def _lazy_render(camera: str, step: int) -> CalibratedFrame:
        renders.append((camera, step))
        return CalibratedFrame(
            camera=camera,
            step=step,
            world_frame_id="world",
            rgb=rgb,
            require_3d=False,
            is_primary=(camera == "head"),
        )

    mem_store = InMemoryObservationStore(cameras=("head", "wrist"))
    assert isinstance(mem_store, SnapshotStore)
    assert (
        mem_store.record(
            RobotSnapshot(
                step=0, proprio={"q": 1}, frames={}, success=True, terminated=False
            ),
            lazy_capture=_lazy_render,
        )
        == 0
    )
    assert renders == []
    head_obs = mem_store.get_observation(camera="head", step=-1)
    assert head_obs.has_3d is False and renders == [("head", 0)]

    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    mid = mem_store.register_mask(step=0, camera="head", mask=mask)
    stored = mem_store.get_mask(mid)
    assert stored is not None and stored.camera == "head" and stored.step == 0

    disk_store = DiskSnapshotStore(EnvState(tmp_path / "disk_lazy"), cameras=("head",))
    with pytest.raises(NotImplementedError, match="lazy_capture"):
        disk_store.record(
            RobotSnapshot(step=0, proprio={}, frames={}), lazy_capture=_lazy_render
        )

    # ObservationToolProvider isolates oracle success from model-facing payloads.
    obs_provider = ObservationToolProvider(mem_store)
    init = obs_provider.initial_observation()
    assert init is not None and "success" not in init.data
    status = obs_provider.episode_status()
    assert status is not None and status["success"] is True

    # PerceptionToolProvider coalesces SAM3 batch queries via Toolkit.execute_readonly_batch()
    # and handles RGB-only frames (has_3d=False) without raising ValueError.
    class _BatchSam3:
        def __init__(self) -> None:
            self.batch_calls: list[list[str]] = []

        def segment(self, image: bytes, *, text_prompt=None, point=None, min_score=0.2):
            del image, text_prompt, point, min_score
            return SimpleNamespace(
                found=True, mask=mask, score=0.9, box=[2, 2, 6, 6], reason=None
            )

        def segment_texts(
            self, image: bytes, text_prompts: list[str], *, min_score: float = 0.2
        ):
            del image, min_score
            self.batch_calls.append(list(text_prompts))
            return [
                SimpleNamespace(
                    found=True, mask=mask, score=0.9, box=[2, 2, 6, 6], reason=None
                )
                for _ in text_prompts
            ]

    sam3 = _BatchSam3()
    tk = Toolkit(memory=None, include_common_tools=False)
    tk.mount(obs_provider)
    tk.mount(PerceptionToolProvider(mem_store, segmenter=sam3, state=None))
    batched = tk.execute_readonly_batch(
        [
            ("segment", {"camera": "head", "prompt": "cup", "step": 0}),
            ("segment", {"camera": "head", "prompt": "plate", "step": 0}),
        ]
    )
    assert sam3.batch_calls == [["cup", "plate"]]
    for res in batched:
        assert not res.is_error
        assert res.data["found"] is True
        assert res.data["world_xyz"] is None
        assert res.data["definition"] == "visible_mask_2d_only"
    tk.stop_calls()

    # A failing BatchScopeProvider returns structured ToolResult errors instead of crashing.
    from contextlib import contextmanager

    from rpent.tools import BaseToolProvider, ToolResult, tool

    class _BrokenBatchProvider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("broken_batch")
            self.seen_args: list[dict[str, object]] = []

        @contextmanager
        def readonly_batch_scope(self, calls):
            self.seen_args.extend(dict(args) for _, args in calls)
            raise RuntimeError("scope init exploded")
            yield  # pragma: no cover

        @tool(
            readonly=True,
            lock_group="robot",
            observation_mode="none",
            parallel_batchable=True,
        )
        def probe(self, step: int = -1) -> ToolResult:
            return ToolResult(data={"step": step})

    broken = _BrokenBatchProvider()
    tk_broken = Toolkit(memory=None, include_common_tools=False)
    tk_broken.mount(broken)
    out = tk_broken.execute_readonly_batch([("probe", {})])
    assert broken.seen_args == [{"step": -1}]
    assert out[0].is_error and "scope init exploded" in out[0].data["error"]
    tk_broken.stop_calls()


def test_disk_snapshot_store_additional_observations_reset_isolation_and_reserved_extras(
    tmp_path,
) -> None:
    """F9 & F15: DiskSnapshotStore pins step metadata across reset() and protects reserved keys."""
    from rpent.session import EnvState
    from rpent.tools.robot import DiskSnapshotStore, RobotSnapshot

    env_state = EnvState(tmp_path / "disk_reset")
    store = DiskSnapshotStore(env_state, cameras=("cam0", "cam1"))
    f0 = _pinhole_observation(camera="cam0", step=0, shape=(4, 4), world_frame_id="ep1")
    f1 = _pinhole_observation(camera="cam1", step=0, shape=(4, 4), world_frame_id="ep1")
    store.record(
        RobotSnapshot(
            step=0,
            proprio={"q": 1.0, "success": True},
            frames={"cam0": f0, "cam1": f1},
            terminated=False,
            truncated=False,
            success=True,
            extras={"terminated": True, "truncated": True, "note": "ok"},
        )
    )
    # Reserved keys in extras must never overwrite snapshot.terminated/truncated in EnvState.
    latest_blob = env_state.latest_record().to_blob()
    assert latest_blob["terminated"] is False
    assert latest_blob["truncated"] is False
    assert latest_blob["state"]["terminated"] is False
    assert latest_blob["state"]["truncated"] is False
    assert "success" not in latest_blob["state"]
    assert latest_blob["state"]["note"] == "ok"

    primary_ep1 = store.get_observation(camera="cam0", step=0)
    it = store.additional_observations(primary_ep1)
    # Reset and record a new episode before advancing iterator: must yield nothing (no cross-episode leak).
    store.reset()
    f0_new = _pinhole_observation(
        camera="cam0", step=0, shape=(4, 4), world_frame_id="ep2"
    )
    f1_new = _pinhole_observation(
        camera="cam1", step=0, shape=(4, 4), world_frame_id="ep2"
    )
    store.record(
        RobotSnapshot(step=0, proprio={}, frames={"cam0": f0_new, "cam1": f1_new})
    )
    assert list(it) == []


def test_perception_missing_box_disk_store_depth_world_and_manifest_rollback(
    tmp_path, monkeypatch
) -> None:
    """Segmenter omitting box, DiskSnapshotStore depth/custom-world reload, and manifest rollback."""
    from rpent.session import EnvState
    from rpent.tools.perception import PerceptionToolProvider
    from rpent.tools.robot import CalibratedFrame, DiskSnapshotStore, RobotSnapshot

    rgb = np.full((4, 4, 3), 80, dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)

    class _NoBoxSegmenter:
        def segment(self, image: bytes, *, text_prompt=None, point=None, min_score=0.2):
            del image, text_prompt, point, min_score
            return SimpleNamespace(found=True, mask=mask, score=0.85, reason=None)

    # M4: Segmenter result without .box attribute must succeed on both 3D and 2D frames.
    f3d = _pinhole_observation(camera="cam", step=0, shape=(4, 4))
    f2d = CalibratedFrame(
        camera="cam",
        step=0,
        world_frame_id="world",
        rgb=rgb,
        depth_m=np.full((4, 4), 1.25, dtype=np.float32),
        require_3d=False,
    )
    for frame in (f3d, f2d):
        obs_provider = SimpleNamespace(get_observation=lambda f=frame, **_: f)
        pp = PerceptionToolProvider(
            obs_provider, segmenter=_NoBoxSegmenter(), render_overlay=False
        )
        res = pp.segment(camera="cam", prompt="target")
        assert not res.is_error
        assert res.data["found"] is True
        assert res.data["box"] is None

    # m2: DiskSnapshotStore preserves depth_m (and optical_depth) on world_xyz-backed and 2D frames,
    # and preserves explicit custom world_xyz alongside pinhole calibration across disk reload.
    store = DiskSnapshotStore(
        EnvState(tmp_path / "disk_roundtrip"),
        cameras=("cam",),
        keep_rgb_steps=1,
        max_cached_steps=1,
        keep_png=False,
    )
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    world_only = np.full((4, 4, 3), 0.75, dtype=np.float64)
    f_world_depth = CalibratedFrame(
        camera="cam",
        step=0,
        world_frame_id="w",
        rgb=rgb,
        world_xyz=world_only,
        depth_m=depth,
    )
    custom_world = np.full((4, 4, 3), 42.0, dtype=np.float64)
    f_custom = CalibratedFrame(
        camera="cam",
        step=0,
        world_frame_id="w",
        rgb=rgb,
        world_xyz=custom_world,
        depth_m=depth,
        intrinsics=np.array([[10.0, 0.0, 2.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]]),
        camera_to_world=np.eye(4),
    )
    s0 = store.record(RobotSnapshot(step=0, proprio={}, frames={"cam": f_world_depth}))
    s1 = store.record(RobotSnapshot(step=1, proprio={}, frames={"cam": f2d}))
    s2 = store.record(RobotSnapshot(step=2, proprio={}, frames={"cam": f_custom}))
    # Evict s2 as well.
    store.record(RobotSnapshot(step=3, proprio={}, frames={"cam": f3d}))

    r0 = store.get_observation(camera="cam", step=s0)
    assert r0.depth_m is not None and np.allclose(r0.depth_m, depth)
    assert r0.optical_depth() is not None and np.allclose(r0.optical_depth(), depth)
    assert np.allclose(r0.world_xyz, world_only)

    r1 = store.get_observation(camera="cam", step=s1)
    assert r1.has_3d is False
    assert r1.depth_m is not None and np.allclose(r1.depth_m, f2d.depth_m)

    r2 = store.get_observation(camera="cam", step=s2)
    assert np.allclose(r2.world_xyz, custom_world)
    assert r2.depth_m is not None and np.allclose(r2.depth_m, depth)

    # m3: Manifest write failure rolls back EnvState so DiskSnapshotStore & segment(step=-1) stay in sync.
    env_sync = EnvState(tmp_path / "disk_sync")
    sync_store = DiskSnapshotStore(env_sync, cameras=("cam",))
    sync_store.record(RobotSnapshot(step=0, proprio={}, frames={"cam": f3d}))

    def _boom_manifest() -> None:
        raise OSError("simulated ENOSPC")

    monkeypatch.setattr(env_sync, "_write_manifest", _boom_manifest)
    with pytest.raises(RuntimeError, match="simulated ENOSPC"):
        sync_store.record(RobotSnapshot(step=1, proprio={}, frames={"cam": f3d}))

    assert env_sync.latest_step == 0
    assert sync_store.latest_step_index() == 0
    monkeypatch.undo()
    pp_sync = PerceptionToolProvider(
        sync_store, segmenter=_NoBoxSegmenter(), state=env_sync, render_overlay=False
    )
    seg_res = pp_sync.segment(camera="cam", prompt="cup", step=-1)
    assert not seg_res.is_error and seg_res.data["step"] == 0


def _ramp_world_frame(
    camera: str, step: int, *, size: int = 8, x_offset: float = 0.0
) -> GeometryObservation:
    rows, cols = np.indices((size, size), dtype=np.float64)
    world = np.stack([0.1 * cols + x_offset, 0.1 * rows, 0.05 * (rows + 1)], axis=-1)
    return GeometryObservation(
        camera=camera,
        step=step,
        world_frame_id="table_world",
        rgb=np.full((size, size, 3), 120, dtype=np.uint8),
        world_xyz=world,
        up_direction=np.array([0.0, 0.0, 1.0]),
    )


def _fake_segmenter(
    mask_a: np.ndarray, mask_b: np.ndarray | None = None
) -> SimpleNamespace:
    def _seg(image: bytes, *, text_prompt=None, point=None, min_score=0.2):
        del image, point, min_score
        if text_prompt == "missing":
            return Sam3Result(found=False, score=0.0, mask=None, reason="not_found")
        chosen = mask_b if (mask_b is not None and text_prompt == "plate") else mask_a
        return Sam3Result(found=True, score=0.92, mask=chosen)

    return SimpleNamespace(
        segment=_seg,
        segment_texts=lambda image, prompts, *, min_score=0.2: [
            _seg(image, text_prompt=p, min_score=min_score) for p in prompts
        ],
    )


def test_perception_mask_id_roundtrip_filtering_and_disk_eviction(tmp_path) -> None:
    """segment registers mask_id on SnapshotStore; back_project resolves, filters, and survives disk eviction."""
    from rpent.tools import Toolkit
    from rpent.tools.perception import PerceptionToolProvider
    from rpent.tools.robot import DiskSnapshotStore, RobotSnapshot

    mask_a = np.zeros((8, 8), dtype=bool)
    mask_a[2:6, 2:6] = True  # 16 pixels, Z in {0.15, 0.20, 0.25, 0.30}
    mask_b = np.zeros((8, 8), dtype=bool)
    mask_b[0:4, 0:4] = True
    seg_client = _fake_segmenter(mask_a, mask_b)

    mem_store = InMemoryObservationStore(cameras=("head", "wrist"))
    mem_store.record(
        RobotSnapshot(step=0, proprio={}, frames={}),
        lazy_capture=lambda cam, step: _ramp_world_frame(cam, step),
    )
    provider = PerceptionToolProvider(
        mem_store, segmenter=seg_client, state=None, render_overlay=False
    )
    tk = Toolkit(memory=None, include_common_tools=False)
    tk.mount(provider)
    try:
        seg0 = tk.execute_tool(
            "segment", {"camera": "head", "step": 0, "prompt": "cup"}
        )
        mid0 = seg0.data["mask_id"]
        assert (
            not seg0.is_error and isinstance(mid0, str) and mid0.startswith("m_0_head_")
        )

        batched = tk.execute_readonly_batch(
            [
                ("segment", {"camera": "head", "step": 0, "prompt": "cup"}),
                ("segment", {"camera": "head", "step": 0, "prompt": "plate"}),
            ]
        )
        assert (
            batched[0].data["mask_id"]
            and batched[0].data["mask_id"] != batched[1].data["mask_id"]
        )

        bp0 = tk.execute_tool(
            "back_project",
            {"camera": "head", "step": 0, "selection": {"mask_id": mid0}},
        ).data
        assert bp0["status"] == "sampled" and bp0["mask_id"] == mid0
        assert bp0["n_mask_pixels"] == bp0["n_valid"] == 16
        assert bp0["selection_image_shape"] == [8, 8]
        np.testing.assert_allclose(
            bp0["visible_bounds_xyz"], [[0.2, 0.2, 0.15], [0.5, 0.5, 0.30]]
        )

        bp_shape = tk.execute_tool(
            "back_project",
            {
                "camera": "head",
                "step": 0,
                "selection": {"mask_id": mid0, "image_shape": [4, 4]},
            },
        ).data
        assert bp_shape["status"] == "sampled" and bp_shape[
            "selection_image_shape"
        ] == [4, 4]

        bp_partial = tk.execute_tool(
            "back_project",
            {
                "camera": "head",
                "step": 0,
                "selection": {"mask_id": mid0, "height_m": [0.24, 0.31]},
            },
        ).data
        assert (
            bp_partial["status"] == "sampled"
            and bp_partial["n_valid"] == bp_partial["n_height_filtered"] == 8
        )

        # Both mask_id and box_rc report the same empty-height reason.
        for sel, expected_filtered in (
            ({"mask_id": mid0, "height_m": [0.9, 1.0]}, 16),
            (
                {"image_shape": [8, 8], "box_rc": [2, 2, 6, 6], "height_m": [0.9, 1.0]},
                16,
            ),
        ):
            empty = tk.execute_tool(
                "back_project", {"camera": "head", "step": 0, "selection": sel}
            ).data
            assert empty["status"] == "need_observation"
            assert empty["reason"] == "no_selected_points_in_height_interval"
            assert empty["n_height_filtered"] == expected_filtered

        miss = tk.execute_tool(
            "segment", {"camera": "head", "step": 0, "prompt": "missing"}
        ).data
        assert miss["found"] is False and miss["mask_id"] is None
    finally:
        tk.close()

    # Internal segment_observation() defaults register_in_store=False.
    obs0 = mem_store.get_observation(camera="head", step=0)
    internal = provider.segment_observation(
        obs0, obs0.png_bytes(), tag="geo", prompt="cup"
    ).data
    assert internal["found"] is True and internal["mask_id"] is None

    # DiskSnapshotStore resolves mask_id even after LRU cache eviction to disk.
    env_state = EnvState(tmp_path / "disk_masks")
    disk_store = DiskSnapshotStore(
        env_state,
        cameras=("head",),
        keep_rgb_steps=1,
        max_cached_steps=1,
        keep_png=False,
    )
    disk_store.record(
        RobotSnapshot(step=0, proprio={}, frames={"head": _ramp_world_frame("head", 0)})
    )
    disk_mid = (
        PerceptionToolProvider(
            disk_store, segmenter=seg_client, state=env_state, render_overlay=False
        )
        .segment(camera="head", step=0, prompt="cup")
        .data["mask_id"]
    )
    for step_i in (1, 2):
        disk_store.record(
            RobotSnapshot(
                step=step_i,
                proprio={},
                frames={"head": _ramp_world_frame("head", step_i, x_offset=1.0)},
            )
        )
    disk_bp = back_project(
        camera="head", step=0, selection={"mask_id": disk_mid}, observations=disk_store
    ).data
    assert (
        disk_bp["status"] == "sampled"
        and disk_bp["mask_id"] == disk_mid
        and disk_bp["n_valid"] == 16
    )


def test_perception_mask_id_guards_early_step_check_and_no_leak(tmp_path) -> None:
    """Stale/mismatched mask_id fails fast without lazy capture, rejects bad selections, and never leaks masks."""
    from rpent.tools import Toolkit
    from rpent.tools.perception import (
        ImageSelection,
        PerceptionToolProvider,
        measure_selection,
    )
    from rpent.tools.robot import DiskSnapshotStore, RobotSnapshot

    mask = np.ones((8, 8), dtype=bool)
    store = InMemoryObservationStore(cameras=("head", "wrist"))
    store.record(
        RobotSnapshot(step=0, proprio={}, frames={"head": _ramp_world_frame("head", 0)})
    )
    mid0 = store.register_mask(step=0, camera="head", mask=mask)

    lazy_calls: list[tuple[str, int]] = []
    store.record(
        RobotSnapshot(step=1, proprio={}, frames={}),
        lazy_capture=lambda cam, step: (
            lazy_calls.append((cam, step)) or _ramp_world_frame(cam, step)
        ),
    )
    stale1 = back_project(
        camera="head", step=-1, selection={"mask_id": mid0}, observations=store
    ).data
    assert (
        stale1["status"] == "error"
        and "belongs to step 0, not step 1" in stale1["error"]
    )
    assert lazy_calls == []
    assert (
        back_project(
            camera="head", step=0, selection={"mask_id": mid0}, observations=store
        ).data["status"]
        == "sampled"
    )

    # Newer step omitting "head" still reports step mismatch instead of missing camera.
    store.record(
        RobotSnapshot(
            step=2, proprio={}, frames={"wrist": _ramp_world_frame("wrist", 2)}
        )
    )
    stale2 = back_project(
        camera="head", step=-1, selection={"mask_id": mid0}, observations=store
    ).data
    assert (
        stale2["status"] == "error"
        and "belongs to step 0, not step 2" in stale2["error"]
    )

    wrong_cam = back_project(
        camera="wrist", step=0, selection={"mask_id": mid0}, observations=store
    ).data
    assert wrong_cam["status"] == "error" and "belongs to camera" in wrong_cam["error"]
    unknown = back_project(
        camera="head", step=0, selection={"mask_id": "m_999_head_1"}, observations=store
    ).data
    assert unknown["status"] == "error" and "Unknown mask_id" in unknown["error"]

    # Non-MaskStore provider omits mask_id from tool schemas/docstrings, leaves mask_id=None, and errors on direct calls.
    obs0 = store.get_observation(camera="head", step=0)
    plain = SimpleNamespace(get_observation=lambda **_: obs0)
    plain_provider = PerceptionToolProvider(
        plain, segmenter=_fake_segmenter(mask), render_overlay=False
    )
    plain_tools = {t.name: t for t in plain_provider.tools()}
    bp_schema = plain_tools["back_project"].spec.input_schema
    sel_defs = bp_schema.get("$defs", {})
    sel_schema = (
        next(iter(sel_defs.values()))
        if sel_defs
        else bp_schema["properties"]["selection"]
    )
    assert "mask_id" not in sel_schema["properties"]
    assert "image_shape" in sel_schema.get("required", ())
    assert "mask_id" not in plain_tools["back_project"].spec.description
    assert "mask_id" not in plain_tools["segment"].spec.description
    plain_tk = Toolkit(memory=None, include_common_tools=False)
    plain_tk.mount(plain_provider)
    try:
        assert plain_tk.execute_tool(
            "back_project",
            {"camera": "head", "step": 0, "selection": {"mask_id": mid0}},
        ).is_error
        ok_bp = plain_tk.execute_tool(
            "back_project",
            {
                "camera": "head",
                "step": 0,
                "selection": {"image_shape": [8, 8], "points_rc": [[1, 1]]},
            },
        )
        assert not ok_bp.is_error and ok_bp.data["status"] == "sampled"
    finally:
        plain_tk.close()
    plain_seg = plain_provider.segment(camera="head", step=0, prompt="cup").data
    assert plain_seg["found"] is True and plain_seg["mask_id"] is None
    plain_bp = back_project(
        camera="head", step=0, selection={"mask_id": mid0}, observations=plain
    ).data
    assert plain_bp["status"] == "error" and "not supported" in plain_bp["error"]

    # Monotonic mask_ids across reset() prevent stale cross-episode collisions in both stores.
    for store_obj in (
        InMemoryObservationStore(cameras=("head",)),
        DiskSnapshotStore(EnvState(tmp_path / "reset_mono"), cameras=("head",)),
    ):
        store_obj.record(RobotSnapshot(step=0, proprio={}, frames={"head": obs0}))
        first_id = store_obj.register_mask(step=0, camera="head", mask=mask)
        store_obj.reset()
        store_obj.record(RobotSnapshot(step=0, proprio={}, frames={"head": obs0}))
        second_id = store_obj.register_mask(step=0, camera="head", mask=mask)
        assert second_id != first_id
        assert store_obj.get_mask(first_id) is None
        assert store_obj.get_mask(second_id) is not None

    # Invalid ImageSelection combinations fail pre-handler; direct helper guards hold.
    tk = Toolkit(memory=None, include_common_tools=False)
    tk.mount(PerceptionToolProvider(store, render_overlay=False))
    try:
        for bad_sel in (
            {"mask_id": mid0, "points_rc": [[1, 1]], "image_shape": [8, 8]},
            {"mask_id": mid0, "box_rc": [0, 0, 4, 4], "image_shape": [8, 8]},
            {"points_rc": [[1, 1]]},
            {"box_rc": [0, 0, 4, 4]},
            {"mask_id": "   "},
        ):
            assert tk.execute_tool(
                "back_project", {"camera": "head", "step": 0, "selection": bad_sel}
            ).is_error
    finally:
        tk.close()

    sel_mask = ImageSelection(mask_id=mid0)
    with pytest.raises(ValueError, match="native"):
        sel_mask.native(obs0)
    with pytest.raises(ValueError, match="resolved boolean mask"):
        measure_selection(obs0, sel_mask)
    with pytest.raises(ValueError, match="selection.mask_id"):
        measure_selection(
            obs0, ImageSelection(image_shape=[8, 8], points_rc=[[0, 0]]), mask=mask
        )

    # Failed artifact persistence does not leak an orphaned mask into the store.
    env_fail = EnvState(tmp_path / "no_leak")
    with env_fail.record_step(state={}):
        pass
    env_fail.save = lambda *args, **kwargs: None  # type: ignore[method-assign]
    leak_store = InMemoryObservationStore(cameras=("head",))
    leak_store.record(RobotSnapshot(step=0, proprio={}, frames={"head": obs0}))
    err = (
        PerceptionToolProvider(
            leak_store,
            segmenter=_fake_segmenter(mask),
            state=env_fail,
            render_overlay=False,
        )
        .segment(camera="head", step=0, prompt="cup")
        .data
    )
    assert err["status"] == "error" and leak_store.get_mask("m_0_head_1") is None


def test_perception_standalone_mask_store_multires_and_long_camera() -> None:
    """Standalone MaskStore + multi-resolution provider works both ways, and 128-char cameras pass."""
    from rpent.tools.perception import PerceptionToolProvider
    from rpent.tools.robot import MaskStore, RobotSnapshot, StoredMask

    f_hi, f_lo = (
        _ramp_world_frame("cam", 0, size=8),
        _ramp_world_frame("cam", 0, size=4),
    )

    class _MultiResMaskStore:
        def __init__(self) -> None:
            self._masks: dict[str, StoredMask] = {}

        def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
            del camera, step
            return f_hi

        def get_observation_at_shape(
            self, *, camera: str, step: int, image_shape: list[int]
        ) -> GeometryObservation:
            del camera, step
            return f_lo if tuple(image_shape) == (4, 4) else f_hi

        def register_mask(self, *, step: int, camera: str, mask: np.ndarray) -> str:
            mid = f"mr_{step}_{camera}_{len(self._masks) + 1}"
            self._masks[mid] = StoredMask(step=step, camera=camera, mask=mask.copy())
            return mid

        def get_mask(self, mask_id: str) -> StoredMask | None:
            return self._masks.get(mask_id)

    mr = _MultiResMaskStore()
    assert isinstance(mr, MaskStore)
    mr_pp = PerceptionToolProvider(
        mr,
        segmenter=SimpleNamespace(
            segment=lambda image, **_: Sam3Result(
                found=True,
                score=0.9,
                mask=np.ones(
                    (4, 4) if image == f_lo.png_bytes() else (8, 8), dtype=bool
                ),
            )
        ),
        render_overlay=False,
    )
    mid_hi = mr_pp.segment(camera="cam", step=0, prompt="cup").data["mask_id"]
    bp_hi = back_project(
        camera="cam",
        step=0,
        selection={"mask_id": mid_hi, "image_shape": [4, 4]},
        observations=mr,
    ).data
    assert bp_hi["status"] == "sampled" and bp_hi["n_valid"] == 64

    mid_lo = mr_pp.segment(camera="cam", step=0, point=[1, 1], image_shape=[4, 4]).data[
        "mask_id"
    ]
    bp_lo = back_project(
        camera="cam", step=0, selection={"mask_id": mid_lo}, observations=mr
    ).data
    assert bp_lo["status"] == "sampled" and bp_lo["n_valid"] == 16

    # Valid 128-char camera name produces a >128-char mask_id accepted by back_project.
    long_cam = "c" * 128
    long_store = InMemoryObservationStore(cameras=(long_cam,))
    long_store.record(
        RobotSnapshot(
            step=0, proprio={}, frames={long_cam: _ramp_world_frame(long_cam, 0)}
        )
    )
    long_mid = (
        PerceptionToolProvider(
            long_store,
            segmenter=_fake_segmenter(np.ones((8, 8), dtype=bool)),
            render_overlay=False,
        )
        .segment(camera=long_cam, step=0, prompt="cup")
        .data["mask_id"]
    )
    assert isinstance(long_mid, str) and len(long_mid) > 128
    assert (
        back_project(
            camera=long_cam,
            step=0,
            selection={"mask_id": long_mid},
            observations=long_store,
        ).data["n_valid"]
        == 64
    )
