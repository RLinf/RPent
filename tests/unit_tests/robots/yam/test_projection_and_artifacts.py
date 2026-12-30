# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.

from types import SimpleNamespace

import numpy as np
import pytest

from robots.yam import projection, tools
from rpent.session import EnvState
from rpent.tools.toolkit import Toolkit


class _FakeDistortion:
    none = "none"
    inverse_brown_conrady = "inverse_brown_conrady"
    brown_conrady = "brown_conrady"
    ftheta = "ftheta"
    kannala_brandt4 = "kannala_brandt4"


class _FakeIntrinsics:
    pass


def _make_fake_realsense(calls: list):
    def deproject(intr, pixel, depth):
        calls.append((tuple(intr.coeffs), tuple(pixel), depth))
        col, row = pixel
        x = (col - intr.ppx) / intr.fx
        y = (row - intr.ppy) / intr.fy
        # Simple deterministic 5-param radial+tangential distortion term for testing.
        k1, k2, p1, p2, k3 = intr.coeffs
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return [xd * depth, yd * depth, depth]

    return SimpleNamespace(
        intrinsics=_FakeIntrinsics,
        distortion=_FakeDistortion,
        rs2_deproject_pixel_to_point=deproject,
    )


def _distorted_meta(height=4, width=5):
    return {
        "name": "top",
        "height": height,
        "width": width,
        "intrinsic_K": [
            [10.0, 0.0, 2.0],
            [0.0, 12.0, 1.5],
            [0.0, 0.0, 1.0],
        ],
        "distortion_model": "inverse_brown_conrady",
        "distortion_coeffs": [0.1, -0.02, 0.005, -0.004, 0.001],
        "cam2world_cv": [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, -1.0, -0.2],
            [0.0, 1.0, 0.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }


@pytest.fixture
def fake_realsense(monkeypatch):
    calls = []
    fake_rs = _make_fake_realsense(calls)
    projection._rays.cache_clear()
    monkeypatch.setattr(projection, "require", lambda group, pkg: fake_rs)
    try:
        yield calls
    finally:
        projection._rays.cache_clear()


def test_distorted_region_and_pixel_projection_match_full_frame(fake_realsense):
    calls = fake_realsense

    depth = np.linspace(0.5, 2.0, 20, dtype=np.float32).reshape(4, 5)
    depth[1, 2] = 0.0
    depth[2, 3] = np.nan
    meta = _distorted_meta(4, 5)

    full = projection.world_from_depth(depth, meta)
    assert len(calls) == 20  # cached via rs2_deproject_pixel_to_point

    patch = projection.world_from_depth_region(depth, meta, 1, 1, 3, 4)
    assert len(calls) == 20  # reused cached distorted rays
    np.testing.assert_allclose(patch, full[1:3, 1:4], equal_nan=True)

    # Confirm 5-parameter distortion actually changed the output vs zero distortion.
    meta_zero = {**meta, "distortion_model": "none", "distortion_coeffs": [0.0] * 5}
    full_zero = projection.world_from_depth(depth, meta_zero)
    assert not np.allclose(full[3, 4], full_zero[3, 4])


def test_projection_valid_false_is_rejected_everywhere(monkeypatch, tmp_path):
    depth = np.ones((4, 5), dtype=np.float32)
    meta = {
        **_distorted_meta(4, 5),
        "distortion_model": "none",
        "distortion_coeffs": [0.0] * 5,
        "projection_valid": False,
        "projection_limitation": "wrist camera frame lag exceeded 50 ms",
    }

    with pytest.raises(ValueError, match="wrist camera frame lag exceeded 50 ms"):
        projection.world_from_depth_region(depth, meta, 0, 0, 2, 2)

    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "step_idx": 0,
            "artifacts": {"top": {}},
            "view_specs": {
                "top": {
                    "coordinate_space": "top",
                    "image_shape": [4, 5],
                    "pixel_order": "row_col",
                }
            },
        }
    ) as step:
        state.save("top_depth.npy", depth, step=step)
        state.save("top_camera_meta.json", meta, step=step)

    sample = tools.sample_world_xyz(state, view="top", pixels=[[1, 1]], step=0).data
    assert sample["success"] is False
    assert sample["error"]["code"] == "projection_invalid"
    assert "wrist camera frame lag exceeded 50 ms" in sample["error"]["message"]

    box = tools.query_world_map(state, view="top", bbox=[0, 0, 2, 2], step=0).data
    assert box["success"] is False
    assert box["error"]["code"] == "projection_invalid"
    assert "wrist camera frame lag exceeded 50 ms" in box["error"]["message"]


def test_yam_toolkit_does_not_persist_world_xyz_and_queries_lazily(toolkit_factory):
    toolkit = toolkit_factory()
    record = toolkit.state.get(0)
    for view in ("top", "left", "right"):
        assert f"{view}_rgb.png" in record.artifacts
        assert f"{view}_depth.npy" in record.artifacts
        assert f"{view}_camera_meta.json" in record.artifacts
        assert f"{view}_world_xyz.npy" not in record.artifacts

    sample = toolkit.execute_tool(
        "sample_world_xyz", {"view": "top", "pixels": [[1, 1]], "step": 0}
    ).data
    assert sample["success"] is True
    assert sample["frame"] == "left_base"
    assert sample["samples"][0]["valid"] is True

    box = toolkit.execute_tool(
        "query_world_map", {"view": "top", "bbox": [0, 0, 2, 3], "step": 0}
    ).data
    assert box["success"] is True
    assert box["frame"] == "left_base"
    assert box["valid_points"] == 6
    assert box["points"][0]["pixel"] == [0, 0]


def test_yam_toolkit_preserves_world_xyz_limitation_in_view_specs(
    toolkit_factory, client, monkeypatch
):
    orig_observe = client.observe

    def lagged_observe():
        obs, info = orig_observe()
        obs["views"]["left"]["camera_meta"]["projection_valid"] = False
        obs["views"]["left"]["camera_meta"]["projection_limitation"] = (
            "left wrist sync mismatch"
        )
        return obs, info

    monkeypatch.setattr(client, "observe", lagged_observe)
    toolkit = toolkit_factory()
    record = toolkit.state.get(0)
    assert (
        record.state["view_specs"]["left"]["world_xyz_limitation"]
        == "left wrist sync mismatch"
    )
    assert "left_world_xyz.npy" not in record.artifacts


def test_yam_toolkit_close_stops_hardware_before_draining_video(
    toolkit_factory, ready_client, monkeypatch
):
    toolkit = toolkit_factory()
    order = []

    orig_super_close = Toolkit.close

    def tracked_super_close(self):
        order.append("scheduler_close")
        orig_super_close(self)

    def tracked_stop():
        order.append("request_stop")
        raise RuntimeError("stop rpc boom")

    def fake_stop_recording():
        order.append("stop_recording")
        return [np.zeros((2, 3, 3), dtype=np.uint8)]

    fake_video = SimpleNamespace(
        submit_episode_video=lambda frames, *, name: order.append(f"submit:{name}"),
        close=lambda: order.append("video_close"),
    )

    with monkeypatch.context() as patch:
        patch.setattr(Toolkit, "close", tracked_super_close)
        patch.setattr(ready_client, "request_stop", tracked_stop)
        patch.setattr(toolkit._primitives, "stop_recording", fake_stop_recording)
        toolkit._video = fake_video

        with pytest.raises(
            RuntimeError,
            match="Could not deliver YAM stop request during toolkit close",
        ):
            toolkit.close()

    assert order == [
        "scheduler_close",
        "request_stop",
        "stop_recording",
        f"submit:episode_{toolkit._attempt_budget.attempt:03d}.mp4",
        "video_close",
    ]


def test_yam_depth_world_source_project_pixels_validation():
    depth = np.ones((4, 5), dtype=np.float32)
    source = tools._YamDepthWorldSource(depth=depth, camera_meta=_distorted_meta(4, 5))

    empty = source.project_pixels([], [])
    assert empty.shape == (0, 3)
    assert empty.dtype == np.float32

    with pytest.raises(ValueError, match="1D sequences of the same length"):
        source.project_pixels([0, 1], [0])
    with pytest.raises(ValueError, match="1D sequences of the same length"):
        source.project_pixels([[0, 1]], [[0, 1]])
    with pytest.raises(ValueError, match="integer pixel indices"):
        source.project_pixels([1.5], [1])
    with pytest.raises(ValueError, match="integer pixel indices"):
        source.project_pixels([True], [1])
    with pytest.raises(IndexError, match="within \\[0, 4\\) x \\[0, 5\\)"):
        source.project_pixels([-1], [0])
    with pytest.raises(IndexError, match="within \\[0, 4\\) x \\[0, 5\\)"):
        source.project_pixels([0], [5])


def test_yam_depth_world_source_project_pixels_matches_region(fake_realsense):
    del fake_realsense
    depth = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
    source = tools._YamDepthWorldSource(depth=depth, camera_meta=_distorted_meta(4, 5))
    rows = [0, 3, 1]
    cols = [0, 4, 2]
    projected = source.project_pixels(rows, cols)
    expected = np.stack(
        [
            source.project_region(row, col, row + 1, col + 1)[0, 0]
            for row, col in zip(rows, cols)
        ]
    )
    np.testing.assert_allclose(projected, expected)
