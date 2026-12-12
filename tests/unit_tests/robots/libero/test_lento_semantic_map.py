# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Lento LIBERO SemanticMap, refresh timing, and state contract."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from components.tools.lento.semantic_map import (
    SEMANTIC_MAP_SCHEMA,
    SemanticMap,
)
from robots.libero.lento.prompts import (
    MAP_INPUT_GUIDANCE,
    SEMANTIC_MAP_DISABLED_GUIDANCE,
    SEMANTIC_MAP_ENABLED_GUIDANCE,
    code_system_prompt,
)
from tests.unit_tests.robots.libero.test_lento_surface import _make_toolkit

LIBERO_ALLOWED_CATEGORIES: tuple[str, ...] = (
    "table",
    "counter",
    "cabinet",
    "drawer",
    "handle",
    "stove",
    "sink",
    "cup",
    "bowl",
    "plate",
    "bottle",
    "box",
    "unknown",
)


class _CountingFrontend:
    """Deterministic fake frontend returning two regions per camera frame."""

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.calls: list[str] = []
        self.fail_after = fail_after

    def perceive(self, frames: Any):
        frame_list = list(frames)
        self.calls.append(frame_list[0].observation_id)
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError("frontend unavailable")
        rows = []
        for frame in frame_list:
            h, w = frame.rgb.shape[:2]
            m1 = np.zeros((h, w), dtype=bool)
            m1[1:7, 1:7] = True  # 36 pixels (>= 24)
            m2 = np.zeros((h, w), dtype=bool)
            m2[9:15, 9:15] = True  # 36 pixels (>= 24)
            regions = [
                {
                    "valid_mask": m1 & np.isfinite(frame.world_xyz).all(axis=2),
                    "label": {
                        "region_id": "r0",
                        "category": "cup",
                        "description": "cup",
                        "kind": "object",
                    },
                    "image_sector": {
                        "horizontal": "left",
                        "vertical": "upper",
                        "reference_frame": "image_pixels_not_world_axes",
                        "method": "mask_median_equal_image_thirds",
                    },
                },
                {
                    "valid_mask": m2 & np.isfinite(frame.world_xyz).all(axis=2),
                    "label": {
                        "region_id": "r1",
                        "category": "table",
                        "description": "table",
                        "kind": "object",
                    },
                    "image_sector": {
                        "horizontal": "right",
                        "vertical": "lower",
                        "reference_frame": "image_pixels_not_world_axes",
                        "method": "mask_median_equal_image_thirds",
                    },
                },
            ]
            rows.append((frame, regions))
        return rows, {"frontend_seconds": 0.01}


def test_semantic_map_refresh_timing_and_exact_detailed_schema(tmp_path):
    frontend = _CountingFrontend()
    tk, _ = _make_toolkit(
        tmp_path,
        image_size=16,
        runtime_kwargs_extra={"semantic_map_frontend": frontend},
    )
    # 1. Warmed up and refreshed once on initial frame.
    assert len(frontend.calls) == 1

    # 2. Read-only calls (data_state, observe, ground, finish rejected) NEVER refresh.
    ds = tk.execute_tool("data_state", {}).data
    obs = tk.execute_tool("observe", {}).data
    g = tk.execute_tool(
        "ground",
        {
            "pixel_xy": [4, 4],
            "camera": "agentview",
            "observation_id": ds["observation_id"],
        },
    ).data
    fin_rej = tk.execute_tool(
        "finish", {"status": "success", "summary": "not yet"}
    ).data
    assert len(frontend.calls) == 1
    assert fin_rej["result"]["status"] == "task_not_complete"

    # Detailed contract preserved for Python data.state() & ACT receipts.
    smap = ds["semantic_map"]
    assert smap is not None
    assert smap["schema"] == SEMANTIC_MAP_SCHEMA
    assert smap["status"] == "current"
    assert smap["observation_id"] == ds["observation_id"]
    assert smap["refresh_count"] == 1
    assert "timing" not in smap
    assert len(smap["objects"]) >= 1
    first_obj = smap["objects"][0]
    assert first_obj["id"].startswith("obj_")
    assert first_obj["category"] in LIBERO_ALLOWED_CATEGORIES
    assert first_obj["status"] == "observed"
    assert first_obj["identity_verified"] is False
    assert first_obj["label_verified"] is False
    assert len(first_obj["center_world_m"]) == 3
    assert len(first_obj["bounds_world_m"]) == 2
    assert len(first_obj["mean_rgb"]) == 3
    assert "agentview" in first_obj["views"]
    assert first_obj["views"]["agentview"]["fresh"] is True
    assert obs["state"]["semantic_map"]["observation_id"] == ds["observation_id"]
    assert g["state"]["semantic_map"]["observation_id"] == ds["observation_id"]

    # 3. Physical action boundary triggers exactly ONE refresh.
    act = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 2}).data
    assert len(frontend.calls) == 2
    assert "semantic_refresh_s" in act["result"]
    assert act["state"]["semantic_map"]["refresh_count"] == 2
    assert act["state"]["semantic_map"]["status"] == "current"
    assert (
        act["state"]["semantic_map"]["observation_id"] == act["state"]["observation_id"]
    )


def test_semantic_map_refresh_error_degrades_gracefully_to_historical(tmp_path):
    frontend = _CountingFrontend(fail_after=1)
    tk, _ = _make_toolkit(
        tmp_path,
        image_size=16,
        runtime_kwargs_extra={"semantic_map_frontend": frontend},
    )
    init_obs_id = tk.execute_tool("data_state", {}).data["observation_id"]
    assert len(frontend.calls) == 1

    # Physical motion succeeds even when map refresh fails; map becomes historical with error.
    res = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 1}).data
    assert res["result"]["status"] == "completed"
    assert "RuntimeError: frontend unavailable" in res["result"]["map_error"]
    smap = res["state"]["semantic_map"]
    assert smap["status"] == "historical"
    assert smap["observation_id"] == init_obs_id
    assert smap["observation_id"] != res["state"]["observation_id"]
    assert "RuntimeError: frontend unavailable" in smap["error"]


def test_semantic_map_disabled_emits_none_and_prompt_matches_xr3_verbatim(tmp_path):
    tk, _ = _make_toolkit(tmp_path, image_size=16)
    assert tk.execute_tool("data_state", {}).data["semantic_map"] is None

    on_sections = code_system_prompt(
        {"pointing_mode": "molmo", "semantic_map_enabled": True}
    )
    assert on_sections["SEMANTIC_MAP"] == (
        SEMANTIC_MAP_ENABLED_GUIDANCE + "\n" + MAP_INPUT_GUIDANCE
    )
    off_sections = code_system_prompt(
        {"pointing_mode": "molmo", "semantic_map_enabled": False}
    )
    assert off_sections["SEMANTIC_MAP"] == (
        SEMANTIC_MAP_DISABLED_GUIDANCE + "\n" + MAP_INPUT_GUIDANCE
    )


def test_semantic_map_relations_near_and_above():
    class _TwoObjectFrontend:
        def perceive(self, frames):
            f = frames[0]
            h, w = f.rgb.shape[:2]
            m_low = np.zeros((h, w), dtype=bool)
            m_low[0:6, 0:6] = True
            m_high = np.zeros((h, w), dtype=bool)
            m_high[6:12, 0:6] = True
            return [
                (
                    f,
                    [
                        {
                            "valid_mask": m_low,
                            "label": {"region_id": "r0", "category": "plate"},
                            "image_sector": {"horizontal": "left", "vertical": "upper"},
                        },
                        {
                            "valid_mask": m_high,
                            "label": {"region_id": "r1", "category": "cup"},
                            "image_sector": {
                                "horizontal": "left",
                                "vertical": "middle",
                            },
                        },
                    ],
                )
            ], {}

    world_xyz = np.zeros((16, 16, 3), dtype=np.float64)
    world_xyz[0:6, 0:6] = [0.10, 0.20, 0.02]  # plate
    world_xyz[6:12, 0:6] = [
        0.11,
        0.21,
        0.08,
    ]  # cup 6 cm above plate (xy dist 1.4cm < 8cm)
    frame = type(
        "Frame",
        (),
        {
            "observation_id": "sensor_1",
            "camera": "agentview",
            "rgb": np.full((16, 16, 3), 128, dtype=np.uint8),
            "world_xyz": world_xyz,
        },
    )()
    obs = type(
        "Obs",
        (),
        {
            "observation_id": "sensor_1",
            "episode_id": "ep_1",
            "frames": (frame,),
            "capture_s": 0.05,
        },
    )()
    smap = SemanticMap(_TwoObjectFrontend())
    view = smap.refresh(obs)
    rel_pairs = {(r["source"], r["relation"], r["target"]) for r in view["relations"]}
    assert ("obj_0001", "near", "obj_0002") in rel_pairs
    assert ("obj_0002", "above", "obj_0001") in rel_pairs


def test_semantic_map_filters_non_finite_3d_points_and_validates_mask_shape():
    class _CustomFrontend:
        def __init__(self, mask: np.ndarray) -> None:
            self._mask = mask

        def perceive(self, frames):
            f = frames[0]
            return [
                (
                    f,
                    [
                        {
                            "valid_mask": self._mask,
                            "label": {"region_id": "r0", "category": "cup"},
                            "image_sector": {"horizontal": "left", "vertical": "upper"},
                        }
                    ],
                )
            ], {}

    world_xyz = np.full((16, 16, 3), 0.25, dtype=np.float64)
    # Put NaN/Inf inside the masked region while leaving 30 finite pixels (>= 24)
    world_xyz[0:3, 0:6] = np.nan
    world_xyz[3, 0:2] = np.inf
    mask = np.zeros((16, 16), dtype=bool)
    mask[0:8, 0:6] = True  # 48 total pixels, 28 finite pixels >= 24

    frame = type(
        "Frame",
        (),
        {
            "observation_id": "sensor_nan",
            "camera": "agentview",
            "rgb": np.full((16, 16, 3), 128, dtype=np.uint8),
            "world_xyz": world_xyz,
        },
    )()
    obs = type(
        "Obs",
        (),
        {
            "observation_id": "sensor_nan",
            "episode_id": "ep_nan",
            "frames": (frame,),
            "capture_s": 0.01,
        },
    )()

    smap = SemanticMap(_CustomFrontend(mask))
    view = smap.refresh(obs)
    assert len(view["objects"]) == 1
    assert np.isfinite(view["objects"][0]["center_world_m"]).all()
    assert np.isfinite(view["objects"][0]["bounds_world_m"]).all()

    # If finite pixels drop below min_mask_pixels (24), region is skipped cleanly.
    mostly_nan = np.full((16, 16, 3), np.nan, dtype=np.float64)
    mostly_nan[0:2, 0:5] = 0.5  # only 10 finite pixels < 24
    frame_sparse = type(
        "Frame",
        (),
        {
            "observation_id": "sensor_nan2",
            "camera": "agentview",
            "rgb": np.full((16, 16, 3), 128, dtype=np.uint8),
            "world_xyz": mostly_nan,
        },
    )()
    obs_sparse = type(
        "Obs",
        (),
        {
            "observation_id": "sensor_nan2",
            "episode_id": "ep_nan2",
            "frames": (frame_sparse,),
            "capture_s": 0.01,
        },
    )()
    smap2 = SemanticMap(_CustomFrontend(mask))
    assert smap2.refresh(obs_sparse)["objects"] == []

    # Same-element-count wrong 2D shape mask must raise ValueError instead of misindexing.
    wrong_shape_mask = np.ones((4, 64), dtype=bool)
    smap3 = SemanticMap(_CustomFrontend(wrong_shape_mask))
    with pytest.raises(ValueError, match="differs from frame shape"):
        smap3.refresh(obs)
