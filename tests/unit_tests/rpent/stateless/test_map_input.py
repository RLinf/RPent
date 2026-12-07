# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for lento compact semantic-map model-input projection."""

from __future__ import annotations

import copy

import pytest

from rpent.stateless.map_input import (
    MAP_INPUT_POLICY,
    MAP_TABLE_SCHEMA,
    OBJECT_COLUMNS,
    RELATION_COLUMNS,
    VIEW_COLUMNS,
    compact_map,
    project_state_map,
)


def _sample_detailed_map() -> dict:
    return {
        "schema": "rpent.lento.semantic_map.v1",
        "observation_id": "sensor_002",
        "status": "current",
        "objects": [
            {
                "id": "obj_0001",
                "category": "bowl",
                "status": "observed",
                "identity_verified": False,
                "label_verified": False,
                "center_world_m": [0.1514, -0.0002, 0.0426],
                "bounds_world_m": [
                    [0.1201, -0.0319, 0.0051],
                    [0.1834, 0.0312, 0.0799],
                ],
                "mean_rgb": [0.5, 0.2, 0.1],
                "observation_id": "sensor_002",
                "views": {
                    "agentview": {
                        "observation_id": "sensor_002",
                        "image_sector": {
                            "horizontal": "center",
                            "vertical": "lower",
                            "reference_frame": "image_pixels_not_world_axes",
                            "method": "mask_median_equal_image_thirds",
                        },
                        "fresh": True,
                    }
                },
            },
            {
                "id": "obj_0002",
                "category": "table",
                "status": "historical",
                "identity_verified": False,
                "label_verified": False,
                "center_world_m": [0.0, 0.0, 0.0],
                "bounds_world_m": [[-0.5, -0.5, -0.01], [0.5, 0.5, 0.01]],
                "mean_rgb": [0.6, 0.6, 0.6],
                "observation_id": "sensor_001",
                "views": {
                    "wrist": {
                        "observation_id": "sensor_001",
                        "image_sector": {
                            "horizontal": "left",
                            "vertical": "middle",
                        },
                        "fresh": False,
                    }
                },
            },
        ],
        "relations": [
            {
                "source": "obj_0001",
                "target": "obj_0002",
                "relation": "above",
                "estimated": True,
            }
        ],
        "refresh_count": 2,
        "scope": "measured coarse object map; no action qualification",
    }


def test_compact_map_exact_lento_table_schema_and_rounding():
    detailed = _sample_detailed_map()
    before = copy.deepcopy(detailed)
    table = compact_map(detailed)

    assert detailed == before  # pure projection, no mutation
    assert table is not None
    assert table["schema"] == MAP_TABLE_SCHEMA
    assert table["observation_id"] == "sensor_002"
    assert table["status"] == "current"
    assert table["frame"] == "world"
    assert table["units"] == "m"
    assert table["precision_m"] == 0.001
    assert table["sources"] == ["sensor_002", "sensor_001"]
    assert table["columns"] == OBJECT_COLUMNS
    assert table["view_columns"] == VIEW_COLUMNS
    assert table["relation_columns"] == RELATION_COLUMNS
    assert "error" not in table

    # Row 0: negative zero normalized to 0.0, rounded to 0.001 m, mean_rgb stripped.
    assert table["objects"][0] == [
        "obj_0001",
        "bowl",
        "observed",
        0,
        [0.151, 0.0, 0.043],
        [[0.12, -0.032, 0.005], [0.183, 0.031, 0.08]],
        [["agentview", 0, "center", "lower", True]],
        [False, False],
    ]
    assert table["objects"][1] == [
        "obj_0002",
        "table",
        "historical",
        1,
        [0.0, 0.0, 0.0],
        [[-0.5, -0.5, -0.01], [0.5, 0.5, 0.01]],
        [["wrist", 1, "left", "middle", False]],
        [False, False],
    ]
    assert table["relations"] == [["obj_0001", "above", "obj_0002", True]]

    # Idempotent if already compacted.
    assert compact_map(table) == table
    assert compact_map(None) is None


def test_compact_map_preserves_error_and_validates_inputs():
    with_err = {
        "schema": "rpent.lento.semantic_map.v1",
        "observation_id": None,
        "status": "unavailable",
        "objects": [],
        "relations": [],
        "error": "RuntimeError: frontend crashed",
    }
    projected = compact_map(with_err)
    assert projected is not None
    assert projected["status"] == "unavailable"
    assert projected["sources"] == []
    assert projected["error"] == "RuntimeError: frontend crashed"

    with pytest.raises(ValueError, match="three values"):
        compact_map({"objects": [{"id": "o1", "center_world_m": [1.0, 2.0]}]})
    with pytest.raises(ValueError, match="finite numbers"):
        compact_map(
            {"objects": [{"id": "o1", "center_world_m": [float("nan"), 0.0, 0.0]}]}
        )
    with pytest.raises(ValueError, match="lower and upper"):
        compact_map({"objects": [{"id": "o1", "bounds_world_m": [[0, 0, 0]]}]})


def test_project_state_map_preserves_non_map_fields():
    state = {"observation_id": "sensor_002", "semantic_map": _sample_detailed_map()}
    projected = project_state_map(state)
    assert projected["semantic_map"]["schema"] == MAP_TABLE_SCHEMA
    # Original detailed dict untouched.
    assert state["semantic_map"]["schema"] == "rpent.lento.semantic_map.v1"
    assert MAP_INPUT_POLICY == "compact_regions.v1"
