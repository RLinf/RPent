# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for single-copy stateless history projection."""

from __future__ import annotations

import copy

import pytest

from rpent.stateless.contracts import StatelessLimits
from rpent.stateless.history import (
    FEEDBACK_POLICY,
    HISTORY_INPUT_POLICY,
    build_fitted_turn_context,
    build_turn_context,
    estimate_prompt_tokens,
    project_call_result,
    project_history,
    project_step_feedback,
)


def test_project_call_result_unwraps_result_state_envelope_and_strips_robot():
    call = {
        "tool": "move_pose",
        "arguments": {"xyz": [0.1, 0.2, 0.3], "gripper": "hold"},
        "result": {
            "result": {
                "status": "completed",
                "execution": {"final_dist_m": 0.002, "steps_used": 14},
                "robot": {"eef_position_world_m": [0.1, 0.2, 0.3]},
            },
            "state": {
                "observation_id": "sensor_abc",
                "robot": {"eef_position_world_m": [0.1, 0.2, 0.3]},
                "observation_refs": [{"ref": "r1"}],
            },
        },
    }
    projected = project_call_result(call)
    assert projected == {
        "act": {
            "primitive": "move_pose",
            "xyz": [0.1, 0.2, 0.3],
            "gripper": "hold",
        },
        "result": {
            "status": "completed",
            "execution": {"final_dist_m": 0.002, "steps_used": 14},
        },
    }


def test_project_call_result_strips_bulky_fields_for_plain_payload_and_errors():
    plain_call = {
        "tool": "inspect",
        "arguments": {"camera": "front"},
        "result": {
            "ok": True,
            "images": [b"png"],
            "robot": {"q": [1, 2]},
            "observation_refs": [{"ref": "a"}],
            "arr": {
                "__ndarray__": {"dtype": "float32", "shape": [2, 2], "b64": "AAAA"}
            },
        },
    }
    projected = project_call_result(plain_call)
    assert projected["act"] == {"primitive": "inspect", "camera": "front"}
    assert projected["result"] == {
        "ok": True,
        "arr": {"__ndarray__": {"dtype": "float32", "shape": [2, 2]}},
    }

    error_call = {
        "tool": "move_delta",
        "arguments": {"dxyz": [1.0, 0.0, 0.0]},
        "error": "ValueError: displacement too large",
    }
    assert project_call_result(error_call) == {
        "act": {"primitive": "move_delta", "dxyz": [1.0, 0.0, 0.0]},
        "result": {"error": "ValueError: displacement too large"},
    }


def test_build_turn_context_single_copy_history_and_act_range():
    cell_records = [
        {
            "cell_id": "cell_000001",
            "cell": 1,
            "planner_turn": 1,
            "code": "r1 = robo.ground(pixel_xy=[10, 20])\nr2 = robo.move_pose(xyz=[0, 0, 0.1])",
            "stdout": "MUST NEVER APPEAR",
            "stderr": "STDERR MUST NEVER APPEAR",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "stop_reason": "cell_complete",
            "primitive_call_count": 2,
            "elapsed_s": 1.23456,
            "calls": [
                {
                    "tool": "ground",
                    "arguments": {"pixel_xy": [10, 20]},
                    "result": {
                        "result": {"status": "completed", "world_xyz": [0.1, 0.2, 0.3]},
                        "state": {"step": 0},
                    },
                },
                {
                    "tool": "move_pose",
                    "arguments": {"xyz": [0, 0, 0.1]},
                    "result": {
                        "result": {"status": "completed", "steps_used": 10},
                        "state": {"step": 1},
                    },
                },
            ],
        },
        {
            "cell_id": "cell_000002",
            "cell": 2,
            "planner_turn": 2,
            "code": "x = 1 + 1",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "stop_reason": "cell_complete",
            "primitive_call_count": 0,
            "elapsed_s": 0.01,
            "calls": [],
        },
        {
            "cell_id": "cell_000003",
            "cell": 3,
            "planner_turn": 3,
            "code": "robo.set_gripper(gripper=1.0)",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "stop_reason": "cell_complete",
            "primitive_call_count": 1,
            "elapsed_s": 0.3,
            "calls": [
                {
                    "tool": "set_gripper",
                    "arguments": {"gripper": 1.0},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {"step": 2},
                    },
                }
            ],
        },
    ]
    raw_state = {"task": "pick cube", "observation_id": "sensor_003"}
    state_before = copy.deepcopy(raw_state)
    records_before = copy.deepcopy(cell_records)

    ctx = build_turn_context(
        state=raw_state,
        limits=StatelessLimits(timeout_s=600.0, max_act_calls=32, max_cells=120),
        namespace_epoch=1,
        cell_records=cell_records,
    )

    # Inputs are never mutated.
    assert raw_state == state_before
    assert cell_records == records_before

    assert ctx["history_policy"] == HISTORY_INPUT_POLICY
    assert ctx["feedback_policy"] == FEEDBACK_POLICY
    assert ctx["namespace_epoch"] == 1
    assert "cell_feedback" not in ctx
    assert ctx["limits"] == {
        "timeout_s": 600.0,
        "max_act_calls": 32,
        "max_cells": 120,
        "max_data_bytes": 256 * 1024 * 1024,
    }
    assert ctx["budget"]["task_cells_limit"] == 120
    assert ctx["budget"]["task_cells_executed"] == 3
    assert ctx["budget"]["task_cells_remaining"] == 117
    assert ctx["budget"]["act_calls_per_cell_limit"] == 32
    assert ctx["budget"]["execution_seconds_per_cell"] == 600.0

    # Act ranges are 0-based end-exclusive and cover step_feedback exactly.
    history = ctx["session_history"]
    assert [cell["act_range"] for cell in history] == [[0, 2], [2, 2], [2, 3]]
    step_feedback = ctx["state"]["step_feedback"]
    assert len(step_feedback) == 3
    assert [entry["act"]["primitive"] for entry in step_feedback] == [
        "ground",
        "move_pose",
        "set_gripper",
    ]
    # Process logs and duplicate copies are strictly absent.
    for entry in history:
        assert "stdout" not in entry
        assert "stderr" not in entry
        assert "last_tool_result" not in entry
        assert "calls" not in entry
        assert "state" not in entry


def test_project_history_rejects_mismatched_counts_and_unknown_policy():
    bad_count = {
        "state": {"step_feedback": [{"act": {"primitive": "a"}, "result": {}}]},
        "session_history": [{"cell_id": "cell_000001", "primitive_call_count": 2}],
    }
    with pytest.raises(ValueError, match="does not cover exactly"):
        project_history(bad_count)

    bad_policy = {"history_policy": "unknown.v0"}
    with pytest.raises(ValueError, match="unknown history input policy"):
        project_history(bad_policy)

    # Idempotent when already projected with HISTORY_INPUT_POLICY.
    already = {
        "history_policy": HISTORY_INPUT_POLICY,
        "state": {"step_feedback": []},
        "session_history": [],
    }
    assert project_history(already) == already
    assert project_step_feedback([]) == []


def test_stateless_limits_validates_max_data_bytes():
    limits = StatelessLimits()
    assert limits.max_data_bytes == 256 * 1024 * 1024
    assert limits.to_dict()["max_data_bytes"] == 256 * 1024 * 1024

    custom = StatelessLimits(max_data_bytes=1024)
    assert custom.to_dict()["max_data_bytes"] == 1024

    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="max_data_bytes"):
            StatelessLimits(max_data_bytes=bad)  # type: ignore[arg-type]


def test_build_turn_context_compacts_current_map_and_strips_historical_maps():
    from rpent.stateless.map_input import MAP_INPUT_POLICY, MAP_TABLE_SCHEMA

    detailed_map = {
        "schema": "rpent.lento.semantic_map.v1",
        "observation_id": "sensor_002",
        "status": "current",
        "objects": [
            {
                "id": "obj_0001",
                "category": "cup",
                "status": "observed",
                "identity_verified": False,
                "label_verified": False,
                "center_world_m": [0.1, 0.2, 0.3],
                "bounds_world_m": [[0.08, 0.18, 0.25], [0.12, 0.22, 0.35]],
                "mean_rgb": [0.4, 0.5, 0.6],
                "observation_id": "sensor_002",
                "views": {
                    "agentview": {
                        "observation_id": "sensor_002",
                        "image_sector": {"horizontal": "center", "vertical": "middle"},
                        "fresh": True,
                    }
                },
            }
        ],
        "relations": [],
    }
    raw_state = {
        "task": "pick cup",
        "observation_id": "sensor_002",
        "semantic_map": detailed_map,
    }
    cell_records = [
        {
            "cell_id": "cell_000001",
            "cell": 1,
            "planner_turn": 1,
            "code": "robo.move_pose(xyz=[0.1, 0.2, 0.3])",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "stop_reason": "cell_complete",
            "primitive_call_count": 1,
            "elapsed_s": 0.5,
            "calls": [
                {
                    "tool": "move_pose",
                    "arguments": {"xyz": [0.1, 0.2, 0.3]},
                    "result": {
                        "result": {"status": "completed", "semantic_map": detailed_map},
                        "state": {
                            "observation_id": "sensor_001",
                            "semantic_map": detailed_map,
                        },
                    },
                }
            ],
        }
    ]

    ctx = build_turn_context(
        state=raw_state,
        limits=StatelessLimits(),
        namespace_epoch=0,
        cell_records=cell_records,
    )
    assert ctx["map_policy"] == MAP_INPUT_POLICY
    assert ctx["state"]["semantic_map"]["schema"] == MAP_TABLE_SCHEMA
    assert ctx["state"]["semantic_map"]["objects"][0][0] == "obj_0001"
    # Raw state (used by data.state()) stays detailed and unmutated.
    assert raw_state["semantic_map"]["schema"] == "rpent.lento.semantic_map.v1"
    # Historical receipts never carry semantic_map or semantic_refresh_s.
    assert "semantic_map" not in ctx["state"]["step_feedback"][0]["result"]
    assert "semantic_refresh_s" not in ctx["state"]["step_feedback"][0]["result"]
    assert "state" not in ctx["session_history"][0]

    # Non-envelope receipts also strip semantic_map and semantic_refresh_s recursively.
    flat = project_call_result(
        {
            "tool": "custom_act",
            "result": {
                "ok": True,
                "semantic_map": detailed_map,
                "semantic_refresh_s": 0.42,
                "nested": {"semantic_map": detailed_map, "semantic_refresh_s": 0.1},
            },
        }
    )
    assert "semantic_map" not in flat["result"]
    assert "semantic_refresh_s" not in flat["result"]
    assert flat["result"]["nested"] == {}


def test_project_call_result_recursively_strips_result_state_envelope_and_matches_lento():
    """Wrapped {result, state} receipts strip nested bulky fields while matching lento projection."""
    lento_receipt = {
        "status": "completed",
        "grounding": {
            "source": "molmo",
            "camera": "agentview",
            "observation_id": "sensor_001",
            "pixel_xy": [210, 145],
            "world_xyz": [0.12, -0.04, 0.85],
        },
        "execution": {
            "final_dist_m": 0.003,
            "steps_used": 18,
            "eef_position_world_m": [0.12, -0.04, 0.85],
        },
        "orientation_error_rad": {
            "roll": 0.01,
            "pitch": 0.02,
            "yaw": 0.03,
        },
        "robot": {"eef_position_world_m": [0.12, -0.04, 0.85]},
        "semantic_refresh_s": 0.14,
        "semantic_map": {"schema": "rpent.lento.semantic_map.v1", "objects": []},
        "images": [b"top-level-png"],
        "observation_refs": [{"ref": "r1"}],
        "nested": {
            "keep": 7,
            "images": [b"nested-png"],
            "_image_bytes": b"raw",
            "_image_wrist_bytes": b"wrist",
            "robot": {"q": [0.0] * 7},
            "observation_refs": [{"ref": "r2"}],
            "semantic_map": {"objects": [{"id": "o1"}]},
            "semantic_refresh_s": 0.05,
            "depth": {
                "__ndarray__": {
                    "dtype": "float32",
                    "shape": [512, 512],
                    "b64": "AAAA" * 100,
                }
            },
        },
        "items": [
            {
                "label": "a",
                "image": b"item-png",
                "mask": {
                    "__ndarray__": {
                        "dtype": "uint8",
                        "shape": [4, 4],
                        "b64": "BBBB",
                    }
                },
            }
        ],
    }
    raw_call = {
        "tool": "move_pose",
        "arguments": {"target": {"query": "mug"}, "gripper": "hold"},
        "result": {
            "result": copy.deepcopy(lento_receipt),
            "state": {
                "observation_id": "sensor_002",
                "robot": {"eef_position_world_m": [0.12, -0.04, 0.85]},
                "semantic_map": {"objects": []},
            },
        },
        "error": "ValueError: post-step warning",
    }
    raw_before = copy.deepcopy(raw_call)

    projected = project_call_result(raw_call)

    # Original call record is never mutated.
    assert raw_call == raw_before

    # Business fields and error injection are preserved; nested bulky fields stripped,
    # ndarray payloads compacted to metadata only.
    assert projected == {
        "act": {
            "primitive": "move_pose",
            "target": {"query": "mug"},
            "gripper": "hold",
        },
        "result": {
            "status": "completed",
            "grounding": lento_receipt["grounding"],
            "execution": lento_receipt["execution"],
            "orientation_error_rad": lento_receipt["orientation_error_rad"],
            "nested": {
                "keep": 7,
                "depth": {"__ndarray__": {"dtype": "float32", "shape": [512, 512]}},
            },
            "items": [
                {
                    "label": "a",
                    "mask": {"__ndarray__": {"dtype": "uint8", "shape": [4, 4]}},
                }
            ],
            "error": "ValueError: post-step warning",
        },
    }

    # Exact lento parity check on canonical lento ACT receipt (compare against lento's
    # runtime.py + history_input.py projection: drop semantic_refresh_s & robot).
    canonical_lento_result = {
        "status": "completed",
        "grounding": copy.deepcopy(lento_receipt["grounding"]),
        "execution": copy.deepcopy(lento_receipt["execution"]),
        "orientation_error_rad": copy.deepcopy(lento_receipt["orientation_error_rad"]),
        "robot": {"eef_position_world_m": [0.12, -0.04, 0.85]},
        "semantic_refresh_s": 0.14,
    }
    lento_expected = {
        "act": {
            "primitive": "move_pose",
            "target": {"query": "mug"},
            "gripper": "hold",
        },
        "result": {
            k: v
            for k, v in canonical_lento_result.items()
            if k not in {"robot", "semantic_refresh_s"}
        },
    }
    rpent_projected = project_call_result(
        {
            "tool": "move_pose",
            "arguments": {"target": {"query": "mug"}, "gripper": "hold"},
            "result": {
                "result": canonical_lento_result,
                "state": {"observation_id": "sensor_002"},
            },
        }
    )
    assert rpent_projected == lento_expected


def test_build_fitted_turn_context_compacts_older_cells_and_measurements_within_budget():
    from rpent.stateless.feedback_layout import (
        FULL_FEEDBACK_LAYOUT,
        render_full_feedback,
        restore_full_feedback,
    )

    cell_records = []
    for idx in range(1, 51):
        cell_records.append(
            {
                "cell_id": f"cell_{idx:06d}",
                "cell": idx,
                "planner_turn": idx,
                "code": f"r = robo.move_pose(xyz=[0.5, 0.1, {0.2 + idx * 0.001:.4f}])",
                "exception": None,
                "interrupted": False,
                "timed_out": False,
                "namespace_reset": False,
                "stop_reason": "cell_complete",
                "primitive_call_count": 1,
                "elapsed_s": 2.5,
                "calls": [
                    {
                        "tool": "move_pose",
                        "arguments": {
                            "target": {
                                "query": "yellow corn cob lying on white tabletop",
                                "offset_xyz": [0, 0, 0.14],
                            }
                        },
                        "result": {
                            "result": {
                                "status": "completed",
                                "execution": {
                                    "ok": True,
                                    "measured_xyz_m": [0.5786, 0.141, 0.4569],
                                    "requested_xyz_m": [0.5786, 0.141, 0.457],
                                },
                                "grounding": {
                                    "found": True,
                                    "query": "yellow corn cob lying on white tabletop",
                                    "world_xyz": [0.5786, 0.141, 0.317],
                                },
                            },
                            "state": {"observation_id": f"ep:{idx:05d}"},
                        },
                    }
                ],
            }
        )

    state = {
        "observation_id": "ep:00050",
        "robot": {"eef_position_world_m": [0.5, 0.1, 0.3], "gripper_open": True},
        "measurements": [
            {
                "query": f"target measurement {i}",
                "world_xyz": [0.5, 0.1, 0.3],
                "observation_id": f"ep:{i:05d}",
            }
            for i in range(30)
        ],
        "semantic_map": {
            "schema": "rpent.lento.semantic_map.v1",
            "observation_id": "ep:00050",
            "status": "current",
            "objects": [
                {
                    "id": "obj_001",
                    "category": "corn",
                    "status": "current",
                    "observation_id": "ep:00050",
                    "center_world_m": [0.5, 0.1, 0.3],
                    "views": {
                        "agentview": {
                            "observation_id": "ep:00050",
                            "fresh": True,
                        }
                    },
                }
            ],
            "relations": [],
        },
        "task": "Pick the corn and put it in the red plate",
        "task_success": False,
    }
    active_alerts = [
        {
            "request_id": "obs_0050_0001_abcd",
            "cell_index": 50,
            "act_index": 1,
            "tool_name": "move_delta",
            "severity": "critical",
            "summary": "Corn dropped on table; gripper empty after lift.",
            "recommended_action": "Regrasp corn",
        }
    ]

    # Small context (2 cells) stays uncompacted for prefix caching.
    small_ctx, small_text, small_est = build_fitted_turn_context(
        state=state,
        limits=StatelessLimits(max_cells=120),
        namespace_epoch=0,
        cell_records=cell_records[:2],
        observer_alerts=active_alerts,
        system_prompt="SYS",
        image_count=2,
        target_input_tokens=20_000,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
    assert "compacted_history" not in small_ctx
    assert len(small_ctx["session_history"]) == 2
    assert small_est <= 20_000

    # 50 bulky cells + 30 measurements compact cleanly below 10k target tokens.
    fitted_ctx, fitted_text, fitted_est = build_fitted_turn_context(
        state=state,
        limits=StatelessLimits(max_cells=120),
        namespace_epoch=0,
        cell_records=cell_records,
        observer_alerts=active_alerts,
        system_prompt="S" * 6000,
        image_count=2,
        target_input_tokens=10_000,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
    assert fitted_est <= 10_000
    assert estimate_prompt_tokens("S" * 6000, fitted_text, image_count=2) == fitted_est
    assert fitted_ctx["budget"]["task_cells_executed"] == 50
    assert fitted_ctx["budget"]["task_cells_remaining"] == 70
    assert "compacted_history" in fitted_ctx
    assert fitted_ctx["compacted_history"]["omitted_cells"] > 0
    assert len(fitted_ctx["session_history"]) < 50
    assert fitted_ctx["session_history"][-1]["cell"] == 50
    assert fitted_ctx["observer_alerts"] == active_alerts
    assert fitted_ctx["state"]["observation_id"] == "ep:00050"
    assert restore_full_feedback(fitted_text) == fitted_ctx
    assert render_full_feedback(fitted_ctx) == fitted_text
