# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for robot-agnostic code-policy feedback projection."""

from __future__ import annotations

import copy
import json

import pytest

from rpent.code_policy.feedback import (
    STRUCTURED_FEEDBACK_POLICY,
    project_call_results,
    project_cell_feedback,
    validate_feedback_mode,
    validate_python_syntax,
)
from rpent.code_policy.runtime import MAX_SOURCE_BYTES


def test_validate_python_syntax_accepts_valid_and_reports_syntax_error():
    assert validate_python_syntax("x = 1\ny = x + 2\n") is None
    assert validate_python_syntax("") is None

    error = validate_python_syntax("def broken(:\n    pass\n")
    assert error is not None
    assert error["type"] == "SyntaxError"
    assert error["lineno"] == 1
    assert error["traceback"] == ""

    with pytest.raises(ValueError, match="64 KiB"):
        validate_python_syntax("a" * (MAX_SOURCE_BYTES + 1))


def test_validate_feedback_mode_rejects_unknown():
    assert validate_feedback_mode("default") == "default"
    assert validate_feedback_mode("structured") == "structured"
    with pytest.raises(ValueError, match="unsupported code feedback mode"):
        validate_feedback_mode("unknown")


def test_default_mode_preserves_raw_result_verbatim():
    raw = {
        "stdout": "hello\n",
        "stderr": "warn\n",
        "exception": None,
        "interrupted": False,
        "timed_out": False,
        "namespace_reset": False,
        "cell": 1,
        "source_file": "cell_000001.py",
        "elapsed_s": 0.12,
        "primitive_call_count": 1,
        "last_tool_result": {"ok": True},
        "finished": False,
    }
    projected = project_cell_feedback(raw, calls=[], mode="default")
    assert projected == raw
    assert projected is not raw


def test_structured_mode_strips_streams_and_deduplicates_intermediate_state():
    calls = [
        {
            "cell": 1,
            "call": 1,
            "tool": "move",
            "arguments": {"step": 1},
            "result": {
                "step_idx": 1,
                "state": {"joints": [0.1] * 20, "objects": ["a", "b"]},
                "robot": {"pose": [0, 0, 0]},
                "artifacts": ["rgb.png"],
                "log": {"result": {"ok": True, "dist": 0.01}},
                "terminated": False,
            },
            "elapsed_s": 0.23456,
        },
        {
            "cell": 1,
            "call": 2,
            "tool": "grasp",
            "arguments": {"force": 0.5},
            "result": {
                "step_idx": 2,
                "state": {"joints": [0.2] * 20, "objects": ["a", "b"]},
                "artifacts": ["rgb2.png"],
                "log": {"result": {"ok": True}},
                "terminated": True,
            },
            "elapsed_s": 0.5,
        },
    ]
    raw = {
        "stdout": "secret teacher chain of thought\n",
        "stderr": "noisy stderr\n",
        "exception": None,
        "interrupted": False,
        "timed_out": False,
        "namespace_reset": False,
        "cell": 1,
        "source_file": "cell_000001.py",
        "elapsed_s": 0.8,
        "primitive_call_count": 2,
        "last_tool_result": calls[-1]["result"],
        "finished": False,
    }
    raw_snapshot = copy.deepcopy(raw)
    calls_snapshot = copy.deepcopy(calls)

    projected = project_cell_feedback(
        raw,
        calls=calls,
        mode="structured",
        cells_executed=1,
        max_cells=5,
    )

    assert raw == raw_snapshot
    assert calls == calls_snapshot
    assert "stdout" not in projected
    assert "stderr" not in projected
    assert "last_tool_result" not in projected
    assert projected["feedback_policy"] == STRUCTURED_FEEDBACK_POLICY
    assert projected["primitive_call_count"] == 2
    assert projected["cells_executed"] == 1
    assert projected["cells_remaining"] == 4

    first, second = projected["call_results"]
    assert first["call"] == 1 and first["tool"] == "move"
    assert first["elapsed_s"] == 0.2346
    assert "state" not in first["result"]
    assert "robot" not in first["result"]
    assert "artifacts" not in first["result"]
    assert second["result"]["state"] == {"joints": [0.2] * 20, "objects": ["a", "b"]}


def test_project_call_results_enforces_byte_budget_keeping_final_call():
    calls = [
        {
            "call": idx,
            "tool": "probe",
            "arguments": {"idx": idx, "blob": "x" * 3000},
            "result": {"ok": True, "detail": "y" * 3000},
            "elapsed_s": 0.01,
        }
        for idx in range(1, 15)
    ]
    projected, omitted = project_call_results(calls, max_bytes=2000)
    assert len(projected) >= 1
    assert projected[-1]["call"] == 14
    assert omitted > 0
    json.dumps(projected)
