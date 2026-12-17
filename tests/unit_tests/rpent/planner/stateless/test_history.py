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

"""Offline unit tests for single-copy stateless history projection and rendering."""

from __future__ import annotations

import copy
import json
from os.path import commonprefix
from typing import Any

import pytest

from rpent.planner.stateless.contracts import (
    InputTokenBudgetExceeded,
    StatelessLimits,
    TurnImage,
    check_input_budget,
)
from rpent.planner.stateless.history import (
    FEEDBACK_POLICY,
    FULL_FEEDBACK_LAYOUT,
    HISTORY_INPUT_POLICY,
    _project_call_result,
    build_turn_context,
    render_full_feedback,
)

from .conftest import parse_full_feedback


def _cell(idx: int, code: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cell_id": f"cell_{idx:06d}",
        "cell": idx,
        "planner_turn": idx,
        "code": code,
        "stdout": "MUST NEVER APPEAR",
        "stderr": "STDERR MUST NEVER APPEAR",
        "stop_reason": "cell_complete",
        "primitive_call_count": len(calls),
        "calls": calls,
    }


@pytest.mark.parametrize(
    ("raw_call", "expected"),
    [
        (
            {
                "tool": "move_pose",
                "arguments": {"gripper": "hold"},
                "result": {
                    "result": {
                        "status": "ok",
                        "images": [b"x"],
                        "nested": {"k": 7, "image": b"y"},
                    },
                    "state": {"obs": 2},
                },
                "error": "warn",
            },
            {
                "act": {"primitive": "move_pose", "gripper": "hold"},
                "result": {"status": "ok", "nested": {"k": 7}, "error": "warn"},
            },
        ),
        (
            {
                "tool": "inspect",
                "arguments": {"camera": "front"},
                "result": {"ok": True, "images": [b"x"]},
            },
            {
                "act": {"primitive": "inspect", "camera": "front"},
                "result": {"ok": True},
            },
        ),
        (
            {
                "tool": "move_delta",
                "arguments": {"dx": 1.0},
                "error": "ValueError: too large",
            },
            {
                "act": {"primitive": "move_delta", "dx": 1.0},
                "result": {"error": "ValueError: too large"},
            },
        ),
    ],
)
def test_project_call_result_strips_bulky_fields(
    raw_call: dict[str, Any], expected: dict[str, Any]
) -> None:
    before = copy.deepcopy(raw_call)
    assert _project_call_result(raw_call) == expected and raw_call == before


def test_build_turn_context_single_copy_and_act_ranges() -> None:
    ok = {"result": {"status": "completed"}, "state": {"step": 0}}
    move_res = {"result": {"ok": True, "images": [b"p"]}, "state": {"step": 1}}
    cells = [
        _cell(
            1,
            "c1",
            [
                {"tool": "ground", "arguments": {}, "result": ok},
                {"tool": "move", "arguments": {}, "result": move_res},
            ],
        ),
        _cell(2, "x = 1", []),
        _cell(3, "c3", [{"tool": "grip", "arguments": {}, "result": ok}]),
    ]
    ctx = build_turn_context(
        state={"task": "pick cube", "observation_id": "s3"},
        limits=StatelessLimits(600.0, 32, 120),
        namespace_epoch=1,
        cell_records=cells,
    )
    assert (ctx["history_policy"], ctx["feedback_policy"]) == (
        HISTORY_INPUT_POLICY,
        FEEDBACK_POLICY,
    )
    assert (
        ctx["budget"]["task_cells_executed"],
        ctx["budget"]["task_cells_remaining"],
    ) == (3, 117)
    assert [c["act_range"] for c in ctx["session_history"]] == [[0, 2], [2, 2], [2, 3]]
    assert [e["act"]["primitive"] for e in ctx["state"]["step_feedback"]] == [
        "ground",
        "move",
        "grip",
    ]
    assert "images" not in ctx["state"]["step_feedback"][1]["result"]
    assert all(
        not {"stdout", "stderr", "calls"}.intersection(e)
        for e in ctx["session_history"]
    )
    assert parse_full_feedback(render_full_feedback(ctx)) == ctx


@pytest.mark.parametrize("variant", ["empty", "multi", "unicode_seps", "zero_calls"])
def test_render_full_feedback_roundtrip_and_prefix_stability(variant: str) -> None:
    def _build(n: int) -> dict[str, Any]:
        recs = [
            _cell(
                i + 1,
                f"x = {i}\n",
                [{"tool": "m", "arguments": {"i": i}, "result": {"s": i}}],
            )
            for i in range(n)
        ]
        if variant == "unicode_seps" and recs:
            recs[0]["code"] = "s = 'a\u2028b\u2029c\x85d'\n"
        elif variant == "zero_calls":
            recs.insert(0, _cell(0, "raise ValueError('x')", []))
        return build_turn_context(
            state={"observation_id": f"obs{n}"},
            limits=StatelessLimits(),
            namespace_epoch=1,
            cell_records=recs,
        )

    n = 0 if variant == "empty" else (3 if variant == "multi" else 2)
    ctx = _build(n)
    rendered = render_full_feedback(ctx)
    assert FULL_FEEDBACK_LAYOUT in rendered and parse_full_feedback(rendered) == ctx
    if variant == "multi":
        t1, t2 = render_full_feedback(_build(1)), render_full_feedback(_build(2))
        assert t2.startswith(t1.split("CURRENT_CONTEXT", 1)[0])
        j1, j2 = (
            json.dumps(_build(1), sort_keys=True),
            json.dumps(_build(2), sort_keys=True),
        )
        assert len(commonprefix([t1, t2])) > len(commonprefix([j1, j2]))


@pytest.mark.parametrize("bad_count", [2, -1])
def test_build_turn_context_rejects_mismatched_call_counts(bad_count: int) -> None:
    rec = {
        "cell_id": "c1",
        "cell": 1,
        "planner_turn": 1,
        "code": "x=1",
        "primitive_call_count": bad_count,
        "calls": [],
    }
    with pytest.raises(ValueError):
        build_turn_context(
            state={}, limits=StatelessLimits(), namespace_epoch=0, cell_records=[rec]
        )


@pytest.mark.parametrize(
    "bad_ctx",
    [
        {"state": {}},
        {"session_history": [], "state": "bad"},
        {"session_history": [{"act_range": [0, 5]}], "state": {"step_feedback": []}},
        {
            "session_history": [],
            "state": {"step_feedback": [{"act": {}, "result": {}}]},
        },
    ],
)
def test_render_full_feedback_rejects_invalid_context(bad_ctx: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        render_full_feedback(bad_ctx)


def test_turn_image_detects_media_type() -> None:
    assert TurnImage(label="cam", image_bytes=b"\x89PNGabc").media_type == "image/png"
    assert (
        TurnImage(label="cam", image_bytes=b"\xff\xd8\xff\xe0abc").media_type
        == "image/jpeg"
    )


def test_check_input_budget_enforces_token_limit() -> None:
    assert check_input_budget(10, "a" * 12) == 4
    with pytest.raises(InputTokenBudgetExceeded):
        check_input_budget(3, "a" * 30)
