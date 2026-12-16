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

"""Unit tests for HistoryFirstStrategy."""

from __future__ import annotations

import json
from typing import Any

import pytest

from rpent.planner.context import (
    Capability,
    CellRecord,
    Decision,
    ExecutionLimits,
    HistoryFirstStrategy,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    StrategyDefaults,
    TextPart,
    TokenBudget,
    ToolCallPart,
    ToolCallRecord,
    ToolResultPart,
    TurnContext,
    load_strategy,
    validate_request,
)
from rpent.planner.context.history_first import BUDGET_SCOPE_NOTE
from rpent.planner.context.types import ObservationSnapshot

_PNG_BYTES = b"\x89PNG\r\n\x1a\npayload"
_JPEG_BYTES = b"\xff\xd8\xff\xe0payload"


def _make_ctx(
    *,
    history: HistoryStore,
    observation: ObservationSnapshot,
    turn: int = 0,
    max_turns: int = 20,
    task_prompt: str = "Pick up the red cube.",
    system_prompt: str = "You are a robot planner.",
    namespace_epoch: int = 0,
    window: int = 100_000,
    code_timeout_s: float = 600.0,
    code_max_calls: int = 32,
    extra_instruction: str | None = None,
) -> TurnContext:
    return TurnContext(
        turn=turn,
        task_prompt=task_prompt,
        system_prompt=system_prompt,
        events=history,
        observation=observation,
        namespace_epoch=namespace_epoch,
        namespace_vars=None,
        limits=ExecutionLimits(
            max_turns=max_turns,
            code_timeout_s=code_timeout_s,
            code_max_calls=code_max_calls,
        ),
        budget=TokenBudget(window=window),
        extra_instruction=extra_instruction,
    )


def _parse_history_lines(static_prefix: str) -> list[dict[str, Any]]:
    marker = "Prior cells and their complete ACT receipts, in execution order:\n"
    _, body = static_prefix.split(marker, 1)
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def test_load_strategy_history_first_metadata_and_defaults() -> None:
    strategy = load_strategy("history_first")
    assert isinstance(strategy, HistoryFirstStrategy)
    assert strategy.name == "history_first"
    assert strategy.required_capability == Capability.PROMPT_ONLY
    assert strategy.defaults == StrategyDefaults(
        max_turns=120,
        code_timeout_s=600.0,
        code_max_calls=32,
        reasoning_effort="high",
        codex_sandbox="read-only",
    )


def test_build_request_structure_and_cache_boundary_split() -> None:
    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=0,
            code="robo.sense()",
            calls=(
                {
                    "tool": "sense",
                    "arguments": {"camera": "front"},
                    "result": {"ok": True},
                },
            ),
            elapsed_s=0.5,
            assistant_note="Initial sense.",
        )
    )
    store.append_operator_tool_call(
        ToolCallRecord(
            turn=1,
            tool_name="inspect_scene",
            arguments={"detail": "high"},
            result={"objects": ["cube"]},
            is_error=False,
        )
    )
    store.append_note(1, "Cube is centered.")

    obs = ObservationSnapshot(
        state={"ee_pos": [0.1, 0.2, 0.3]},
        images=(ImagePart(label="Current camera: front", data=_PNG_BYTES),),
        step_index=1,
    )
    ctx = _make_ctx(
        history=store,
        observation=obs,
        turn=2,
        max_turns=25,
        namespace_epoch=1,
        extra_instruction="Submit one python cell.",
    )

    strategy = HistoryFirstStrategy()
    request = strategy.build_request(ctx)
    validate_request(request, max_input_tokens=ctx.budget.window)

    assert request.system == ctx.system_prompt
    assert len(request.items) == 1
    item = request.items[0]
    assert item.role == "user"
    assert len(item.parts) == 3

    static_part, dynamic_part, image_part = item.parts
    assert isinstance(static_part, TextPart)
    assert static_part.cache_boundary is True
    assert static_part.text.startswith(
        "FULL_FEEDBACK\n"
        "TASK:\n"
        "Pick up the red cube.\n"
        "Prior cells and their complete ACT receipts, in execution order:\n"
    )
    history_entries = _parse_history_lines(static_part.text)
    assert len(history_entries) == 3
    assert history_entries[0]["cell"]["cell_id"] == "cell_000001"
    assert history_entries[0]["cell"]["assistant_note"] == "Initial sense."
    assert history_entries[0]["act_feedback"] == [
        {"act": {"primitive": "sense", "camera": "front"}, "result": {"ok": True}}
    ]
    assert history_entries[1] == {
        "kind": "operator_tool_call",
        "turn": 1,
        "tool": "inspect_scene",
        "arguments": {"detail": "high"},
        "result": {"objects": ["cube"]},
        "is_error": False,
    }
    assert history_entries[2] == {
        "assistant_note": {"turn": 1, "text": "Cube is centered."}
    }

    assert isinstance(dynamic_part, TextPart)
    assert dynamic_part.cache_boundary is False
    current_marker = "CURRENT_CONTEXT (latest state, limits and budget):\n"
    instruction_marker = "\n\nINSTRUCTION:\n"
    assert dynamic_part.text.startswith(current_marker)
    current_json, instruction_text = dynamic_part.text[len(current_marker) :].split(
        instruction_marker, 1
    )
    assert instruction_text == "Submit one python cell."
    current_ctx = json.loads(current_json)
    assert current_ctx == {
        "turn": 2,
        "namespace_epoch": 1,
        "limits": {"max_cells": 25, "timeout_s": 600.0, "max_act_calls": 32},
        "budget": {
            "task_cells_limit": 25,
            "task_cells_executed": 1,
            "task_cells_remaining": 24,
            "act_calls_per_cell_limit": 32,
            "execution_seconds_per_cell": 600.0,
            "scope": BUDGET_SCOPE_NOTE,
        },
        "observation": {"ee_pos": [0.1, 0.2, 0.3]},
        "step_index": 1,
        "attached_images": ["Current camera: front"],
    }

    assert isinstance(image_part, ImagePart)
    assert image_part.data == _PNG_BYTES
    assert image_part.media_type == "image/png"
    assert image_part.label == "Current camera: front"


def test_empty_history_and_oversized_request_budget_exceeded() -> None:
    empty_store = HistoryStore()
    obs = ObservationSnapshot(state={"step": 0, "payload": "z" * 600})
    empty_ctx = _make_ctx(history=empty_store, observation=obs, window=100_000)

    # Empty history fits when budget is ample.
    req = HistoryFirstStrategy().build_request(empty_ctx)
    tokens = validate_request(req)
    assert tokens > 50

    # Empty history fails closed when even minimal prompt + observation exceeds budget.
    with pytest.raises(InputTokenBudgetExceeded) as exc_info:
        validate_request(req, max_input_tokens=tokens - 1)
    assert exc_info.value.limit == tokens - 1
    assert exc_info.value.estimated_tokens == tokens

    # Oversized single cell also raises InputTokenBudgetExceeded when budget is exceeded.
    single_store = HistoryStore()
    single_store.append_cell(
        CellRecord(
            cell_id=1,
            turn=0,
            code="x = '" + ("a" * 3000) + "'",
            calls=({"tool": "sense", "arguments": {}, "result": {"data": "b" * 1500}},),
        )
    )
    small_obs = ObservationSnapshot(state={"step": 1})
    single_ctx = _make_ctx(history=single_store, observation=small_obs, turn=1)
    full_single = HistoryFirstStrategy().build_request(single_ctx)
    full_single_tokens = validate_request(full_single)
    assert full_single_tokens > tokens

    with pytest.raises(InputTokenBudgetExceeded):
        validate_request(full_single, max_input_tokens=40)


def test_zero_byte_images_filtered_and_labels_preserved() -> None:
    store = HistoryStore()
    obs = ObservationSnapshot(
        state={"step": 0},
        images=(
            ImagePart(label="Current camera: empty", data=b"", media_type="image/png"),
            ImagePart(label="Current camera: front", data=_PNG_BYTES),
            ImagePart(label="Current camera: wrist", data=_JPEG_BYTES),
        ),
    )
    ctx = _make_ctx(history=store, observation=obs)
    req = HistoryFirstStrategy().build_request(ctx)
    validate_request(req)

    parts = req.items[0].parts
    image_parts = [p for p in parts if isinstance(p, ImagePart)]
    assert len(image_parts) == 2
    assert image_parts[0].label == "Current camera: front"
    assert image_parts[0].media_type == "image/png"
    assert image_parts[1].label == "Current camera: wrist"
    assert image_parts[1].media_type == "image/jpeg"

    dynamic_part = parts[1]
    assert isinstance(dynamic_part, TextPart)
    _, json_blob = dynamic_part.text.split("\n", 1)
    parsed = json.loads(json_blob)
    assert parsed["attached_images"] == [
        "Current camera: front",
        "Current camera: wrist",
    ]


def test_on_tool_result_decisions() -> None:
    strategy = HistoryFirstStrategy()
    ctx = _make_ctx(history=HistoryStore(), observation=ObservationSnapshot(state={}))

    accepted_call = ToolCallPart(
        call_id="c1", name="python", arguments={"code": "x = 1"}
    )
    accepted_result = ToolResultPart(
        call_id="c1",
        name="python",
        content={"accepted": True, "cell_id": "cell_000001"},
    )
    assert (
        strategy.on_tool_result(ctx, accepted_call, accepted_result)
        == Decision.CONTINUE
    )

    rejected_result = ToolResultPart(
        call_id="c1",
        name="python",
        content={"accepted": False, "error": "syntax error"},
    )
    assert (
        strategy.on_tool_result(ctx, accepted_call, rejected_result)
        == Decision.CONTINUE
    )

    non_mapping_result = ToolResultPart(call_id="c1", name="python", content="accepted")
    assert (
        strategy.on_tool_result(ctx, accepted_call, non_mapping_result)
        == Decision.CONTINUE
    )

    op_call = ToolCallPart(call_id="c2", name="observe", arguments={})
    op_result = ToolResultPart(
        call_id="c2", name="observe", content={"accepted": True, "state": {}}
    )
    assert strategy.on_tool_result(ctx, op_call, op_result) == Decision.CONTINUE


def test_project_call_result_preserves_state_summary() -> None:
    from rpent.planner.context.history_first import _project_call_result

    # Pure {"result", "state"} env-state wrapper unwraps raw["result"].
    unwrapped = _project_call_result(
        {
            "tool": "move_to",
            "arguments": {"x": 1},
            "result": {"result": {"ok": True}, "state": {"ee": [1, 2, 3]}},
            "elapsed_s": 0.2,
        }
    )
    assert unwrapped["result"] == {"ok": True}

    # Tool result containing a state summary alongside other keys keeps "state".
    summary = _project_call_result(
        {
            "tool": "check_gripper",
            "arguments": {},
            "result": {"ok": True, "state": "holding_cube"},
            "elapsed_s": 0.1,
        }
    )
    assert summary["result"] == {"ok": True, "state": "holding_cube"}

    # Mapping with {"result", "state", "extra"} is not the env wrapper, so "state" stays.
    extra = _project_call_result(
        {
            "tool": "probe",
            "arguments": {},
            "result": {"result": {"ok": True}, "state": "ready", "extra": 42},
            "elapsed_s": 0.1,
        }
    )
    assert extra["result"] == {"result": {"ok": True}, "state": "ready", "extra": 42}

    # End-to-end HistoryFirstStrategy prompt preserves the "state" summary field.
    store = HistoryStore()
    store.append_cell(
        CellRecord(
            cell_id=1,
            turn=1,
            code="robo.check_gripper()",
            calls=(
                {
                    "tool": "check_gripper",
                    "arguments": {},
                    "result": {"ok": True, "state": "holding_cube"},
                    "elapsed_s": 0.1,
                },
            ),
        )
    )
    req = HistoryFirstStrategy().build_request(
        _make_ctx(history=store, observation=ObservationSnapshot(state={"step": 1}))
    )
    prompt_text = "\n".join(
        part.text
        for item in req.items
        for part in item.parts
        if isinstance(part, TextPart)
    )
    assert '"state": "holding_cube"' in prompt_text
