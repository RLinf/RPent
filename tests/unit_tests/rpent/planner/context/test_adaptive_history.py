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

"""Offline checks for adaptive prompt construction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from rpent.planner.context import (
    AdaptiveHistoryStrategy,
    CellRecord,
    ExecutionLimits,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    ObservationSnapshot,
    ReconstructedHistoryStrategy,
    TextPart,
    TokenBudget,
    TurnContext,
    load_strategy,
    validate_request,
)


def _context(history: HistoryStore) -> TurnContext:
    return TurnContext(
        turn=history.cell_count + 1,
        task_prompt="Move the cup. 保持直立。",
        system_prompt="Avoid collisions.",
        events=history,
        observation=ObservationSnapshot(
            state={"visible": True},
            images=(ImagePart(b"current", label="wrist"),),
            step_index=history.cell_count,
        ),
        namespace_epoch=1,
        limits=ExecutionLimits(120, 600, 32),
        budget=TokenBudget(300_000),
        extra_instruction="Check the wrist camera.",
    )


def _append(history: HistoryStore, result: dict) -> None:
    i = history.cell_count + 1
    history.append_cell(
        CellRecord(
            cell_id=i,
            turn=i,
            code=f"position_{i} = robo.move()",
            calls=({"tool": "move", "result": result},),
        )
    )


def test_prefix_grows_without_rewriting_records_or_moving_current_inputs():
    strategy = load_strategy("adaptive_history")
    assert isinstance(strategy, AdaptiveHistoryStrategy)
    assert strategy.defaults == ReconstructedHistoryStrategy.defaults
    system = strategy.adapt_system_prompt("Rules\nAPI reference:\nmove")
    assert system.index("delta") < system.index("API reference:")
    assert strategy.adapt_system_prompt(system) == system
    history = HistoryStore()
    for i in range(6):
        _append(history, {"result": {"ok": True}, "state": {"holding": i >= 2}})
    before = deepcopy(history.entries)
    ctx = _context(history)
    request = strategy.build_request(ctx)
    assert request == strategy.build_request(ctx)
    assert history.entries == before
    prefix, recent, image = request.items[0].parts
    assert isinstance(prefix, TextPart) and prefix.cache_boundary
    assert ctx.task_prompt in prefix.text
    assert '"cell": 2' not in prefix.text  # exact repeat
    assert '"delta": {"state": {"holding": true}}' in prefix.text
    assert isinstance(recent, TextPart) and not recent.cache_boundary
    assert "position_3" not in recent.text
    assert all(f"position_{i}" in recent.text for i in (4, 5, 6))
    assert '"task_cells_remaining": 114' in recent.text
    assert '"visible": true' in recent.text and "Check the wrist camera." in recent.text
    assert image == ImagePart(b"current", label="wrist")
    _append(history, {"state": {"holding": False}})
    history.append_note(8, "Verify contact")
    following = strategy.build_request(_context(history)).items[0].parts
    assert isinstance(following[0], TextPart) and following[0].text.startswith(
        prefix.text
    )
    assert isinstance(following[1], TextPart) and "Verify contact" in following[1].text


def test_budget_evicts_routine_motion_before_failures_resets_and_transitions():
    history = HistoryStore()
    _append(history, {"x": 0, "contact": False})
    _append(history, {"x": 12345, "contact": False})
    _append(history, {"x": 2, "contact": True})
    _append(history, {"error": "collision"})
    _append(history, {"error": "collision"})
    history.append_cell(
        CellRecord(
            6,
            6,
            "bad()",
            namespace_reset=True,
            stop_reason="timed_out",
            error="timeout",
        )
    )
    for i in range(7, 14):
        _append(history, {"x": i})
    strategy = AdaptiveHistoryStrategy()
    ctx = _context(history)
    full = strategy.build_request(ctx)
    tokens = validate_request(full)
    assert strategy.build_request(replace(ctx, budget=TokenBudget(tokens))) == full
    tight = replace(ctx, budget=TokenBudget(tokens - 55))
    compact = strategy.build_request(tight)
    assert validate_request(compact, max_input_tokens=tight.budget.window) < tokens
    prefix = compact.items[0].parts[0]
    assert isinstance(prefix, TextPart)
    assert "12345" not in prefix.text
    assert '"contact": true' in prefix.text
    assert prefix.text.count("collision") == 2
    assert '"namespace_reset": true' in prefix.text and "timed_out" in prefix.text
    tiny = strategy.build_request(replace(ctx, budget=TokenBudget(100)))
    with pytest.raises(InputTokenBudgetExceeded):
        validate_request(tiny, max_input_tokens=100)
    assert history.cell_count == 13 and history.total_act_calls == 12


def test_mixed_calls_start_fresh_deltas_and_keep_nested_failures():
    history = HistoryStore()
    history.append_cell(
        CellRecord(
            1,
            1,
            "robo.move()\nrobo.inspect()\nrobo.inspect()",
            calls=(
                {"tool": "move", "result": {"pose": [1, 2]}},
                {
                    "tool": "inspect",
                    "result": {"sensor": {"force": 1, "contact": True}},
                },
                {"tool": "inspect", "result": {"sensor": {"force": 2}}},
            ),
        )
    )
    for _ in range(6):
        _append(history, {"results": [{"is_error": True, "detail": "jam"}]})
    ctx = _context(history)
    prefix = AdaptiveHistoryStrategy().build_request(ctx).items[0].parts[0]
    assert isinstance(prefix, TextPart)
    assert '"pose": {"removed"' not in prefix.text
    assert '"contact": {"removed": true}' in prefix.text
    assert prefix.text.count('"detail": "jam"') == 3


def test_repeated_actions_shrink_without_losing_execution_counts():
    history = HistoryStore()
    for i in range(60):
        _append(history, {"step": i, "pose": [1, 2, 3], "holding": True})
    ctx = _context(history)
    full = ReconstructedHistoryStrategy().build_request(ctx)
    adaptive = AdaptiveHistoryStrategy().build_request(ctx)
    assert validate_request(adaptive) < 0.6 * validate_request(full)
    assert history.cell_count == history.total_act_calls == 60
    assert ReconstructedHistoryStrategy().build_request(ctx) == full
