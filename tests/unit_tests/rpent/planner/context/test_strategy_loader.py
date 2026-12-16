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

"""Unit tests for Capability, TokenBudget, HistoryStore, and load_strategy."""

from __future__ import annotations

import sys
import types

import pytest

from rpent.planner.context import (
    BaseContextStrategy,
    Capability,
    CellRecord,
    ContextCapabilityError,
    Decision,
    HistoryStore,
    Item,
    Request,
    StrategyDefaults,
    TextPart,
    TokenBudget,
    ToolCallRecord,
    TurnContext,
    load_strategy,
    validate_capability,
)


def test_capability_ordering_and_validate_capability() -> None:
    assert Capability.PROMPT_ONLY < Capability.FULL

    class _FullStrategy(BaseContextStrategy):
        name = "full_only"
        required_capability = Capability.FULL

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(text=ctx.task_prompt),)),),
            )

    strategy = _FullStrategy()
    validate_capability(strategy, Capability.FULL)

    with pytest.raises(ContextCapabilityError):
        validate_capability(strategy, Capability.PROMPT_ONLY)


def test_token_budget_and_history_store() -> None:
    budget = TokenBudget(window=1000)
    assert budget.window == 1000
    assert not hasattr(budget, "remaining")

    store = HistoryStore()
    cell = CellRecord(cell_id=1, turn=0, code="x = 1")
    tool_call = ToolCallRecord(
        turn=1, tool_name="observe", arguments={}, result={"ok": True}
    )
    store.append_cell(cell)
    store.append_operator_tool_call(tool_call)
    store.append_note(1, "note0")
    assert store.cells == (cell,)
    assert store.tool_calls == (tool_call,)
    assert store.notes == [(1, "note0")]
    assert store.entries == (cell, tool_call, (1, "note0"))
    assert store.cell_count == 1
    assert store.total_entries == 3


def test_load_strategy_native() -> None:
    assert load_strategy("native") is None


def test_load_strategy_module_class_and_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = types.ModuleType("test_dynamic_strategy_mod")

    class CustomStrategy(BaseContextStrategy):
        name = "custom"
        required_capability = Capability.FULL
        defaults = StrategyDefaults(max_turns=10)

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(text=ctx.task_prompt),)),),
            )

    class MissingMethod:
        name = "broken"
        required_capability = Capability.FULL
        defaults = StrategyDefaults()

    class MissingAdaptPrompt(BaseContextStrategy):
        name = "missing_adapt"
        adapt_system_prompt = "not_callable"  # type: ignore[assignment]

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(system="", items=())

    class MissingOverflowWindow(BaseContextStrategy):
        name = "missing_overflow"
        next_overflow_window = None  # type: ignore[assignment]

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(system="", items=())

    class BadCapability(BaseContextStrategy):
        name = "bad_cap"
        required_capability = "full"  # type: ignore[assignment]

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(system="", items=())

    mod.CustomStrategy = CustomStrategy  # type: ignore[attr-defined]
    mod.custom_instance = CustomStrategy()  # type: ignore[attr-defined]
    mod.MissingMethod = MissingMethod  # type: ignore[attr-defined]
    mod.MissingAdaptPrompt = MissingAdaptPrompt  # type: ignore[attr-defined]
    mod.MissingOverflowWindow = MissingOverflowWindow  # type: ignore[attr-defined]
    mod.BadCapability = BadCapability  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "test_dynamic_strategy_mod", mod)

    loaded_cls = load_strategy("test_dynamic_strategy_mod:CustomStrategy")
    assert loaded_cls.name == "custom"
    assert loaded_cls.required_capability == Capability.FULL
    assert loaded_cls.defaults.max_turns == 10
    assert loaded_cls.on_tool_result(None, None, None) == Decision.CONTINUE  # type: ignore[arg-type]

    loaded_inst = load_strategy("test_dynamic_strategy_mod:custom_instance")
    assert loaded_inst is mod.custom_instance

    validate_capability(loaded_cls, Capability.FULL)
    with pytest.raises(ContextCapabilityError):
        validate_capability(loaded_cls, Capability.PROMPT_ONLY)

    with pytest.raises(TypeError):
        load_strategy("test_dynamic_strategy_mod:MissingMethod")
    with pytest.raises(TypeError, match="adapt_system_prompt"):
        load_strategy("test_dynamic_strategy_mod:MissingAdaptPrompt")
    with pytest.raises(TypeError, match="next_overflow_window"):
        load_strategy("test_dynamic_strategy_mod:MissingOverflowWindow")
    with pytest.raises(TypeError):
        load_strategy("test_dynamic_strategy_mod:BadCapability")
    with pytest.raises(AttributeError):
        load_strategy("test_dynamic_strategy_mod:DoesNotExist")


@pytest.mark.parametrize(
    "bad_spec",
    ["", "   ", "unknown_builtin", ":Class", "mod:", "mod:A:B"],
)
def test_load_strategy_invalid_specs(bad_spec: str) -> None:
    with pytest.raises(ValueError):
        load_strategy(bad_spec)


def test_load_strategy_missing_module() -> None:
    with pytest.raises(ModuleNotFoundError):
        load_strategy("nonexistent_module_xyz_123:Strategy")
