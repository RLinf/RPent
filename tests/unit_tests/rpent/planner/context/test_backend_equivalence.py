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

"""3-backend parameterized equivalence tests for ``ContextDriver`` and ``ToolGate``."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import ModelResponse
from pydantic_ai import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context import (
    BaseContextStrategy,
    Capability,
    ContextCapabilityError,
    Decision,
    ExecutionLimits,
    HistoryFirstStrategy,
    HistoryStore,
    Item,
    Request,
    TextPart,
    TokenBudget,
    ToolCallPart,
    ToolResultPart,
    TurnContext,
    validate_capability,
)
from rpent.planner.driver.backends._codex_runtime import _BridgeToolkit
from rpent.planner.driver.backends.api import ApiBackend
from rpent.planner.driver.backends.codex import (
    CodexItemsBackend,
    CodexTextBackend,
)
from rpent.planner.driver.driver import ContextDriver
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module


class _DummyRobotToolkit(Toolkit):
    """Minimal robot toolkit supporting ``observe``, ``act``, and ``finish``."""

    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools((self.observe, self.act, self.finish))

    def _register_common_tools(self) -> None:
        return None

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"step": 0})

    @tool
    def act(self, value: int = 1) -> ToolResult:
        return ToolResult(data={"value": value})

    @tool
    def finish(self, status: str = "success", summary: str = "done") -> ToolResult:
        return ToolResult(
            data={
                "_finish": True,
                "success": status == "success",
                "status": status,
                "summary": summary,
            }
        )


def _make_policy_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> StatelessCodePolicyTools:
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(logging_module, "_output_dir", out_dir)
    robot = _DummyRobotToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=out_dir)

    def _exec(code: str, *, timeout_s: float) -> dict[str, Any]:
        del timeout_s
        if "robo.finish" in code:
            policy._finish_result = {
                "_finish": True,
                "success": True,
                "status": "success",
                "summary": "all done",
            }
            return {
                "cell": 2,
                "namespace_epoch": 0,
                "stdout": "",
                "stderr": "",
                "exception": None,
                "interrupted": False,
                "timed_out": False,
                "namespace_reset": False,
                "finished": True,
            }
        return {
            "cell": 1,
            "namespace_epoch": 0,
            "stdout": "step1\n",
            "stderr": "",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "finished": False,
        }

    policy._session.execute = _exec  # type: ignore[method-assign]
    return policy


def _build_scripted_api_backend(cell_codes: list[str]) -> ApiBackend:
    turn_idx = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal turn_idx
        del messages, info
        code = cell_codes[turn_idx]
        turn_idx += 1
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="python",
                    args={"code": code},
                    tool_call_id=f"api_call_{turn_idx}",
                )
            ],
            usage=RequestUsage(input_tokens=40, output_tokens=10),
        )

    return ApiBackend(model=FunctionModel(_fn))


def _install_scripted_codex(
    backend: CodexTextBackend | CodexItemsBackend,
    cell_codes: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Attach a scripted Codex client that routes ``python`` calls via MCP bridge."""
    state: dict[str, Any] = {
        "turn_count": 0,
        "rpc_calls_per_turn": [],
        "all_rpc_calls": [],
    }

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            del kwargs
            entry = (method, params)
            state["all_rpc_calls"].append(entry)
            if state["rpc_calls_per_turn"]:
                state["rpc_calls_per_turn"][-1].append(entry)
            return SimpleNamespace()

    class _FakeTurn:
        def __init__(self, turn_idx: int, code: str) -> None:
            self.id = f"turn_{turn_idx}"
            self._turn_idx = turn_idx
            self._code = code

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            # Route through the bound ToolGateBridgeToolkit so ToolGate executes.
            tool_res = backend._mcp._toolkit.execute_tool(
                "python", {"code": self._code}
            )
            assert tool_res.data["accepted"] is True
            yield SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "mcpToolCall",
                        "id": f"mcp_{self._turn_idx}",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": self._code},
                    }
                },
            )
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        def __init__(self, turn_idx: int) -> None:
            self.id = f"thread_{turn_idx}"
            self._turn_idx = turn_idx

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            del turn_input, kwargs
            code = cell_codes[self._turn_idx - 1]
            return _FakeTurn(self._turn_idx, code)

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            del kwargs
            state["turn_count"] += 1
            state["rpc_calls_per_turn"].append([])
            return _FakeThread(state["turn_count"])

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        del cancel_event, deadline, loop
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)
    return state


@pytest.mark.parametrize("backend_kind", ["api", "codex", "codex-items"])
def test_history_first_equivalence_across_all_backends(
    backend_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HistoryFirstStrategy produces identical stop_reason, cells, and HistoryStore."""
    cell_codes = [
        "x = 1\n",
        'robo.finish(status="success", summary="all done")\n',
    ]
    policy = _make_policy_tools(tmp_path, monkeypatch)

    captured_histories: list[HistoryStore] = []
    orig_append_cell = HistoryStore.append_cell

    def _spy_append_cell(self_store: HistoryStore, record: Any) -> None:
        if self_store not in captured_histories:
            captured_histories.append(self_store)
        orig_append_cell(self_store, record)

    monkeypatch.setattr(HistoryStore, "append_cell", _spy_append_cell)

    codex_state: dict[str, Any] | None = None
    if backend_kind == "api":
        backend: Any = _build_scripted_api_backend(cell_codes)
    elif backend_kind == "codex":
        backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
        codex_state = _install_scripted_codex(backend, cell_codes, monkeypatch)
    else:
        backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
        codex_state = _install_scripted_codex(backend, cell_codes, monkeypatch)

    try:
        driver = ContextDriver(
            backend,
            strategy=HistoryFirstStrategy(),
            output_dir=tmp_path / "driver_out",
        )
        res = driver.solve(
            system_prompt="SYS",
            user_message="Execute two cells and finish.",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.stats["cells_executed"] == 2
    assert res.finish_result is not None
    assert res.finish_result["summary"] == "all done"

    assert len(captured_histories) == 1
    history = captured_histories[0]
    assert history.cell_count == 2
    assert [c.cell_id for c in history.cells] == [1, 2]
    assert [c.code for c in history.cells] == cell_codes
    assert [c.finished for c in history.cells] == [False, True]

    if backend_kind == "codex-items":
        assert codex_state is not None
        assert codex_state["turn_count"] == 2
        # HistoryFirstStrategy flattens into a single user Item, so injected_items
        # is empty on turn 1 (and turn 2), and thread/inject_items is skipped.
        assert codex_state["rpc_calls_per_turn"][0] == []


def test_codex_items_injects_history_on_turn_2_and_skips_turn_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CodexItemsBackend skips thread/inject_items on turn 1 and injects on turn 2."""
    cell_codes = [
        "x = 1\n",
        'robo.finish(status="success", summary="all done")\n',
    ]
    policy = _make_policy_tools(tmp_path, monkeypatch)

    class _StructuredHistoryStrategy(BaseContextStrategy):
        name = "structured_history"
        required_capability = Capability.FULL

        def build_request(self, ctx: TurnContext) -> Request:
            if ctx.events.cell_count == 0:
                return Request(
                    system=ctx.system_prompt,
                    items=(Item(role="user", parts=(TextPart("Turn 1 task"),)),),
                )
            prev = ctx.events.cells[0]
            return Request(
                system=ctx.system_prompt,
                items=(
                    Item(role="user", parts=(TextPart("Turn 1 task"),)),
                    Item(
                        role="assistant",
                        parts=(
                            ToolCallPart(
                                call_id="call_prev_1",
                                name="python",
                                arguments={"code": prev.code},
                            ),
                        ),
                    ),
                    Item(
                        role="tool",
                        parts=(
                            ToolResultPart(
                                call_id="call_prev_1",
                                name="python",
                                content={"accepted": True, "cell": prev.cell_id},
                            ),
                        ),
                    ),
                    Item(role="user", parts=(TextPart("Turn 2 continue"),)),
                ),
            )

    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    codex_state = _install_scripted_codex(backend, cell_codes, monkeypatch)

    try:
        driver = ContextDriver(
            backend,
            strategy=_StructuredHistoryStrategy(),
            output_dir=tmp_path / "driver_out",
        )
        res = driver.solve(
            system_prompt="SYS",
            user_message="Run structured turns",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.stats["cells_executed"] == 2
    assert codex_state["turn_count"] == 2
    # Turn 1 had no history items -> thread/inject_items skipped.
    assert codex_state["rpc_calls_per_turn"][0] == []
    # Turn 2 injected the prior user, function_call, and function_call_output items.
    assert len(codex_state["rpc_calls_per_turn"][1]) == 1
    method, params = codex_state["rpc_calls_per_turn"][1][0]
    assert method == "thread/inject_items"
    assert params["threadId"] == "thread_2"
    injected_types = [item["type"] for item in params["items"]]
    assert injected_types == ["message", "function_call", "function_call_output"]


class _PingContinueStrategy(BaseContextStrategy):
    """Test strategy: CONTINUE on ``ping`` (<2 calls), END_TURN on ``python`` or >=2 calls."""

    name = "ping_continue"
    required_capability = Capability.PROMPT_ONLY

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.decisions: list[tuple[str, Decision]] = []

    def build_request(self, ctx: TurnContext) -> Request:
        return Request(
            system=ctx.system_prompt,
            items=(Item(role="user", parts=(TextPart("ping then python"),)),),
        )

    def on_tool_result(
        self,
        ctx: TurnContext,
        call: ToolCallPart,
        result: ToolResultPart,
    ) -> Decision:
        del ctx, result
        self.calls.append(call.name)
        if call.name == "python" or len(self.calls) >= 2:
            decision = Decision.END_TURN
        elif call.name == "ping":
            decision = Decision.CONTINUE
        else:
            decision = Decision.END_TURN
        self.decisions.append((call.name, decision))
        return decision


def _make_ping_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strategy: BaseContextStrategy,
) -> tuple[StatelessCodePolicyTools, _ToolGate]:
    policy = _make_policy_tools(tmp_path, monkeypatch)
    ping_tool = SimpleNamespace(
        name="ping",
        description="Return pong.",
        input_schema={"type": "object", "properties": {}},
    )
    monkeypatch.setattr(policy, "operator_tool_names", lambda: ("ping",))
    monkeypatch.setattr(policy, "operator_tools", lambda: [ping_tool])
    monkeypatch.setattr(
        policy,
        "execute_operator_tool",
        lambda name, args: ToolResult(data={"pong": True, "tool": name}),
    )
    gate = _ToolGate(policy, strategy=strategy)
    ctx = TurnContext(
        turn=1,
        task_prompt="task",
        system_prompt="SYS",
        events=HistoryStore(),
        observation=None,
        namespace_epoch=0,
        namespace_vars=(),
        limits=ExecutionLimits(max_turns=5, code_timeout_s=60.0, code_max_calls=8),
        budget=TokenBudget(window=100_000),
        extra_instruction=None,
    )
    gate.begin_turn(turn=1, next_cell_index=1, ctx=ctx)
    return policy, gate


def test_ping_continue_then_python_end_turn_on_api_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ApiBackend continues on ``ping`` and ends turn on ``python``."""
    strategy = _PingContinueStrategy()
    policy, gate = _make_ping_gate(tmp_path, monkeypatch, strategy)
    step = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        if step == 1:
            return ModelResponse(
                parts=[
                    PydanticToolCallPart(
                        tool_name="ping", args={}, tool_call_id="c_ping"
                    )
                ]
            )
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="python",
                    args={"code": "y = 2\n"},
                    tool_call_id="c_py",
                )
            ]
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    req = Request(system="SYS", items=(Item(role="user", parts=(TextPart("go"),)),))
    try:
        res = asyncio.run(backend.submit_turn(request=req, tools=gate))
    finally:
        policy.close()

    assert res.status == "completed"
    assert res.code == "y = 2\n"
    assert res.requests == 2
    assert strategy.decisions == [
        ("ping", Decision.CONTINUE),
        ("python", Decision.END_TURN),
    ]


def test_ping_continue_stops_after_two_calls_on_api_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ApiBackend ends turn after 2 ``ping`` calls even without ``python``."""
    strategy = _PingContinueStrategy()
    policy, gate = _make_ping_gate(tmp_path, monkeypatch, strategy)
    step = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal step
        del messages, info
        step += 1
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="ping", args={}, tool_call_id=f"c_ping_{step}"
                )
            ]
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    req = Request(system="SYS", items=(Item(role="user", parts=(TextPart("go"),)),))
    try:
        res = asyncio.run(backend.submit_turn(request=req, tools=gate))
    finally:
        policy.close()

    assert res.code is None
    assert res.status == "completed"
    assert res.requests == 2
    assert strategy.decisions == [
        ("ping", Decision.CONTINUE),
        ("ping", Decision.END_TURN),
    ]


def test_ping_continue_and_end_turn_on_tool_gate_and_mcp_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ToolGate and ToolGateBridgeToolkit enforce CONTINUE vs END_TURN semantics."""
    strategy = _PingContinueStrategy()
    policy, gate = _make_ping_gate(tmp_path, monkeypatch, strategy)
    bridge = _BridgeToolkit()
    bridge.bind_gate(gate)
    try:
        _, decision1 = gate.handle(
            ToolCallPart(call_id="g1", name="ping", arguments={})
        )
        assert decision1 is Decision.CONTINUE
        assert gate.end_turn_requested is False

        # Second call hits the 2-call limit -> END_TURN and closes submission gate.
        _, decision2 = gate.handle(
            ToolCallPart(call_id="g2", name="ping", arguments={})
        )
        assert decision2 is Decision.END_TURN
        assert gate.end_turn_requested is True

        # Subsequent python call through MCP bridge is rejected because gate closed.
        mcp_rejected = bridge.execute_tool("python", {"code": "z = 3\n"})
        assert mcp_rejected.data["accepted"] is False
    finally:
        bridge.bind_gate(None)
        policy.close()


def test_full_capability_strategy_rejected_by_codex_text_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capability.FULL strategy with CodexTextBackend fails fast with ContextCapabilityError."""
    policy = _make_policy_tools(tmp_path, monkeypatch)

    class _FullOnlyStrategy(BaseContextStrategy):
        name = "full_only"
        required_capability = Capability.FULL

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart("hi"),)),),
            )

    strategy = _FullOnlyStrategy()
    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    assert backend.capability is Capability.PROMPT_ONLY

    with pytest.raises(ContextCapabilityError):
        validate_capability(strategy, backend.capability)

    driver = ContextDriver(
        backend,
        strategy=strategy,
        output_dir=tmp_path / "driver_out",
    )
    try:
        with pytest.raises(ContextCapabilityError):
            driver.solve(
                system_prompt="SYS",
                user_message="Should fail fast",
                toolkit=policy,
                max_turns=3,
            )
    finally:
        policy.close()


def test_codex_end_turn_decision_without_accepted_python_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex event/result handling honors Decision.END_TURN even without accepted python."""
    from rpent.planner.driver.backends._codex_runtime import (
        _CodexTurnState,
        handle_completed_item,
        resolve_turn_result,
    )

    strategy = _PingContinueStrategy()
    policy, gate = _make_ping_gate(tmp_path, monkeypatch, strategy)
    try:
        _, decision1 = gate.handle(
            ToolCallPart(call_id="p1", name="ping", arguments={})
        )
        _, decision2 = gate.handle(
            ToolCallPart(call_id="p2", name="ping", arguments={})
        )
        assert decision1 is Decision.CONTINUE
        assert decision2 is Decision.END_TURN
        assert gate.end_turn_requested is True
        assert gate.accepted_code is None

        state = _CodexTurnState(turn_finished=True, terminal_status="completed")
        action = handle_completed_item(
            {
                "type": "mcpToolCall",
                "id": "call_ping_2",
                "server": "rpent",
                "tool": "ping",
                "status": "completed",
                "arguments": {},
            },
            state,
            gate,
        )
        assert action == "interrupt"
        assert state.accepted_confirmed is True

        result, retryable = resolve_turn_result(
            state, gate, elapsed_s=0.1, timeout_s=30.0, cancelled=False
        )
        assert retryable is False
        assert result.status == "completed"
        assert result.code is None
    finally:
        policy.close()
