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

"""Regression tests for WP2 stateless planner driver fixes."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import RunContext, ToolDefinition
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from rpent.planner.context.history_first import HistoryFirstStrategy
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    DEFAULT_MAX_INPUT_TOKENS,
    InputTokenBudgetExceeded,
    Item,
    TextPart,
)
from rpent.planner.driver._types import BackendTurnResult
from rpent.planner.driver.backends._codex_runtime import (
    _CodexTurnState,
    build_exception_result,
    resolve_turn_result,
)
from rpent.planner.driver.backends.api import (
    ApiBackend,
    _build_tool_definitions,
    _ToolGateToolset,
)
from rpent.planner.driver.backends.codex import CodexTextBackend
from rpent.planner.driver.driver import ContextDriver
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.planner.driver.retry import (
    _RetryBudget,
    is_context_window_error,
    is_response_truncation,
    run_turn_with_retries,
)
from rpent.planner.model_settings import ModelRequestOverrides
from rpent.planner.stop import _ERROR_DETAIL_REASONS
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module


class _DummyToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=SimpleNamespace(emit=lambda *_a, **_kw: None),
            state=EnvState(root),
            memory=None,
        )
        self.root = root

    def _register_common_tools(self) -> None:
        self.add_tool(self.sense)
        self.add_tool(self.act)
        self.add_tool(self.operator_read)
        self.add_tool(self.operator_write)

    @tool(readonly=True)
    def sense(self) -> ToolResult:
        return ToolResult(data={"ok": True})

    @tool(readonly=False)
    def act(self, value: int = 1) -> ToolResult:
        return ToolResult(data={"value": value})

    @tool(readonly=True)
    def operator_read(self) -> ToolResult:
        return ToolResult(data={"ok": True})

    @tool(readonly=False)
    def operator_write(self) -> ToolResult:
        return ToolResult(data={"ok": True})


# ---------------------------------------------------------------------------
# F11: retry_wall_budget_exhausted in _ERROR_DETAIL_REASONS
# ---------------------------------------------------------------------------


def test_f11_retry_wall_budget_exhausted_populates_error_msg() -> None:
    assert "retry_wall_budget_exhausted" in _ERROR_DETAIL_REASONS
    from rpent.planner.driver._types import _SolveState

    state = _SolveState(
        started=time.monotonic(),
        stop_event=threading.Event(),
        budget=_RetryBudget(),
        gate=SimpleNamespace(),  # type: ignore[arg-type]
        effective_system_prompt="SYS",
    )
    ContextDriver._halt(
        state, "retry_wall_budget_exhausted", detail="wall exhausted during retry"
    )
    assert state.stop_reason == "retry_wall_budget_exhausted"
    assert state.error_msg == "wall exhausted during retry"
    assert state.allow_new_session is False


# ---------------------------------------------------------------------------
# F8: _uncertain_on_error resolves operator tools
# ---------------------------------------------------------------------------


def test_f8_uncertain_on_error_resolves_operator_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    monkeypatch.setattr(
        "rpent.planner.driver.policy_tools.OPERATOR_TOOLS",
        frozenset({"operator_read", "operator_write"}),
    )
    monkeypatch.setattr(
        "rpent.code_policy.toolkit.OPERATOR_TOOLS",
        frozenset({"operator_read", "operator_write"}),
    )
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert policy._uncertain_on_error("operator_read") is False
        assert policy._uncertain_on_error("operator_write") is True
        assert policy._uncertain_on_error("nonexistent_tool") is True
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F5: is_context_window_error, is_response_truncation, ApiBackend & Codex mapping
# ---------------------------------------------------------------------------


def test_f5_is_context_window_error_and_truncation() -> None:
    assert is_context_window_error(RuntimeError("context_length_exceeded")) is True
    assert is_context_window_error("maximum context length exceeded") is True
    assert is_context_window_error({"code": "prompt_too_long"}) is True
    assert is_context_window_error(RuntimeError("rate limit exceeded")) is False

    trunc_exc = UnexpectedModelBehavior(
        "Exceeded token limit before any response was generated"
    )
    assert is_response_truncation(trunc_exc) is True
    assert is_response_truncation(UnexpectedModelBehavior("bad output")) is False


def test_f5_api_backend_maps_truncation_and_context_window_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        req = Request(system="SYS", items=(Item(role="user", parts=(TextPart("go"),)),))

        class _TruncIter:
            async def __aenter__(self) -> "_TruncIter":
                raise UnexpectedModelBehavior(
                    "Exceeded token limit before any response was generated"
                )

            async def __aexit__(self, *_a: Any) -> bool:
                return False

        class _CtxIter:
            async def __aenter__(self) -> "_CtxIter":
                raise RuntimeError("maximum context length is 128000 tokens")

            async def __aexit__(self, *_a: Any) -> bool:
                return False

        backend = ApiBackend(model=TestModel())

        monkeypatch.setattr(
            "rpent.planner.driver.backends.api.Agent.iter",
            lambda self, **_kw: _TruncIter(),
        )
        gate.begin_turn(turn=1, next_cell_index=1)
        res_trunc = asyncio.run(backend.submit_turn(request=req, tools=gate))
        assert res_trunc.status == "no_code"
        assert res_trunc.metadata == {
            "finish_reason": "length",
            "no_code_reason": "response_truncated",
        }

        monkeypatch.setattr(
            "rpent.planner.driver.backends.api.Agent.iter",
            lambda self, **_kw: _CtxIter(),
        )
        gate.begin_turn(turn=2, next_cell_index=1)
        res_ctx = asyncio.run(backend.submit_turn(request=req, tools=gate))
        assert res_ctx.status == "token_window_exceeded"
    finally:
        policy.close()


def test_f5_codex_runtime_maps_context_window_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        state = _CodexTurnState()
        res_exc, _ = build_exception_result(
            state,
            RuntimeError("context_length_exceeded"),
            elapsed_s=0.1,
            timeout_s=10.0,
        )
        assert res_exc.status == "token_window_exceeded"

        state2 = _CodexTurnState(
            turn_finished=True,
            terminal_status="failed",
            turn_failed_msg="Prompt is too long for this model",
        )
        res_turn, _ = resolve_turn_result(
            state2, gate, elapsed_s=0.1, timeout_s=10.0, cancelled=False
        )
        assert res_turn.status == "token_window_exceeded"
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F4: _ToolGateToolset.call_tool cancellation drains and reaps worker
# ---------------------------------------------------------------------------


def test_f4_tool_gate_toolset_cancellation_drains_and_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        started = threading.Event()
        release = threading.Event()
        cancel_calls: list[str] = []

        def _slow_handle(_call: Any) -> Any:
            started.set()
            release.wait(timeout=5.0)
            return SimpleNamespace(
                content={"code": "tool_cancelled"}, is_error=True
            ), None

        def _fake_cancel_active_and_wait(timeout_s: float = 5.0) -> bool:
            cancel_calls.append(f"cancel:{timeout_s}")
            release.set()
            return True

        monkeypatch.setattr(gate, "handle", _slow_handle)
        monkeypatch.setattr(
            policy, "cancel_active_and_wait", _fake_cancel_active_and_wait
        )

        tool_def = ToolDefinition(
            name="python",
            description="py",
            parameters_json_schema={"type": "object"},
        )
        toolset = _ToolGateToolset(gate=gate, tool_defs=(tool_def,))
        ctx = RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            tool_call_id="call_1",
        )

        async def _run() -> None:
            task = asyncio.create_task(
                toolset.call_tool("python", {"code": "x = 1"}, ctx, None)  # type: ignore[arg-type]
            )
            await asyncio.to_thread(started.wait, 2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert cancel_calls == ["cancel:5.0"]
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F18: _build_tool_definitions substitute & thinking type normalization
# ---------------------------------------------------------------------------


def test_f18_substitute_and_thinking_type_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _TemplatedOpToolkit(_DummyToolkit):
        def _register_common_tools(self) -> None:
            super()._register_common_tools()
            self.add_tool(self.templated_op)

        @tool(readonly=True)
        def templated_op(self) -> ToolResult:
            """Dummy op."""
            return ToolResult(data={})

    monkeypatch.setattr(
        "rpent.planner.driver.policy_tools.OPERATOR_TOOLS",
        frozenset({"templated_op"}),
    )
    monkeypatch.setattr(
        "rpent.code_policy.toolkit.OPERATOR_TOOLS",
        frozenset({"templated_op"}),
    )
    robot = _TemplatedOpToolkit(tmp_path / "robot")
    robot._tools["templated_op"]._input_schema["description"] = "Dir={{output_dir}}"
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        defs = _build_tool_definitions(gate)
        op_def = next(d for d in defs if d.name == "templated_op")
        assert op_def.parameters_json_schema.get("description") == f"Dir={tmp_path}"
    finally:
        policy.close()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    backend = ApiBackend(
        model=AnthropicModel("claude-sonnet-4-5"),
        reasoning_effort="none",
        model_overrides=ModelRequestOverrides(
            extra_body={"thinking": {"type": " Disabled "}}
        ),
    )
    tool_choice, _ = backend._resolve_api_settings()
    assert tool_choice == "python"


# ---------------------------------------------------------------------------
# F6: can_retry before clamped_wall, cleanup_incomplete latch, finish/uncertain check
# ---------------------------------------------------------------------------


def test_f6_can_retry_checked_before_clamped_wall_halt() -> None:
    async def _run() -> None:
        async def _timeout_attempt(_: float | None) -> BackendTurnResult:
            await asyncio.sleep(0.46)
            return BackendTurnResult(
                status="error",
                error="TimeoutError: timed out",
                retryable=True,
            )

        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=0.5,
            started=time.monotonic(),
            max_retries=3,
            backoffs_s=(0.0,),
        )
        res, halt_reason, halt_detail, _, _ = await run_turn_with_retries(
            _timeout_attempt,
            budget=budget,
            turn=1,
            can_retry=lambda: False,
        )
        assert res is not None
        assert halt_reason is None
        assert halt_detail is None

    asyncio.run(_run())


def test_f6_driver_latches_cleanup_incomplete_and_checks_finish_before_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            trace_stats = None

            def validate_policy_tools(self, _pt: Any) -> None:
                return None

            def adapt_system_prompt(
                self, raw: str, *, has_operator_tools: bool = False
            ) -> str:
                return raw

            def attach_capture(self, _s: Any, _cid: str) -> None:
                return None

            async def submit_turn(
                self, *, request: Any, tools: Any, timeout_s: float | None = None
            ) -> BackendTurnResult:
                partial = BackendTurnResult(
                    status="token_window_exceeded",
                    metadata={"cleanup_incomplete": True},
                )
                raise InputTokenBudgetExceeded(
                    estimated_tokens=DEFAULT_MAX_INPUT_TOKENS + 1,
                    limit=DEFAULT_MAX_INPUT_TOKENS,
                    partial_result=partial,
                )

            def cancel(self) -> None:
                return None

            async def aclose(self) -> None:
                return None

        driver = ContextDriver(backend=_Backend())  # type: ignore[arg-type]
        res = driver.solve(
            system_prompt="SYS",
            user_message="USER",
            toolkit=policy,
            max_turns=1,
        )
        assert res.stop_reason == "token_window_exceeded"
        assert res.stop_info is not None
        assert res.stop_info["cleanup_complete"] is False
        assert res.stop_info["allow_new_session"] is False
    finally:
        policy.close()


def test_f6_driver_prefers_latched_finish_over_retry_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            trace_stats = None

            def validate_policy_tools(self, _pt: Any) -> None:
                return None

            def adapt_system_prompt(
                self, raw: str, *, has_operator_tools: bool = False
            ) -> str:
                return raw

            def attach_capture(self, _s: Any, _cid: str) -> None:
                return None

            async def submit_turn(
                self, *, request: Any, tools: Any, timeout_s: float | None = None
            ) -> BackendTurnResult:
                policy._terminal_finish_result = {
                    "_finish": True,
                    "success": True,
                    "summary": "done",
                }
                return BackendTurnResult(
                    status="error",
                    error="TimeoutError: timed out",
                    retryable=True,
                )

            def cancel(self) -> None:
                return None

            async def aclose(self) -> None:
                return None

        async def _fake_retries(*_a: Any, **_kw: Any) -> tuple[Any, ...]:
            await _a[0](1.0)
            return None, "wall_budget_exhausted", "exhausted", 0, 0

        monkeypatch.setattr(
            "rpent.planner.driver.driver.run_turn_with_retries", _fake_retries
        )
        driver = ContextDriver(backend=_Backend())  # type: ignore[arg-type]
        res = driver.solve(
            system_prompt="SYS",
            user_message="USER",
            toolkit=policy,
            max_turns=1,
        )
        assert res.stop_reason == "finish"
        assert res.finish_result is not None
        assert res.finish_result["summary"] == "done"
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F7: _execute_accepted_cell wall budget timeout
# ---------------------------------------------------------------------------


def test_f7_execute_accepted_cell_wall_timeout_halts_with_wall_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        driver = ContextDriver(
            backend=ApiBackend(model=TestModel()), planner_timeout_s=0.1
        )
        state = driver._prepare_solve(policy_tools=policy, system_prompt="SYS")
        state.gate.begin_turn(turn=1, next_cell_index=1)
        state.gate.accepted_code = "x = 1"

        async def _slow_exec(*_a: Any, **_kw: Any) -> Any:
            await asyncio.sleep(5.0)
            return ToolResult(data={})

        monkeypatch.setattr(
            "rpent.planner.driver.driver._execute_python_cell_safely", _slow_exec
        )
        asyncio.run(
            driver._execute_accepted_cell(
                state,
                policy,
                BackendTurnResult(code="x = 1", status="completed"),
            )
        )
        assert state.done is True
        assert state.stop_reason == "wall_budget_exhausted"
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F17: effective_system_prompt & total_cached_input_tokens
# ---------------------------------------------------------------------------


def test_f17_effective_system_prompt_and_total_cached_input_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        calls: list[tuple[str, bool]] = []

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            trace_stats = None

            def validate_policy_tools(self, _pt: Any) -> None:
                return None

            def adapt_system_prompt(
                self, raw: str, *, has_operator_tools: bool = False
            ) -> str:
                calls.append((raw, has_operator_tools))
                return f"{raw}::adapted"

            def attach_capture(self, _s: Any, _cid: str) -> None:
                return None

            async def submit_turn(
                self, *, request: Any, tools: Any, timeout_s: float | None = None
            ) -> BackendTurnResult:
                return BackendTurnResult(status="cancelled")

            def cancel(self) -> None:
                return None

            async def aclose(self) -> None:
                return None

        driver = ContextDriver(backend=_Backend())  # type: ignore[arg-type]
        eff = driver.effective_system_prompt("BASE_SYS", policy)
        assert eff.endswith("::adapted")
        assert len(calls) == 1

        state = driver._prepare_solve(policy_tools=policy, system_prompt="BASE_SYS")
        assert state.effective_system_prompt == eff
        assert len(calls) == 2

        state.accumulate_usage(
            BackendTurnResult(input_tokens=10, cached_input_tokens=42, output_tokens=5)
        )
        result = driver._finalize_result(state, policy)
        assert result.stats["cached_input_tokens"] == 42
        assert result.stats["total_cached_input_tokens"] == 42
    finally:
        policy.close()


# ---------------------------------------------------------------------------
# F2 & F3: Codex teardown_runtime_async MCP floor & run_turn external cancel
# ---------------------------------------------------------------------------


def test_f2_codex_teardown_gives_mcp_stop_bounded_floor(tmp_path: Path) -> None:
    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    stop_waits: list[float] = []

    class _SlowCodex:
        async def close(self) -> None:
            await asyncio.sleep(0.15)

    class _FakeMcp:
        is_running = True

        def stop(self, *, wait_s: float) -> None:
            stop_waits.append(wait_s)

    backend._codex = _SlowCodex()
    backend._mcp = _FakeMcp()  # type: ignore[assignment]
    ok = asyncio.run(backend.teardown_runtime_async(timeout_s=0.1))
    assert ok is False
    assert len(stop_waits) == 1
    assert stop_waits[0] >= 0.09


def test_f3_codex_run_turn_reraises_external_cancel_and_cleans_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        finished_calls: list[str] = []

        class _FakeCapture:
            finished = False

            def finish(self, status: str) -> None:
                self.finished = True
                finished_calls.append(status)

        gate.accepted_tool_capture = _FakeCapture()
        backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)

        stream_started = asyncio.Event()

        class _FakeTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self) -> AsyncIterator[Any]:
                stream_started.set()
                await asyncio.sleep(5.0)
                if False:
                    yield None

        class _FakeThread:
            id = "t1"

            async def turn(self, *_a: Any, **_kw: Any) -> _FakeTurn:
                return _FakeTurn()

        class _FakeCodex:
            async def thread_start(self, **_kw: Any) -> _FakeThread:
                return _FakeThread()

        async def _fake_ensure(*_a: Any, **_kw: Any) -> Any:
            return _FakeCodex()

        monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

        async def _run() -> None:
            task = asyncio.create_task(
                backend.run_turn(
                    base_instructions="SYS",
                    turn_input=[{"type": "text", "text": "go"}],
                    tools=gate,
                )
            )
            await stream_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert backend._needs_reset is True
        assert finished_calls == ["cancelled"]
        assert gate.accepted_tool_capture is None
    finally:
        policy.close()
