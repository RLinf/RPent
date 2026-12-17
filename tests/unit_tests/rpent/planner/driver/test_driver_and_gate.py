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

"""Unit tests for ContextDriver, _ToolGate, and StatelessCodePolicyTools."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel

from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.history_first import HistoryFirstStrategy
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Capability,
    Decision,
    Request,
    TurnContext,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_INPUT_TOKENS,
    ContextCapabilityError,
    InputTokenBudgetExceeded,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.driver._types import _SolveState
from rpent.planner.driver.backends.api import ApiBackend
from rpent.planner.driver.driver import BackendTurnResult, ContextDriver
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.planner.driver.retry import _RetryBudget
from rpent.planner.stop import _ERROR_DETAIL_REASONS
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module


class _RobotWithOperator(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools(
            (self.observe, self.act, self.finish, self.request_operator_verdict)
        )

    def _register_common_tools(self) -> None:
        return None

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"step": 0})

    @tool
    def act(self, value: int = 1) -> ToolResult:
        return ToolResult(data={"value": value})

    @tool
    def finish(self, summary: str = "done") -> ToolResult:
        return ToolResult(data={"_finish": True, "success": True, "summary": summary})

    @tool(name="request_operator_verdict")
    def request_operator_verdict(self, note: str = "check") -> ToolResult:
        return ToolResult(
            data={"_finish": True, "success": True, "summary": f"verdict:{note}"}
        )


def _mock_session_execute(
    policy: CodePolicyTools, responses: list[dict[str, Any]]
) -> None:
    idx = 0

    def _exec(code: str, *, timeout_s: float) -> dict[str, Any]:
        nonlocal idx
        del code, timeout_s
        payload = dict(responses[idx])
        idx += 1
        payload.setdefault("cell", idx)
        payload.setdefault("namespace_epoch", 0)
        payload.setdefault("stdout", "")
        payload.setdefault("stderr", "")
        payload.setdefault("exception", None)
        payload.setdefault("interrupted", False)
        payload.setdefault("timed_out", False)
        payload.setdefault("namespace_reset", False)
        return payload

    policy._session.execute = _exec  # type: ignore[method-assign]


def test_code_policy_tools_single_cell_and_namespace_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
        exclude_tools=("observe", *OPERATOR_TOOLS),
    )
    try:
        _mock_session_execute(policy, [{"cell": 1}, {"cell": 2}])
        monkeypatch.setattr(
            type(policy._session),
            "namespace_vars",
            property(lambda _self: ["b_var", "a_var"]),
        )
        assert policy.namespace_vars == ("a_var", "b_var")

        res1 = policy.execute_tool("python", {"code": "x = 1"})
        assert res1.data["cell"] == 1

        res2 = policy.execute_tool("python", {"code": "x = 2"})
        assert res2.data["cell"] == 2
        assert policy.cancel_active_and_wait() is True
    finally:
        policy.close()


def test_tool_gate_enforces_single_cell_and_finish_latch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)

    class _ContinueStrategy(BaseContextStrategy):
        name = "always_continue"
        required_capability = Capability.PROMPT_ONLY

        def __init__(self) -> None:
            self.observed: list[tuple[str, bool]] = []

        def build_request(self, ctx: TurnContext) -> Request:
            del ctx
            return Request(
                system="SYS", items=(Item(role="user", parts=(TextPart("hi"),)),)
            )

        def on_tool_result(
            self, ctx: TurnContext, call: ToolCallPart, result: ToolResultPart
        ) -> Decision:
            del ctx
            self.observed.append((call.name, result.is_error))
            return Decision.CONTINUE

    strategy = _ContinueStrategy()
    gate = _ToolGate(policy, strategy=strategy)
    ctx = TurnContext(
        turn=1,
        task_prompt="task",
        system_prompt="SYS",
        events=None,  # type: ignore[arg-type]
        observation=None,
        namespace_epoch=0,
        namespace_vars=None,
        limits=None,  # type: ignore[arg-type]
        budget=None,  # type: ignore[arg-type]
        extra_instruction=None,
    )
    try:
        gate.begin_turn(turn=1, next_cell_index=1, ctx=ctx)

        # Invalid python payload is rejected with CONTINUE so model can retry.
        bad_result, bad_decision = gate.handle(
            ToolCallPart(call_id="c0", name="python", arguments={"code": ""})
        )
        assert bad_result.is_error is True
        assert bad_decision is Decision.CONTINUE
        assert len(gate.submission_attempts) == 1

        # Valid python payload is accepted and host forces END_TURN.
        ok_result, ok_decision = gate.handle(
            ToolCallPart(call_id="c1", name="python", arguments={"code": "x = 1"})
        )
        assert ok_result.is_error is False
        assert ok_decision is Decision.END_TURN
        assert gate.accepted_code == "x = 1"

        # Second python call in the same turn is rejected.
        dup_result, _ = gate.handle(
            ToolCallPart(call_id="c2", name="python", arguments={"code": "x = 2"})
        )
        assert dup_result.is_error is True

        # Operator tool with _finish=True executes, records ToolCallRecord, latches finish, and ends turn.
        gate.begin_turn(turn=2, next_cell_index=2, ctx=ctx)
        op_result, op_decision = gate.handle(
            ToolCallPart(
                call_id="c3",
                name="request_operator_verdict",
                arguments={"note": "ok"},
            )
        )
        assert op_result.is_error is False
        assert op_decision is Decision.END_TURN
        assert len(gate.operator_tool_calls) == 1
        assert gate.finish_result is not None

        # Further python calls after finish latch are rejected with END_TURN.
        after_result, after_decision = gate.handle(
            ToolCallPart(call_id="c4", name="python", arguments={"code": "x = 3"})
        )
        assert after_result.is_error is True
        assert after_decision is Decision.END_TURN
    finally:
        policy.close()


def test_context_driver_with_new_backend_protocol_and_capability_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)

    def _exec_finish(code: str, *, timeout_s: float) -> dict[str, Any]:
        del code, timeout_s
        policy._finish_result = {"_finish": True, "success": True, "summary": "done"}
        return {
            "cell": 1,
            "namespace_epoch": 0,
            "stdout": "",
            "stderr": "",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "finished": True,
        }

    policy._session.execute = _exec_finish  # type: ignore[method-assign]

    class _FullStrategy(BaseContextStrategy):
        name = "full_custom"
        required_capability = Capability.FULL

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(f"turn={ctx.turn}"),)),),
            )

    class _NewBackend:
        transport_name = "mock"
        model_name = "mock-model"
        submission_tool_name = "python"
        supports_operator_tools = False
        trace_stats = None

        def __init__(self, capability: Capability) -> None:
            self.capability = capability
            self.requests: list[Request] = []

        def validate_policy_tools(self, policy_tools: Any) -> None:
            del policy_tools

        def adapt_system_prompt(
            self, system_prompt: str, *, has_operator_tools: bool = False
        ) -> str:
            del has_operator_tools
            return system_prompt

        def attach_capture(self, env_state: Any, conversation_id: str) -> None:
            del env_state, conversation_id

        async def submit_turn(
            self,
            *,
            request: Request,
            tools: _ToolGate,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            del timeout_s
            self.requests.append(request)
            _, decision = tools.handle(
                ToolCallPart(
                    call_id="call_1",
                    name="python",
                    arguments={"code": "robo.finish()"},
                )
            )
            assert decision is Decision.END_TURN
            return BackendTurnResult(
                code=tools.accepted_code,
                requests=1,
            )

        def cancel(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

    try:
        # Incompatible capability raises ContextCapabilityError before running.
        low_driver = ContextDriver(
            _NewBackend(Capability.PROMPT_ONLY),
            strategy=_FullStrategy(),
            output_dir=tmp_path,
        )
        with pytest.raises(ContextCapabilityError):
            low_driver.solve(
                system_prompt="SYS",
                user_message="Task",
                toolkit=policy,
                max_turns=3,
            )

        # Compatible capability runs end-to-end.
        strat = _FullStrategy()
        backend = _NewBackend(Capability.FULL)
        driver = ContextDriver(backend, strategy=strat, output_dir=tmp_path)
        res = driver.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
        assert res.finish_result is not None
        assert len(backend.requests) == 1
    finally:
        policy.close()


def test_tool_gate_concurrent_python_calls_accept_only_one_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    gate = _ToolGate(policy)
    try:
        gate.begin_turn(turn=1, next_cell_index=1)
        n_threads = 4
        barrier = threading.Barrier(n_threads)
        outcomes: list[tuple[int, ToolResultPart, Decision]] = []
        outcomes_lock = threading.Lock()

        def _worker(idx: int) -> None:
            barrier.wait(timeout=5.0)
            result_part, decision = gate.handle(
                ToolCallPart(
                    call_id=f"c{idx}",
                    name="python",
                    arguments={"code": f"x = {idx}"},
                )
            )
            with outcomes_lock:
                outcomes.append((idx, result_part, decision))

        threads = [
            threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        accepted = [(i, r, d) for i, r, d in outcomes if not r.is_error]
        rejected = [(i, r, d) for i, r, d in outcomes if r.is_error]
        assert len(accepted) == 1
        assert len(rejected) == n_threads - 1

        acc_idx, acc_result, acc_decision = accepted[0]
        assert acc_result.content["accepted"] is True
        assert acc_decision is Decision.END_TURN
        assert gate.accepted_code == f"x = {acc_idx}"
        assert gate.end_turn_requested is True

        for _, rej_result, _ in rejected:
            assert rej_result.content["accepted"] is False
            assert "only one cell" in rej_result.content["error"].lower()

        # Subsequent sequential call in the same turn is also rejected.
        seq_result, _ = gate.handle(
            ToolCallPart(
                call_id="c_seq",
                name="python",
                arguments={"code": "x = 99"},
            )
        )
        assert seq_result.is_error is True
        assert seq_result.content["accepted"] is False
    finally:
        policy.close()


def test_context_driver_passes_output_dir_to_strategy_build_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)

    def _exec_finish(code: str, *, timeout_s: float) -> dict[str, Any]:
        del code, timeout_s
        policy._finish_result = {"_finish": True, "success": True, "summary": "done"}
        return {
            "cell": 1,
            "namespace_epoch": 0,
            "stdout": "",
            "stderr": "",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "finished": True,
        }

    policy._session.execute = _exec_finish  # type: ignore[method-assign]

    class _DebugDirStrategy(BaseContextStrategy):
        name = "debug_dir_custom"
        required_capability = Capability.FULL

        def __init__(self) -> None:
            self.seen_output_dirs: list[Path | None] = []

        def build_request(self, ctx: TurnContext) -> Request:
            self.seen_output_dirs.append(ctx.output_dir)
            assert ctx.output_dir is not None
            (ctx.output_dir / f"debug_turn_{ctx.turn}.txt").write_text(
                f"turn={ctx.turn}", encoding="utf-8"
            )
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(f"turn={ctx.turn}"),)),),
            )

    class _MockBackend:
        transport_name = "mock"
        model_name = "mock-model"
        capability = Capability.FULL
        submission_tool_name = "python"
        supports_operator_tools = False
        trace_stats = None

        def validate_policy_tools(self, policy_tools: Any) -> None:
            del policy_tools

        def adapt_system_prompt(
            self, system_prompt: str, *, has_operator_tools: bool = False
        ) -> str:
            del has_operator_tools
            return system_prompt

        def attach_capture(self, env_state: Any, conversation_id: str) -> None:
            del env_state, conversation_id

        async def submit_turn(
            self,
            *,
            request: Request,
            tools: _ToolGate,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            del request, timeout_s
            tools.handle(
                ToolCallPart(
                    call_id="call_1",
                    name="python",
                    arguments={"code": "robo.finish()"},
                )
            )
            return BackendTurnResult(code=tools.accepted_code, requests=1)

        def cancel(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

    strategy = _DebugDirStrategy()
    driver = ContextDriver(_MockBackend(), strategy=strategy, output_dir=tmp_path)
    try:
        res = driver.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert res.finish_result is not None
    assert strategy.seen_output_dirs == [tmp_path]
    assert (tmp_path / "debug_turn_1.txt").read_text(encoding="utf-8") == "turn=1"


def test_tool_gate_rejects_python_while_operator_tool_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from rpent.planner.driver.gate import _ToolGate
    from rpent.tools import ToolResult, tool

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    entered = threading.Event()
    release = threading.Event()

    @tool(name="request_scene_reset", readonly=False)
    def request_scene_reset() -> ToolResult:
        entered.set()
        release.wait(3.0)
        return ToolResult(data={"reset": True})

    robot.add_tool(request_scene_reset, replace=True)
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    gate = _ToolGate(policy)
    gate.begin_turn(turn=1, next_cell_index=1)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            op_fut = pool.submit(
                gate.handle,
                ToolCallPart(call_id="op_1", name="request_scene_reset", arguments={}),
            )
            assert entered.wait(3.0)
            py_res, py_decision = gate.handle(
                ToolCallPart(call_id="py_1", name="python", arguments={"code": "x = 1"})
            )
            assert py_res.is_error is True
            assert py_res.content["accepted"] is False
            assert "in flight" in py_res.content["error"]
            assert py_decision is Decision.CONTINUE
            assert gate.operator_tool_started is True
            release.set()
            op_res, _ = op_fut.result(timeout=3.0)
            assert op_res.is_error is False

        ok_res, ok_decision = gate.handle(
            ToolCallPart(call_id="py_2", name="python", arguments={"code": "x = 1"})
        )
        assert ok_res.is_error is False
        assert ok_res.content["accepted"] is True
        assert ok_decision is Decision.END_TURN
    finally:
        release.set()
        policy.close()
        robot.close()


def test_tool_gate_unregistered_operator_tool_returns_unknown_without_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    gate = _ToolGate(policy)
    gate.begin_turn(turn=1, next_cell_index=1)
    try:
        res, decision = gate.handle(
            ToolCallPart(call_id="op_missing", name="request_scene_reset", arguments={})
        )
        assert res.is_error is True
        assert "unknown tool" in str(res.content).lower()
        assert decision is Decision.CONTINUE
        assert gate.operator_tool_started is False
        assert gate.operator_tool_calls == ()
    finally:
        policy.close()
        robot.close()


def test_tool_gate_rejects_parallel_operator_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    entered = threading.Event()
    release = threading.Event()

    @tool(name="request_scene_reset", readonly=False)
    def request_scene_reset() -> ToolResult:
        entered.set()
        release.wait(3.0)
        return ToolResult(data={"reset": True})

    robot.add_tool(request_scene_reset, replace=True)
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    gate = _ToolGate(policy)
    gate.begin_turn(turn=1, next_cell_index=1)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            op_fut = pool.submit(
                gate.handle,
                ToolCallPart(call_id="op_1", name="request_scene_reset", arguments={}),
            )
            assert entered.wait(3.0)
            dup_res, dup_decision = gate.handle(
                ToolCallPart(call_id="op_2", name="request_scene_reset", arguments={})
            )
            assert dup_res.is_error is True
            assert "in flight" in str(dup_res.content).lower()
            assert dup_decision is Decision.CONTINUE
            release.set()
            op_res, _ = op_fut.result(timeout=3.0)
            assert op_res.is_error is False
            assert len(gate.operator_tool_calls) == 1
    finally:
        release.set()
        policy.close()
        robot.close()


def test_retry_wall_budget_exhausted_populates_error_msg() -> None:
    assert "retry_wall_budget_exhausted" in _ERROR_DETAIL_REASONS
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


def test_driver_latches_cleanup_incomplete_and_checks_finish_before_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            supports_operator_tools = False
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
        robot.close()


def test_driver_prefers_latched_finish_over_retry_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            supports_operator_tools = False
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
        robot.close()


def test_execute_accepted_cell_wall_timeout_halts_with_wall_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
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
        robot.close()


def test_effective_system_prompt_and_total_cached_input_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        calls: list[tuple[str, bool]] = []

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = HistoryFirstStrategy.required_capability
            supports_operator_tools = False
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
        robot.close()


def test_driver_effective_system_prompt_respects_supports_operator_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.driver.backends.codex import CodexTextBackend
    from rpent.prompt.stateless_code import (
        COMPLETION_AND_SCORING,
        COMPLETION_AND_SCORING_WITH_OPERATOR_TOOLS,
        TURN_MODEL,
        TURN_MODEL_WITH_OPERATOR_TOOLS,
    )

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert bool(policy.operator_tools()) is True

        raw_with_op_guidance = (
            f"{TURN_MODEL_WITH_OPERATOR_TOOLS}\n\n"
            f"{COMPLETION_AND_SCORING_WITH_OPERATOR_TOOLS}"
        )

        # CodexTextBackend has supports_operator_tools=False -> operator guidance omitted.
        codex_driver = ContextDriver(
            backend=CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
        )
        codex_prompt = codex_driver.effective_system_prompt(
            raw_with_op_guidance, policy
        )
        assert TURN_MODEL_WITH_OPERATOR_TOOLS not in codex_prompt
        assert COMPLETION_AND_SCORING_WITH_OPERATOR_TOOLS not in codex_prompt
        assert "top-level operator tools" not in codex_prompt
        assert "tools.mcp__rpent__python(code=...)" in codex_prompt
        assert COMPLETION_AND_SCORING in codex_prompt

        # ApiBackend has supports_operator_tools=True -> operator guidance preserved.
        api_driver = ContextDriver(backend=ApiBackend(model=TestModel()))
        api_prompt = api_driver.effective_system_prompt(
            f"{TURN_MODEL}\n\n{COMPLETION_AND_SCORING}", policy
        )
        assert TURN_MODEL_WITH_OPERATOR_TOOLS in api_prompt
        assert COMPLETION_AND_SCORING_WITH_OPERATOR_TOOLS in api_prompt
    finally:
        policy.close()
        robot.close()


def test_driver_supports_minimal_protocol_strategy_without_optional_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.context.strategy import StrategyDefaults

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _RobotWithOperator(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        class _MinimalProtocolStrategy:
            name = "minimal_protocol"
            required_capability = Capability.FULL
            defaults = StrategyDefaults()
            tool_results_seen: list[str] = []

            def build_request(self, ctx: TurnContext) -> Request:
                return Request(
                    system=ctx.system_prompt,
                    items=(
                        Item(
                            role="user",
                            parts=(TextPart(text=ctx.task_prompt),),
                        ),
                    ),
                )

            def on_tool_result(
                self,
                ctx: TurnContext,
                call: ToolCallPart,
                result: ToolResultPart,
            ) -> Decision:
                del ctx, result
                self.tool_results_seen.append(call.name)
                return Decision.END_TURN

        class _Backend:
            transport_name = "fake"
            submission_tool_name = "python"
            model_name = "fake-model"
            capability = Capability.FULL
            supports_operator_tools = False
            trace_stats = None

            def __init__(self, *, raise_overflow: bool) -> None:
                self.raise_overflow = raise_overflow

            def validate_policy_tools(self, _pt: Any) -> None:
                return None

            def adapt_system_prompt(
                self, raw: str, *, has_operator_tools: bool = False
            ) -> str:
                del has_operator_tools
                return raw

            def attach_capture(self, _s: Any, _cid: str) -> None:
                return None

            async def submit_turn(
                self, *, request: Any, tools: Any, timeout_s: float | None = None
            ) -> BackendTurnResult:
                del request, timeout_s
                if self.raise_overflow:
                    raise InputTokenBudgetExceeded(
                        estimated_tokens=DEFAULT_MAX_INPUT_TOKENS + 1,
                        limit=DEFAULT_MAX_INPUT_TOKENS,
                    )
                _res, decision = tools.handle(
                    ToolCallPart(
                        call_id="c1",
                        name="python",
                        arguments={"code": "x = 1"},
                    )
                )
                assert decision is Decision.END_TURN
                return BackendTurnResult(status="completed", code="x = 1")

            def cancel(self) -> None:
                return None

            async def aclose(self) -> None:
                return None

        _mock_session_execute(policy, [{"stdout": "ok"}])
        strategy = _MinimalProtocolStrategy()
        assert not hasattr(strategy, "adapt_system_prompt")
        assert not hasattr(strategy, "next_overflow_window")

        ok_driver = ContextDriver(
            backend=_Backend(raise_overflow=False),  # type: ignore[arg-type]
            strategy=strategy,  # type: ignore[arg-type]
        )
        assert ok_driver.effective_system_prompt("BASE_SYS", policy) == "BASE_SYS"
        ok_res = ok_driver.solve(
            system_prompt="BASE_SYS",
            user_message="USER",
            toolkit=policy,
            max_turns=1,
        )
        assert ok_res.stop_reason == "tool_limit"
        assert strategy.tool_results_seen == ["python"]

        overflow_driver = ContextDriver(
            backend=_Backend(raise_overflow=True),  # type: ignore[arg-type]
            strategy=strategy,  # type: ignore[arg-type]
        )
        overflow_res = overflow_driver.solve(
            system_prompt="BASE_SYS",
            user_message="USER",
            toolkit=policy,
            max_turns=1,
        )
        assert overflow_res.stop_reason == "token_window_exceeded"
    finally:
        policy.close()
        robot.close()
