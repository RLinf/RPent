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

import threading
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Capability,
    Decision,
    Request,
    TurnContext,
)
from rpent.planner.context.types import (
    ContextCapabilityError,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.driver.driver import BackendTurnResult, ContextDriver
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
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
