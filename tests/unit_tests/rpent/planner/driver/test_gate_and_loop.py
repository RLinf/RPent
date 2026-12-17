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

"""Contract tests for ``_ToolGate`` and ``ContextDriver`` loop semantics."""

from __future__ import annotations

import asyncio
import queue
import time
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.dashboard.events import TranscriptEvent, UsageEvent
from rpent.planner.base import PlannerCancellation
from rpent.planner.context.types import ToolCallPart
from rpent.planner.driver._types import BackendTurnResult
from rpent.planner.driver.driver import ContextDriver
from rpent.planner.driver.gate import _ToolGate, validate_program
from rpent.tools.base import ToolResult

from .conftest import DummyRobotToolkit, ScriptedBackend, make_policy_tools


class _RecordingSink:
    enabled = True

    def __init__(self) -> None:
        self.events: list[Any] = []

    def emit(self, event: Any) -> None:
        self.events.append(event)


def test_validate_program_and_tool_gate_single_cell_invariants(
    unsandboxed_worker: Path,
) -> None:
    assert validate_program({"code": "x = 1"}) == "x = 1"
    for bad, exc_type in (
        ("not_dict", ValueError),
        ({}, ValueError),
        ({"code": "x=1", "extra": 2}, ValueError),
        ({"code": 123}, TypeError),
        ({"code": ""}, ValueError),
        ({"code": "a" * (MAX_SOURCE_BYTES + 1)}, ValueError),
        ({"code": "def broken(:"}, SyntaxError),
    ):
        with pytest.raises(exc_type):
            validate_program(bad)

    tools = make_policy_tools(unsandboxed_worker / "gate")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)

        # Unknown tool is rejected without closing gate.
        unknown, end = gate.handle(ToolCallPart("c0", "unknown", {}))
        assert unknown.is_error and end is False

        # Syntax error is rejected and keeps gate open.
        bad_res, end = gate.handle(ToolCallPart("c1", "python", {"code": "if:"}))
        assert bad_res.is_error and end is False and gate.accepted_cell is None

        # Valid submission closes the gate and ends turn; second call is rejected.
        ok_res, end = gate.handle(ToolCallPart("c2", "python", {"code": "x = 1"}))
        assert not ok_res.is_error and end is True
        assert gate.accepted_code == "x = 1"

        dup_res, end2 = gate.handle(ToolCallPart("c3", "python", {"code": "x = 2"}))
        assert dup_res.is_error and end2 is False
    finally:
        tools.close()


def test_driver_multi_turn_finish_usage_events_and_stats(
    unsandboxed_worker: Path,
) -> None:
    robot = DummyRobotToolkit()
    tools = make_policy_tools(unsandboxed_worker / "happy", robot)
    sink = _RecordingSink()
    backend = ScriptedBackend(
        [
            BackendTurnResult(
                code="x = 10\nrobo.move(dx=0.2)",
                input_tokens=100,
                cached_input_tokens=20,
                output_tokens=30,
                requests=1,
                assistant_text="first move",
            ),
            BackendTurnResult(
                code="robo.move(dx=x / 100)\nrobo.finish(status='done', summary='all set')",
                input_tokens=150,
                cached_input_tokens=80,
                output_tokens=40,
                requests=1,
            ),
        ]
    )
    try:
        driver = ContextDriver(backend, dashboard_events=sink)
        res = driver.solve(
            system_prompt="Rules.",
            user_message="Move and finish.",
            toolkit=tools,
            max_turns=5,
        )
    finally:
        tools.close()

    assert backend.closed is True
    assert robot.moves == [0.2, 0.1]
    assert res.stop_reason == "finish"
    assert res.finish_result == {
        "_finish": True,
        "status": "done",
        "summary": "all set",
    }
    assert res.error is None
    assert res.stats["cells_executed"] == 2
    assert res.stats["act_calls"] == 3
    assert res.stats["input_tokens"] == 250
    assert res.stats["cached_input_tokens"] == 100
    assert res.stats["output_tokens"] == 70
    assert res.stop_info["category"] == "finish"
    assert res.stop_info["execution_certain"] is True
    assert res.stop_info["cleanup_complete"] is True
    assert any(isinstance(e, UsageEvent) for e in sink.events)
    assert any(isinstance(e, TranscriptEvent) for e in sink.events)


def test_driver_stop_reasons_budget_no_code_overflow_and_errors(
    unsandboxed_worker: Path,
) -> None:
    # 1. max_turns reached -> tool_limit.
    tools1 = make_policy_tools(unsandboxed_worker / "limit")
    try:
        res1 = ContextDriver(
            ScriptedBackend([BackendTurnResult(code="robo.move(dx=0.1)")] * 3)
        ).solve(system_prompt="Rules.", user_message="Go.", toolkit=tools1, max_turns=2)
    finally:
        tools1.close()
    assert res1.stop_reason == "tool_limit" and res1.stats["cells_executed"] == 2

    # 2. Repeated no_code exhausts max_no_code_retries -> no_code_budget.
    tools2 = make_policy_tools(unsandboxed_worker / "nocode")
    try:
        res2 = ContextDriver(
            ScriptedBackend(
                [BackendTurnResult(status="no_code", assistant_text="just thinking")]
                * 4
            ),
            max_no_code_retries=1,
        ).solve(system_prompt="Rules.", user_message="Go.", toolkit=tools2, max_turns=5)
    finally:
        tools2.close()
    assert res2.stop_reason == "no_code_budget"
    assert res2.error is None

    # 3. Context window exceeded before submit -> token_window_exceeded.
    tools3 = make_policy_tools(unsandboxed_worker / "window")
    try:
        res3 = ContextDriver(ScriptedBackend([]), context_window=5).solve(
            system_prompt="Very long system prompt " * 5,
            user_message="Task",
            toolkit=tools3,
            max_turns=3,
        )
    finally:
        tools3.close()
    assert res3.stop_reason == "token_window_exceeded" and res3.error is None

    # 4. Invalid submission & non-retryable error & aclose failure.
    tools4 = make_policy_tools(unsandboxed_worker / "err")
    try:
        res4 = ContextDriver(
            ScriptedBackend(
                [BackendTurnResult(status="invalid_submission", error="bad syntax")],
                aclose_error=RuntimeError("close boom"),
            )
        ).solve(system_prompt="Rules.", user_message="Go.", toolkit=tools4, max_turns=3)
    finally:
        tools4.close()
    assert res4.stop_reason == "model_returned_without_code"
    assert res4.stop_info["cleanup_complete"] is False
    assert res4.stop_info["allow_new_session"] is False


def test_driver_handles_native_finish_uncertain_state_and_cancellations(
    unsandboxed_worker: Path,
) -> None:
    # 1. Native finish returned during observation halts before model call.
    fin_robot = DummyRobotToolkit(
        observe_hook=lambda: ToolResult(
            data={"_finish": True, "status": "success", "summary": "native"}
        )
    )
    tools1 = make_policy_tools(unsandboxed_worker / "native", fin_robot)
    backend1 = ScriptedBackend([])
    try:
        res1 = ContextDriver(backend1).solve(
            system_prompt="Rules.", user_message="Go.", toolkit=tools1, max_turns=3
        )
    finally:
        tools1.close()
    assert res1.stop_reason == "native_task_success" and backend1.requests_seen == []

    # 2. External PlannerCancellation & input_queue /interrupt cancel cleanly.
    tools2 = make_policy_tools(unsandboxed_worker / "cancel")
    in_q: queue.Queue[str | None] = queue.Queue()
    in_q.put("/interrupt")

    async def _slow_turn(**kwargs: Any) -> BackendTurnResult:
        await asyncio.sleep(5.0)
        return BackendTurnResult(code="x = 1")

    backend2 = ScriptedBackend([_slow_turn])
    try:
        res2 = ContextDriver(backend2).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools2,
            max_turns=3,
            input_queue=in_q,
            cancellation=PlannerCancellation(),
        )
    finally:
        tools2.close()
    assert res2.stop_reason == "cancelled"
    assert res2.stop_info["process_interrupted"] is True
    assert backend2.cancelled is True

    # 3. Wall budget exhausted halts cleanly.
    tools3 = make_policy_tools(unsandboxed_worker / "wall")
    try:
        driver3 = ContextDriver(
            ScriptedBackend([BackendTurnResult(code="time.sleep(0.05)")] * 5),
            planner_timeout_s=0.01,
        )
        time.sleep(0.02)
        res3 = driver3.solve(
            system_prompt="Rules.", user_message="Go.", toolkit=tools3, max_turns=5
        )
    finally:
        tools3.close()
    assert res3.stop_reason in {"wall_budget_exhausted", "retry_wall_budget_exhausted"}


def test_driver_rejects_non_stateless_toolkit(unsandboxed_worker: Path) -> None:
    robot = DummyRobotToolkit()
    with pytest.raises(TypeError, match="StatelessCodePolicyTools"):
        ContextDriver(ScriptedBackend([])).solve(
            system_prompt="Rules.", user_message="Go.", toolkit=robot, max_turns=1
        )


def test_driver_stats_parity_clean_epoch_gate_capture_and_watcher_prefix(
    unsandboxed_worker: Path,
) -> None:
    import subprocess
    import threading
    from types import SimpleNamespace

    from rpent.code_policy.runtime import CodeSession
    from rpent.planner.driver._watchers import (
        _start_input_queue_watcher,
        _stop_watcher,
    )

    # 1. Clean non-finish run reports total_input_tokens/total_output_tokens/turns_used & namespace_epoch=0.
    tools = make_policy_tools(unsandboxed_worker / "stats_parity")
    try:
        backend = ScriptedBackend(
            [
                BackendTurnResult(
                    code="x = 1",
                    input_tokens=111,
                    cached_input_tokens=22,
                    output_tokens=33,
                    requests=1,
                )
            ]
        )
        res = ContextDriver(backend).solve(
            system_prompt="Rules.", user_message="Go.", toolkit=tools, max_turns=1
        )
        assert res.stop_reason == "tool_limit"
        assert res.stats["total_input_tokens"] == 111
        assert res.stats["total_cached_input_tokens"] == 22
        assert res.stats["total_output_tokens"] == 33
        assert res.stats["turns_used"] == 1
        assert res.stats["namespace_epoch"] == 0

        # 2. attach_accepted_capture cancels stale handle immediately after abort.
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        gate._submit_python({"code": "x = 1"})
        gate.abort_accepted_capture()
        finished: list[str] = []
        fake_cap = SimpleNamespace(
            finished=False, finish=lambda status: finished.append(status)
        )
        gate.attach_accepted_capture(fake_cap, expected_turn=1)
        assert finished == ["cancelled"]
    finally:
        tools.close()

    # 3. Input queue watcher cancels on '/interrupt <message>' (prefix token match).
    cancelled = threading.Event()
    in_q: queue.Queue[str | None] = queue.Queue()
    in_q.put("/interrupt stop right now")
    w_stop, w_thread = _start_input_queue_watcher(
        in_q, stop_event=threading.Event(), on_cancel=cancelled.set
    )
    try:
        assert cancelled.wait(timeout=1.0)
    finally:
        _stop_watcher(w_stop, w_thread)

    # 4. CodeSession._reap survives a second TimeoutExpired and still clears _process & streams.
    closed_streams: list[str] = []

    class _FakeStream:
        def __init__(self, label: str) -> None:
            self.label = label

        def close(self) -> None:
            closed_streams.append(self.label)

    class _StubbornProc:
        pid = 999999
        stdin = _FakeStream("stdin")
        stdout = _FakeStream("stdout")
        killed = False

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(cmd="python", timeout=timeout or 1.0)

        def kill(self) -> None:
            self.killed = True

    session = CodeSession(
        workspace=unsandboxed_worker / "reap_test",
        tools=[],
        dispatch=lambda n, a: None,
    )
    proc = _StubbornProc()
    session._process = proc  # type: ignore[assignment]
    session._reap(proc)  # type: ignore[arg-type]
    assert proc.killed is True
    assert session._process is None
    assert closed_streams == ["stdin", "stdout"]
