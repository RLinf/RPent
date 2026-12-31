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

"""Contract tests for ``_ToolGate`` and ``StatelessPlanner`` loop semantics."""

from __future__ import annotations

import asyncio
import queue
from contextlib import contextmanager as _contextmanager
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.dashboard.events import TranscriptEvent, UsageEvent
from rpent.planner.base import PlannerCancellation
from rpent.planner.context.types import ToolCallPart
from rpent.planner.stateless._types import BackendTurnResult
from rpent.planner.stateless.gate import _ToolGate, validate_program
from rpent.planner.stateless.planner import StatelessPlanner
from rpent.tools.base import ToolResult

from .conftest import (
    DummyRobotToolkit,
    ScriptedBackend,
    install_fake_codex,
    make_policy_tools,
)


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
                code="memo['dx'] = 0.1\nrobo.move(dx=0.2)",
                input_tokens=100,
                cached_input_tokens=20,
                output_tokens=30,
                requests=1,
                assistant_text="first move",
            ),
            BackendTurnResult(
                code="robo.move(dx=memo['dx'])\nrobo.finish(status='done', summary='all set')",
                input_tokens=150,
                cached_input_tokens=80,
                output_tokens=40,
                requests=1,
            ),
        ]
    )
    try:
        driver = StatelessPlanner(backend, dashboard_events=sink)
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
        res1 = StatelessPlanner(
            ScriptedBackend([BackendTurnResult(code="robo.move(dx=0.1)")] * 3)
        ).solve(system_prompt="Rules.", user_message="Go.", toolkit=tools1, max_turns=2)
    finally:
        tools1.close()
    assert res1.stop_reason == "tool_limit" and res1.stats["cells_executed"] == 2

    # 2. Repeated no_code exhausts max_no_code_retries -> no_code_budget.
    tools2 = make_policy_tools(unsandboxed_worker / "nocode")
    try:
        res2 = StatelessPlanner(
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
        res3 = StatelessPlanner(ScriptedBackend([]), context_window=5).solve(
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
        res4 = StatelessPlanner(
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
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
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
        res1 = StatelessPlanner(backend1).solve(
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
        res2 = StatelessPlanner(backend2).solve(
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

    # 3. Wall budget exhausted halts deterministically without sleeping races.
    now = [100.0]
    monkeypatch.setattr(
        "rpent.planner.stateless.planner.time.monotonic", lambda: now[0]
    )
    monkeypatch.setattr("rpent.planner.stateless.retry.time.monotonic", lambda: now[0])

    def _advance_clock(**kwargs: Any) -> BackendTurnResult:
        kwargs["tools"]._submit_python({"code": "x = 1"})
        now[0] += 5.0
        return BackendTurnResult(code="x = 1")

    tools3 = make_policy_tools(unsandboxed_worker / "wall")
    try:
        driver3 = StatelessPlanner(
            ScriptedBackend([_advance_clock, BackendTurnResult(code="y = 2")]),
            planner_timeout_s=1.0,
        )
        res3 = driver3.solve(
            system_prompt="Rules.", user_message="Go.", toolkit=tools3, max_turns=5
        )
    finally:
        tools3.close()
    assert res3.stop_reason == "wall_budget_exhausted"


def test_driver_rejects_non_stateless_toolkit(unsandboxed_worker: Path) -> None:
    robot = DummyRobotToolkit()
    with pytest.raises(TypeError, match="StatelessCodePolicyTools"):
        StatelessPlanner(ScriptedBackend([])).solve(
            system_prompt="Rules.", user_message="Go.", toolkit=robot, max_turns=1
        )


def test_driver_stats_parity_clean_epoch_gate_capture_and_watcher_prefix(
    unsandboxed_worker: Path,
) -> None:
    import threading
    from types import SimpleNamespace

    from rpent.planner.stateless._watchers import (
        _start_input_queue_watcher,
        _stop_watcher,
    )

    # 1. Clean non-finish run reports total_input_tokens/total_output_tokens/turns_used.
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
        res = StatelessPlanner(backend).solve(
            system_prompt="Rules.", user_message="Go.", toolkit=tools, max_turns=1
        )
        assert res.stop_reason == "tool_limit"
        assert res.stats["total_input_tokens"] == 111
        assert res.stats["total_cached_input_tokens"] == 22
        assert res.stats["total_output_tokens"] == 33
        assert res.stats["turns_used"] == 1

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

    # 4. execution_uncertain halts with execution_state_unknown and execution_certain=False.
    uncertain_tools = make_policy_tools(unsandboxed_worker / "uncertain")
    try:
        uncertain_tools._execution_uncertain = True
        uncertain_backend = ScriptedBackend([BackendTurnResult(code="x = 1")])
        res_u = StatelessPlanner(uncertain_backend).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=uncertain_tools,
            max_turns=3,
        )
        assert res_u.stop_reason == "execution_state_unknown"
        assert res_u.stop_info["execution_certain"] is False
        assert res_u.stop_info["allow_new_session"] is False
        assert uncertain_backend.requests_seen == []
    finally:
        uncertain_tools.close()

    # 5. dashboard_interaction background watcher wakes asynchronously, claims interrupt,
    #    cancels an in-flight turn, completes interrupt, and seals.
    import threading

    dash_events: list[str] = []
    interrupt_ready = threading.Event()

    class _FakeDashboardInteraction:
        planner_activity = "idle"
        interaction_version = 1
        task_replacement_requested = False

        def __init__(self) -> None:
            self._claimed = False

        def set_planner_activity(self, activity: str, *, accepting_input: bool) -> None:
            dash_events.append(f"activity:{activity}:{accepting_input}")

        def claim_interrupt_request(self) -> bool:
            if interrupt_ready.is_set() and not self._claimed:
                self._claimed = True
                dash_events.append("claimed")
                return True
            return False

        def wait_for_interaction_change(self, version: int, *, timeout: float) -> int:
            if interrupt_ready.wait(timeout=timeout):
                return version + 1
            return version

        def complete_interrupt(self, *, error: str | None = None) -> None:
            dash_events.append(f"complete_interrupt:{error}")

        def seal_interaction(self) -> None:
            dash_events.append("sealed")

    async def _blocking_turn(**kwargs: Any) -> BackendTurnResult:
        interrupt_ready.set()
        await asyncio.sleep(5.0)
        return BackendTurnResult(code="x = 1")

    dash_tools = make_policy_tools(unsandboxed_worker / "dash_cancel")
    try:
        res_d = StatelessPlanner(ScriptedBackend([_blocking_turn])).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=dash_tools,
            max_turns=3,
            dashboard_interaction=_FakeDashboardInteraction(),  # type: ignore[arg-type]
        )
        assert res_d.stop_reason == "cancelled"
        assert "claimed" in dash_events
        assert "complete_interrupt:None" in dash_events
        assert "sealed" in dash_events

        # 6. External CancelledError (e.g. SIGINT) propagates out of _solve after cleanup.
        ext_tools = make_policy_tools(unsandboxed_worker / "ext_cancel")
        ext_entered = asyncio.Event()

        async def _wait_for_sigint(**kwargs: Any) -> BackendTurnResult:
            ext_entered.set()
            await asyncio.sleep(10.0)
            return BackendTurnResult(code="x = 1")

        async def _run_ext_cancel() -> None:
            aclose_entered = asyncio.Event()
            release_aclose = asyncio.Event()

            class _SlowCloseBackend(ScriptedBackend):
                async def aclose(self) -> None:
                    aclose_entered.set()
                    await release_aclose.wait()
                    await super().aclose()

            ext_planner = StatelessPlanner(_SlowCloseBackend([_wait_for_sigint]))
            task = asyncio.create_task(
                ext_planner._solve(
                    prompt="Go.",
                    policy_tools=ext_tools,
                    max_turns=2,
                    system_prompt="Rules.",
                    input_queue=None,
                    dashboard_interaction=None,
                    cancellation=PlannerCancellation(),
                )
            )
            await ext_entered.wait()
            task.cancel()
            await aclose_entered.wait()
            # A second external cancel during cleanup still drains aclose and propagates.
            task.cancel()
            release_aclose.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        try:
            asyncio.run(_run_ext_cancel())
        finally:
            ext_tools.close()
    finally:
        dash_tools.close()

    # 7. Truncated no-code retries propagate stop_reason='response_truncated'
    # using fresh policy_tools so subtests 5/6 cannot contaminate state.
    trunc_tools = make_policy_tools(unsandboxed_worker / "trunc_retry")
    try:
        trunc_res = StatelessPlanner(
            ScriptedBackend(
                [
                    BackendTurnResult(
                        status="no_code",
                        error="truncated",
                        metadata={"no_code_reason": "response_truncated"},
                    )
                ]
                * 4
            ),
            max_no_code_retries=1,
        ).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=trunc_tools,
            max_turns=3,
        )
        assert trunc_res.stop_reason == "response_truncated"
    finally:
        trunc_tools.close()


@_contextmanager
def _patched_tools(root: Path):
    tools = make_policy_tools(root)
    orig_exec, orig_cancel = tools.execute_tool, tools.cancel_active_and_wait
    try:
        yield tools
    finally:
        tools.execute_tool = orig_exec  # type: ignore[method-assign]
        tools.cancel_active_and_wait = orig_cancel  # type: ignore[method-assign]
        tools.close()


def test_cancel_drain_error_during_cell_preserves_cancelled(
    unsandboxed_worker: Path,
) -> None:
    import threading

    with _patched_tools(unsandboxed_worker / "cell_cancel_drain_err") as tools:
        entered, release = threading.Event(), threading.Event()
        cancellation = PlannerCancellation()

        def _blocking_exec(name: str, args: dict[str, Any]) -> ToolResult:
            entered.set()
            release.wait(timeout=5.0)
            return ToolResult(data={})

        def _failing_cancel() -> None:
            release.set()
            tools._execution_uncertain = True
            raise RuntimeError("drain boom")

        canceller = threading.Thread(
            target=lambda: entered.wait(timeout=5.0) and cancellation.cancel(),
            daemon=True,
        )
        try:
            tools.execute_tool = _blocking_exec  # type: ignore[method-assign]
            tools.cancel_active_and_wait = _failing_cancel  # type: ignore[method-assign]
            canceller.start()
            res = StatelessPlanner(
                ScriptedBackend([BackendTurnResult(code="x = 1")])
            ).solve(
                system_prompt="Rules.",
                user_message="Go.",
                toolkit=tools,
                max_turns=2,
                cancellation=cancellation,
            )
            assert res.stop_reason == "cancelled"
            assert res.stop_info["cleanup_complete"] is False
            assert res.stop_info["execution_certain"] is False
            assert res.stop_info["allow_new_session"] is False
        finally:
            release.set()
            canceller.join(timeout=2.0)


def test_cleanup_solve_marks_incomplete_when_cancel_active_and_wait_fails(
    unsandboxed_worker: Path,
) -> None:
    dash_errors: list[tuple[str, str | None]] = []

    from types import SimpleNamespace

    dash = SimpleNamespace(
        planner_activity="busy",
        task_replacement_requested=True,
        complete_interrupt=lambda *, error=None: dash_errors.append(
            ("interrupt", error)
        ),
        complete_task_replacement=lambda *, error=None: dash_errors.append(
            ("replacement", error)
        ),
        seal_interaction=lambda: dash_errors.append(("seal", None)),
    )

    with _patched_tools(unsandboxed_worker / "cleanup_incomplete") as tools:

        def _failing_cancel() -> None:
            raise RuntimeError("drain boom")

        tools.cancel_active_and_wait = _failing_cancel  # type: ignore[method-assign]
        planner = StatelessPlanner(ScriptedBackend([]))
        state = planner._prepare_solve(policy_tools=tools, system_prompt="Rules.")
        state.interrupt_claimed = True
        asyncio.run(planner._cleanup_solve(state, tools, dash))  # type: ignore[arg-type]
        assert state.cleanup_complete is False
        assert dash_errors == [
            ("interrupt", "RuntimeError: drain boom"),
            ("replacement", "RuntimeError: drain boom"),
        ]
        res = planner._finalize_result(state, tools)
        assert res.stop_info["cleanup_complete"] is False
        assert res.stop_info["allow_new_session"] is False


def test_execute_python_cell_safely_calls_on_cleanup_error_on_cancel_error(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from rpent.planner.stateless import policy_tools as policy_tools_mod

    with _patched_tools(unsandboxed_worker / "cell_drain_cancel") as tools:
        entered, release, errors = asyncio.Event(), threading.Event(), []
        loop: asyncio.AbstractEventLoop

        async def _cancelling_drain(_fn: Any) -> None:
            release.set()
            raise asyncio.CancelledError

        async def _run() -> None:
            nonlocal loop
            loop = asyncio.get_running_loop()
            tools.execute_tool = lambda _n, _a: (
                loop.call_soon_threadsafe(entered.set),
                release.wait(timeout=2.0),
                ToolResult(data={}),
            )[2]  # type: ignore[method-assign]
            monkeypatch.setattr(policy_tools_mod, "cancel_and_wait", _cancelling_drain)
            task = asyncio.create_task(
                policy_tools_mod._execute_python_cell_safely(
                    tools, "x = 1", on_cleanup_error=lambda: errors.append(True)
                )
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        try:
            asyncio.run(_run())
            assert errors == [True]
        finally:
            release.set()


def test_readonly_interrupted_cell_halts_immediately_without_extra_turn(
    unsandboxed_worker: Path,
) -> None:
    """A readonly-interrupted cell halts cleanly via solve() without a second turn."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from rpent.tools.base import tool

    class _BlockingReadonlyRobot(DummyRobotToolkit):
        def __init__(self) -> None:
            self.entered = threading.Event()
            super().__init__()
            self.add_tool(self.wait_state)

        @tool(readonly=True)
        def wait_state(self) -> ToolResult:
            self.entered.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                self.raise_if_cancelled()
                time.sleep(0.01)
            raise RuntimeError("wait_state was not cancelled")

    robot = _BlockingReadonlyRobot()
    tools = make_policy_tools(unsandboxed_worker / "ro_interrupt", robot)
    backend = ScriptedBackend(
        [
            BackendTurnResult(code="robo.wait_state()"),
            BackendTurnResult(
                code="robo.finish(status='done', summary='should not run')"
            ),
        ]
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                StatelessPlanner(backend).solve,
                system_prompt="Rules.",
                user_message="Go.",
                toolkit=tools,
                max_turns=3,
            )
            assert robot.entered.wait(timeout=5.0)
            tools.cancel_active_and_wait()
            result = fut.result(timeout=10.0)

        assert tools.execution_uncertain is False
        assert result.stop_reason == "cancelled"
        assert result.stop_info is not None
        assert result.stop_info["execution_certain"] is True
        assert len(backend.requests_seen) == 1
        assert tools.finish_result is None
    finally:
        tools.close()


def test_interrupted_cell_emits_single_tool_result_and_usage_event(
    unsandboxed_worker: Path,
) -> None:
    import threading
    import time

    from rpent.tools.base import tool

    class _BlockingReadonlyRobot(DummyRobotToolkit):
        def __init__(self) -> None:
            self.entered = threading.Event()
            super().__init__()
            self.add_tool(self.wait_state)

        @tool(readonly=True)
        def wait_state(self) -> ToolResult:
            self.entered.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                self.raise_if_cancelled()
                time.sleep(0.01)
            raise RuntimeError("wait_state was not cancelled")

    sink = _RecordingSink()
    robot = _BlockingReadonlyRobot()
    tools = make_policy_tools(unsandboxed_worker / "cell_cancel_emit", robot)
    cancellation = PlannerCancellation()
    planner = StatelessPlanner(
        ScriptedBackend([BackendTurnResult(code="robo.wait_state()")]),
        dashboard_events=sink,
    )

    def _cancel_when_entered() -> None:
        if robot.entered.wait(timeout=5.0):
            cancellation.cancel()

    canceller = threading.Thread(target=_cancel_when_entered, daemon=True)
    try:
        canceller.start()
        res = planner.solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=2,
            cancellation=cancellation,
        )
        assert res.stop_reason == "cancelled"
        assert res.stats["tool_calls"] == 1
        tool_results = [
            ev
            for ev in sink.events
            if isinstance(ev, TranscriptEvent)
            and ev.payload.get("type") == "tool_result"
        ]
        usage_events = [ev for ev in sink.events if isinstance(ev, UsageEvent)]
        assert len(tool_results) == 1
        assert usage_events
        assert usage_events[-1].tool_calls == 1
    finally:
        canceller.join(timeout=2.0)
        tools.close()


def test_internal_cancel_during_api_repair_turn_preserves_usage(
    unsandboxed_worker: Path,
) -> None:
    import threading

    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    from rpent.planner.stateless.model_backends.api import ApiBackend

    calls = 0
    second_call_entered = threading.Event()

    async def _model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    PydanticToolCallPart(
                        tool_name="python",
                        args={"code": "def broken(:"},
                        tool_call_id="bad_1",
                    )
                ],
                usage=RequestUsage(input_tokens=11, output_tokens=7),
            )
        second_call_entered.set()
        await asyncio.sleep(10.0)
        return ModelResponse(parts=[])

    sink = _RecordingSink()
    tools = make_policy_tools(unsandboxed_worker / "api_repair_cancel")
    cancellation = PlannerCancellation()
    backend = ApiBackend(model=FunctionModel(_model), reasoning_effort="none")
    planner = StatelessPlanner(backend, dashboard_events=sink)

    def _cancel_on_repair() -> None:
        if second_call_entered.wait(timeout=5.0):
            cancellation.cancel()

    canceller = threading.Thread(target=_cancel_on_repair, daemon=True)
    try:
        canceller.start()
        res = planner.solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=2,
            cancellation=cancellation,
        )
        assert res.stop_reason == "cancelled"
        assert res.stats["input_tokens"] == 11
        assert res.stats["output_tokens"] == 7
        usage_events = [ev for ev in sink.events if isinstance(ev, UsageEvent)]
        assert usage_events
        assert usage_events[-1].inp == 11
        assert usage_events[-1].out == 7
    finally:
        canceller.join(timeout=2.0)
        tools.close()


def test_internal_cancel_during_codex_turn_preserves_usage_and_cleanup(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys
    import threading
    import types
    import urllib.request

    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover
        import tomli as tomllib

    from rpent.planner.stateless.model_backends.codex import CodexTextBackend

    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    usage_emitted = threading.Event()
    recorded: dict[str, list[Any]] = {}

    def _resolve_mcp_url() -> str:
        cfg = recorded["configs"][-1]
        for override in cfg.config_overrides or ():
            if isinstance(override, str) and override.startswith("mcp_servers="):
                parsed = tomllib.loads(override)
                return str(parsed["mcp_servers"]["rpent"]["url"])
        raise AssertionError("Codex config did not include rpent mcp_servers override")

    def _post_invalid_python_mcp_call(mcp_url: str, req_id: int) -> dict[str, Any]:
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": "python", "arguments": {"code": "def bad(:"}},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            mcp_url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    class _SlowUsageTurn:
        async def interrupt(self) -> None:
            raise TimeoutError("interrupt timed out")

        async def stream(self):
            yield types.SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={
                    "tokenUsage": {
                        "last": {
                            "inputTokens": 23,
                            "cachedInputTokens": 5,
                            "outputTokens": 13,
                        }
                    }
                },
            )
            # Submit 3 invalid cells over the real loopback MCP endpoint so Codex
            # hits the retry cap and sets cleanup_incomplete=True when interrupt()
            # times out, then block in post-interrupt drain until internal cancel.
            mcp_url = _resolve_mcp_url()
            for req_id in range(1, 4):
                body = await asyncio.to_thread(
                    _post_invalid_python_mcp_call, mcp_url, req_id
                )
                result_text = json.dumps(body)
                assert "SyntaxError" in result_text, (
                    f"expected SyntaxError from invalid MCP submission, got {body!r}"
                )
                yield types.SimpleNamespace(
                    method="item/completed",
                    payload={
                        "item": {
                            "type": "mcpToolCall",
                            "server": "rpent",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "def bad(:"},
                        }
                    },
                )
            # Reaching the next stream step proves codex already ran
            # _safe_interrupt() and set state.cleanup_incomplete = True.
            yield types.SimpleNamespace(method="item/delta", payload={})
            usage_emitted.set()
            await asyncio.sleep(10.0)

    recorded.update(install_fake_codex(monkeypatch, lambda *a: _SlowUsageTurn()))
    sink = _RecordingSink()
    tools = make_policy_tools(unsandboxed_worker / "codex_cancel_workdir")
    cancellation = PlannerCancellation()
    backend = CodexTextBackend(cwd=unsandboxed_worker / "codex_cwd")
    planner = StatelessPlanner(backend, dashboard_events=sink)

    def _cancel_after_usage() -> None:
        if usage_emitted.wait(timeout=5.0):
            cancellation.cancel()

    canceller = threading.Thread(target=_cancel_after_usage, daemon=True)
    try:
        canceller.start()
        res = planner.solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=2,
            cancellation=cancellation,
        )
        assert res.stop_reason == "cancelled"
        assert res.stop_info is not None
        assert res.stop_info["cleanup_complete"] is False
        assert res.stop_info["allow_new_session"] is False
        assert res.stats["input_tokens"] == 23
        assert res.stats["output_tokens"] == 13
        usage_events = [ev for ev in sink.events if isinstance(ev, UsageEvent)]
        assert usage_events
        assert usage_events[-1].inp == 23
        assert usage_events[-1].out == 13
    finally:
        canceller.join(timeout=2.0)
        asyncio.run(backend.aclose())
        tools.close()


def test_cell_cancelled_before_start_emits_tool_result_and_usage_event(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling an accepted cell before a record exists still pairs tool_result."""
    from rpent.planner.stateless import planner as planner_module

    sink = _RecordingSink()
    tools = make_policy_tools(unsandboxed_worker / "cell_cancel_before_start")
    cancellation = PlannerCancellation()
    planner = StatelessPlanner(
        ScriptedBackend([BackendTurnResult(code="x = 1")]),
        dashboard_events=sink,
    )

    async def _cancel_before_cell_starts(*args: Any, **kwargs: Any) -> Any:
        cancellation.cancel()
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    monkeypatch.setattr(
        planner_module, "_execute_python_cell_safely", _cancel_before_cell_starts
    )
    try:
        res = planner.solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=2,
            cancellation=cancellation,
        )
        assert res.stop_reason == "cancelled"
        assert res.stats["tool_calls"] == 0
        tool_calls = [
            ev
            for ev in sink.events
            if isinstance(ev, TranscriptEvent) and ev.payload.get("type") == "tool_call"
        ]
        tool_results = [
            ev
            for ev in sink.events
            if isinstance(ev, TranscriptEvent)
            and ev.payload.get("type") == "tool_result"
        ]
        usage_events = [ev for ev in sink.events if isinstance(ev, UsageEvent)]
        assert len(tool_calls) == 1
        assert len(tool_results) == 1
        assert "cancelled during cell execution" in tool_results[0].payload["result"]
        assert usage_events
        assert usage_events[-1].tool_calls == 0
    finally:
        tools.close()
