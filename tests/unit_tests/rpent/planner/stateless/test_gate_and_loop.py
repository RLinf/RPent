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
    assert res.stats["compactions"] == 0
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
    monkeypatch.setattr("rpent.planner.engine.time.monotonic", lambda: now[0])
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
                ext_planner.asolve(
                    system_prompt="Rules.",
                    user_message="Go.",
                    toolkit=ext_tools,
                    max_turns=2,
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
        state = planner._new_state(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=3,
            cancellation=PlannerCancellation(),
            budget_exhausted=None,
            scene_cache=None,
        )
        state.history = asyncio.run(
            planner.protocol.on_start(
                state,
                input_queue=None,
                dashboard_interaction=dash,
                tool_guard=None,
            )
        )
        state.protocol_state.interrupt_claimed = True
        asyncio.run(planner.protocol.on_cleanup(state, dashboard_interaction=dash))
        assert state.cleanup_complete is False
        assert dash_errors == [
            ("interrupt", "RuntimeError: drain boom"),
            ("replacement", "RuntimeError: drain boom"),
        ]
        res = planner.protocol.finalize_result(state)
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


def test_stateless_planner_with_prefix_compaction_strategy_multi_turn(
    unsandboxed_worker: Path,
) -> None:
    """StatelessPlanner runs multi-turn cells with memo, limits, budget, and prefix compaction."""
    from rpent.planner.context.prefix_compaction import (
        IMAGE_OMITTED,
        PrefixCompactionConfig,
        PrefixCompactionStrategy,
    )
    from rpent.planner.context.types import ImagePart, TextPart, ToolResultPart

    def _obs_png(tag: bytes) -> bytes:
        import struct

        ihdr = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + struct.pack(">I", 13)
            + b"IHDR"
            + ihdr
            + b"\x00\x00\x00\x00"
            + tag
        )

    obs_seq = 0

    def _observe_distinct() -> ToolResult:
        nonlocal obs_seq
        obs_seq += 1
        return ToolResult(
            data={
                "pos": obs_seq * 0.1,
                "step": obs_seq,
                "images": [{"camera": "front"}],
            },
            images=[_obs_png(f"f{obs_seq}".encode())],
        )

    robot = DummyRobotToolkit(observe_hook=_observe_distinct)
    tools = make_policy_tools(unsandboxed_worker / "prefix_compaction", robot)
    strategy = PrefixCompactionStrategy(
        PrefixCompactionConfig(
            max_messages=None,
            keep_messages=8,
            context_window=64_000,
            max_fraction=0.5,
            max_tokens=300,
            keep_recent_images=1,
            keep_recent_thinking=1,
            preserve_opening_images=False,
        )
    )
    backend = ScriptedBackend(
        [
            BackendTurnResult(
                code="memo['step'] = 1\nmemo['tag'] = 'alpha'\nrobo.move(dx=0.1)",
                assistant_text="Moving forward.",
                input_tokens=80,
                output_tokens=20,
                requests=1,
            ),
            BackendTurnResult(
                code="memo['step'] = 2\nrobo.move(dx=0.2)",
                assistant_text="Moving again.",
                # High usage exceeds max_tokens=300 so Turn 3 triggers prefix compaction.
                input_tokens=500,
                output_tokens=25,
                requests=1,
            ),
            BackendTurnResult(
                code="robo.finish(status='done', summary='ok')",
                assistant_text="Finishing task.",
                input_tokens=200,
                output_tokens=20,
                requests=1,
            ),
        ]
    )
    try:
        res = StatelessPlanner(backend, strategy=strategy).solve(
            system_prompt="Rules.",
            user_message="Move and finish.",
            toolkit=tools,
            max_turns=4,
        )
    finally:
        tools.close()

    assert res.stop_reason == "finish"
    assert res.finish_result is not None
    assert res.finish_result["status"] == "done"
    assert res.stats["cells_executed"] == 3
    assert res.stats["compactions"] == 2
    assert len(backend.requests_seen) == 3

    # Turn 1 opening item carries the task prompt, limits/budget, and 1-based turn.
    req1 = backend.requests_seen[0]
    assert req1.items
    assert req1.items[0].role == "user"
    assert req1.items[0].turn == 1
    req1_text = "\n".join(
        p.text for item in req1.items for p in item.parts if isinstance(p, TextPart)
    )
    assert "Move and finish." in req1_text
    assert '"limits"' in req1_text
    assert '"budget"' in req1_text
    assert '"task_cells_remaining": 4' in req1_text

    # Turn 2 sees memo state persisted from Turn 1 and paired assistant/tool Items.
    req2 = backend.requests_seen[1]
    req2_text = "\n".join(
        p.text for item in req2.items for p in item.parts if isinstance(p, TextPart)
    )
    assert '"memo"' in req2_text
    assert '"alpha"' in req2_text
    assistant_items = [item for item in req2.items if item.role == "assistant"]
    tool_items = [item for item in req2.items if item.role == "tool"]
    assert len(assistant_items) == 1
    assert len(tool_items) == 1
    assert assistant_items[0].turn == 1
    assert tool_items[0].turn == 1

    call_parts = [p for p in assistant_items[0].parts if isinstance(p, ToolCallPart)]
    result_parts = [p for p in tool_items[0].parts if isinstance(p, ToolResultPart)]
    assert len(call_parts) == 1
    assert len(result_parts) == 1
    assert call_parts[0].call_id == result_parts[0].call_id
    assert call_parts[0].name == "python"
    assert result_parts[0].name == "python"
    assert isinstance(result_parts[0].content, dict)
    assert "cell" in result_parts[0].content
    assert req2.items[-1].role == "user"
    assert req2.items[-1].turn == 2

    # Turn 3 triggered prefix compaction: older images were replaced with IMAGE_OMITTED.
    req3 = backend.requests_seen[2]
    req3_images = [
        p for item in req3.items for p in item.parts if isinstance(p, ImagePart)
    ]
    assert len(req3_images) == 1
    assert any(
        isinstance(p, TextPart) and p.text == IMAGE_OMITTED
        for item in req3.items
        for p in item.parts
    )
    req3_text = "\n".join(
        p.text for item in req3.items for p in item.parts if isinstance(p, TextPart)
    )
    assert '"alpha"' in req3_text
    assert '"limits"' in req3_text
    assert '"budget"' in req3_text


def test_api_backend_multi_repair_last_request_tokens_uses_final_usage_only(
    unsandboxed_worker: Path,
) -> None:
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    from rpent.planner.context.strategy import Request
    from rpent.planner.context.types import Item, TextPart
    from rpent.planner.stateless.model_backends.api import ApiBackend

    attempts = 0
    usages = [(100, 20), (180, 30), (260, 40)]

    def _model_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        in_tok, out_tok = usages[attempts]
        attempts += 1
        code = (
            "def broken(:"
            if attempts == 1
            else ("if:" if attempts == 2 else "robo.move(dx=0.1)")
        )
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="python", args={"code": code}, tool_call_id=f"c{attempts}"
                )
            ],
            usage=RequestUsage(input_tokens=in_tok, output_tokens=out_tok),
        )

    tools = make_policy_tools(unsandboxed_worker / "api_multi_repair")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        backend = ApiBackend(model=FunctionModel(_model_fn), reasoning_effort="none")
        res = asyncio.run(
            backend.submit_turn(
                request=Request(
                    system="Rules.",
                    items=(Item(role="user", parts=(TextPart("Go."),)),),
                ),
                tools=gate,
            )
        )
    finally:
        tools.close()

    assert attempts == 3
    assert res.status == "completed"
    assert res.input_tokens == 540
    assert res.output_tokens == 90
    # Must be the final ModelResponse pure input tokens only (260), NOT input+output (300) or summed (630).
    assert res.last_request_tokens == 260


def test_stateless_planner_enforces_wall_timeout_without_retries_or_turn_timeout(
    unsandboxed_worker: Path,
) -> None:
    import time

    async def _slow_turn(**kwargs: Any) -> BackendTurnResult:
        await asyncio.sleep(2.0)
        return BackendTurnResult(code="robo.move(dx=0.1)")

    backend = ScriptedBackend([_slow_turn])
    tools = make_policy_tools(unsandboxed_worker / "wall_timeout_no_retries")
    started = time.monotonic()
    try:
        res = StatelessPlanner(
            backend,
            planner_timeout_s=0.15,
            turn_timeout_s=None,
            max_turn_retries=0,
        ).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=3,
        )
    finally:
        tools.close()
    elapsed = time.monotonic() - started

    assert res.stop_reason == "wall_budget_exhausted"
    assert elapsed < 1.5
    assert backend.timeouts_seen
    assert backend.timeouts_seen[0] is not None
    assert 0 < backend.timeouts_seen[0] <= 0.15


def test_stateless_planner_with_custom_context_strategy_and_token_counters(
    unsandboxed_worker: Path,
) -> None:
    """Custom BaseContextStrategy with persist_history=True and custom token_counters runs cleanly."""
    from collections.abc import Callable
    from typing import ClassVar

    from rpent.planner.context.strategy import (
        BaseContextStrategy,
        Request,
        TurnContext,
    )
    from rpent.planner.context.types import ToolResultPart

    text_calls: list[str] = []
    image_calls: list[bytes] = []
    turns_built: list[tuple[int, int]] = []

    def _count_text(text: str) -> int:
        text_calls.append(text)
        return len(text) + 1

    def _count_image(data: bytes) -> int:
        image_calls.append(data)
        return 42

    observed_tokens: list[int | None] = []

    class _CustomStrategy(BaseContextStrategy):
        name: str = "custom_test"
        persist_history: ClassVar[bool] = True

        def token_counters(
            self,
        ) -> tuple[Callable[[str], int] | None, Callable[[bytes], int] | None]:
            return _count_text, _count_image

        def build_request(self, ctx: TurnContext) -> Request:
            assert ctx.count_text is _count_text
            assert ctx.count_image_tokens is _count_image
            observed_tokens.append(ctx.current_tokens)
            turns_built.append((ctx.turn, len(ctx.items)))
            return Request(system=ctx.system_prompt, items=ctx.items)

    robot = DummyRobotToolkit()
    tools = make_policy_tools(unsandboxed_worker / "custom_strategy", robot)
    backend = ScriptedBackend(
        [
            BackendTurnResult(
                code="robo.move(dx=0.1)",
                input_tokens=100,
                output_tokens=20,
                requests=1,
            ),
            BackendTurnResult(
                code="robo.finish(status='done', summary='custom ok')",
                input_tokens=150,
                output_tokens=25,
                requests=1,
            ),
        ]
    )
    try:
        res = StatelessPlanner(backend, strategy=_CustomStrategy()).solve(
            system_prompt="Custom rules.",
            user_message="Run custom strategy.",
            toolkit=tools,
            max_turns=3,
        )
    finally:
        tools.close()

    assert res.stop_reason == "finish"
    assert res.finish_result is not None
    assert res.finish_result["summary"] == "custom ok"
    assert len(turns_built) == 2
    assert turns_built[0][0] == 1
    assert turns_built[1][0] == 2
    assert turns_built[1][1] > turns_built[0][1]
    assert observed_tokens[0] is None
    assert observed_tokens[1] is not None and observed_tokens[1] > 120
    assert text_calls, "expected custom count_text callback to be invoked"

    req2 = backend.requests_seen[1]
    paired_call_ids = {
        part.call_id
        for item in req2.items
        if item.role == "assistant"
        for part in item.parts
        if isinstance(part, ToolCallPart)
    }
    paired_result_ids = {
        part.call_id
        for item in req2.items
        if item.role == "tool"
        for part in item.parts
        if isinstance(part, ToolResultPart)
    }
    assert paired_call_ids and paired_call_ids == paired_result_ids


def test_record_cell_if_new_records_all_20_turns_after_begin_turn_clears_record(
    unsandboxed_worker: Path,
) -> None:
    """Clearing _last_cell_record between turns must not skip later cells via id reuse."""
    import gc

    from rpent.planner.stateless.planner import CodePolicyTurnProtocol
    from rpent.planner.stateless.policy_tools import CellRecord

    tools = make_policy_tools(unsandboxed_worker / "record_20_turns")
    try:
        planner = StatelessPlanner(ScriptedBackend([]))
        state = planner._new_state(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=25,
            cancellation=PlannerCancellation(),
            budget_exhausted=None,
            scene_cache=None,
        )
        state.history = asyncio.run(
            planner.protocol.on_start(
                state,
                input_queue=None,
                dashboard_interaction=None,
                tool_guard=None,
            )
        )
        ps = state.protocol_state
        for turn in range(1, 21):
            tools.begin_turn(turn)
            gc.collect()
            state.turn = turn
            rec = CellRecord(cell_id=turn, turn=turn, code=f"x = {turn}")
            tools._last_cell_record = rec
            recorded = CodePolicyTurnProtocol._record_cell_if_new(state, ps)
            assert recorded is rec
            assert ps.last_recorded_record is rec
            # Calling again with the same record in the same turn is a no-op.
            CodePolicyTurnProtocol._record_cell_if_new(state, ps)

        assert state.history.cell_count == 20
        summaries = state.history.cell_summary_messages()
        assert len(summaries) == 20
        assert [s["cell_id"] for s in summaries] == [
            f"cell_{i:06d}" for i in range(1, 21)
        ]
    finally:
        tools.close()


def test_submit_turn_maps_post_wall_budget_timeout_error_to_wall_budget_exhausted(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Error returned after wall budget expires maps to wall_budget_exhausted."""
    from rpent.planner.context.strategy import Request
    from rpent.planner.context.types import Item, TextPart

    now = [100.0]
    monkeypatch.setattr("rpent.planner.engine.time.monotonic", lambda: now[0])

    async def _timeout_after_budget(**kwargs: Any) -> BackendTurnResult:
        now[0] += 0.1
        return BackendTurnResult(
            status="error", error="TimeoutError: backend deadline exceeded"
        )

    tools = make_policy_tools(unsandboxed_worker / "submit_wall_exhausted")
    try:
        planner = StatelessPlanner(
            ScriptedBackend([_timeout_after_budget]),
            planner_timeout_s=0.05,
            turn_timeout_s=None,
            max_turn_retries=0,
        )
        state = planner._new_state(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools,
            max_turns=3,
            cancellation=PlannerCancellation(),
            budget_exhausted=None,
            scene_cache=None,
        )
        state.history = asyncio.run(
            planner.protocol.on_start(
                state,
                input_queue=None,
                dashboard_interaction=None,
                tool_guard=None,
            )
        )
        req = Request(
            system="Rules.", items=(Item(role="user", parts=(TextPart("Go."),)),)
        )
        outcome = asyncio.run(
            planner.protocol.submit_turn(state, req, overflow_retried=False)
        )
        assert outcome.status == "error"
        assert state.stop_reason == "wall_budget_exhausted"
    finally:
        tools.close()


def test_api_backend_zero_input_tokens_does_not_pollute_last_request_tokens(
    unsandboxed_worker: Path,
) -> None:
    """input_tokens=0, output_tokens=50 leaves last_request_tokens at 0."""
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    from rpent.planner.context.strategy import Request
    from rpent.planner.context.types import Item, TextPart
    from rpent.planner.stateless.model_backends.api import ApiBackend

    def _model_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                PydanticToolCallPart(
                    tool_name="python", args={"code": "x = 1"}, tool_call_id="c1"
                )
            ],
            usage=RequestUsage(input_tokens=0, output_tokens=50),
        )

    tools = make_policy_tools(unsandboxed_worker / "api_zero_input_tokens")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        backend = ApiBackend(model=FunctionModel(_model_fn), reasoning_effort="none")
        res = asyncio.run(
            backend.submit_turn(
                request=Request(
                    system="Rules.",
                    items=(Item(role="user", parts=(TextPart("Go."),)),),
                ),
                tools=gate,
            )
        )
    finally:
        tools.close()

    assert res.status == "completed"
    assert res.input_tokens == 0
    assert res.output_tokens == 50
    assert res.last_request_tokens == 0


def test_mid_run_read_timeout_and_no_wall_timeout_stay_planner_error(
    unsandboxed_worker: Path,
) -> None:
    """Non-wall ReadTimeout / TimeoutError halts with planner_error, not wall_budget_exhausted."""
    # 1. status="error" with "timed out" while wall budget remains > 0 -> planner_error.
    tools1 = make_policy_tools(unsandboxed_worker / "read_timeout_mid_run")
    try:
        res1 = StatelessPlanner(
            ScriptedBackend(
                [
                    BackendTurnResult(
                        status="error", error="ReadTimeout: timed out reading response"
                    )
                ]
            ),
            planner_timeout_s=60.0,
            turn_timeout_s=None,
            max_turn_retries=0,
        ).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools1,
            max_turns=3,
        )
    finally:
        tools1.close()
    assert res1.stop_reason == "planner_error"

    # 2. planner_timeout_s=None + raised TimeoutError -> planner_error.
    async def _raise_timeout(**kwargs: Any) -> BackendTurnResult:
        del kwargs
        raise TimeoutError("socket read timed out")

    tools2 = make_policy_tools(unsandboxed_worker / "timeout_no_wall_budget")
    try:
        res2 = StatelessPlanner(
            ScriptedBackend([_raise_timeout]),
            planner_timeout_s=None,
            turn_timeout_s=None,
            max_turn_retries=0,
        ).solve(
            system_prompt="Rules.",
            user_message="Go.",
            toolkit=tools2,
            max_turns=3,
        )
    finally:
        tools2.close()
    assert res2.stop_reason == "planner_error"
