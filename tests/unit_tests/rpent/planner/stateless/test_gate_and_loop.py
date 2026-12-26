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


def test_stateless_planner_rejects_message_source_strategy() -> None:
    from rpent.planner.context.prefix_compaction import PrefixCompactionStrategy

    with pytest.raises(ValueError, match="TurnContext"):
        StatelessPlanner(ScriptedBackend([]), strategy=PrefixCompactionStrategy())


def test_stateless_planner_replays_cell_thinking_parts_into_codex_items_backend(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types
    from types import SimpleNamespace

    from openai_codex.generated.v2_all import (
        ResponseItem,
        ThreadInjectItemsParams,
        ThreadInjectItemsResponse,
    )

    from rpent.planner.context.strategy import (
        BaseContextStrategy,
        Request,
        TurnContext,
    )
    from rpent.planner.context.types import Item, TextPart, ToolResultPart
    from rpent.planner.stateless.model_backends.codex import CodexItemsBackend

    from .conftest import install_fake_codex, make_mcp_completed_event

    class _ThinkingReplayStrategy(BaseContextStrategy[TurnContext]):
        name = "thinking_replay_test"

        def build_request(self, ctx: TurnContext) -> Request:
            items: list[Item] = [Item(role="user", parts=(TextPart(ctx.task_prompt),))]
            for cell in ctx.events.cells:
                cid = f"cell_{cell.cell_id}"
                items.append(
                    Item(
                        role="assistant",
                        parts=(
                            *cell.thinking_parts,
                            ToolCallPart(
                                call_id=cid,
                                name="python",
                                arguments={"code": cell.code},
                            ),
                        ),
                    )
                )
                items.append(
                    Item(
                        role="tool",
                        parts=(
                            ToolResultPart(
                                call_id=cid, name="python", content=cell.stop_reason
                            ),
                        ),
                    )
                )
            if ctx.events.cells:
                items.append(
                    Item(role="user", parts=(TextPart(f"Continue turn {ctx.turn}."),))
                )
            return Request(system=ctx.system_prompt, items=tuple(items))

    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home_e2e"))
    rpc_calls: list[tuple[str, dict[str, Any]]] = []
    turn_idx = 0
    robot = DummyRobotToolkit()
    tools = make_policy_tools(unsandboxed_worker / "e2e_thinking_replay", robot)
    backend = CodexItemsBackend(cwd=unsandboxed_worker / "e2e_cwd")

    class _Turn:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def interrupt(self) -> None:
            return None

        async def stream(self):
            if self._idx == 1:
                yield types.SimpleNamespace(
                    method="rawResponseItem/completed",
                    payload={
                        "item": {
                            "type": "reasoning",
                            "id": "rs_e2e_1",
                            "summary": [{"type": "summary_text", "text": "plan move"}],
                            "encrypted_content": "enc_e2e_1",
                        }
                    },
                )
                code = "robo.move(dx=0.1)"
            else:
                code = "robo.finish(status='done', summary='replayed')"
            accepted = backend._mcp._toolkit.execute_tool("python", {"code": code})
            assert accepted.data["accepted"] is True
            yield make_mcp_completed_event(code, item_id=f"mcp_{self._idx}")
            yield types.SimpleNamespace(
                method="turn/completed", payload={"turn": {"status": "interrupted"}}
            )

    def _turn_factory(*args: Any) -> _Turn:
        nonlocal turn_idx
        turn_idx += 1
        return _Turn(turn_idx)

    install_fake_codex(monkeypatch, _turn_factory)
    fake_v2 = sys.modules["openai_codex.generated.v2_all"]
    fake_v2.ResponseItem = ResponseItem
    fake_v2.ThreadInjectItemsParams = ThreadInjectItemsParams
    fake_v2.ThreadInjectItemsResponse = ThreadInjectItemsResponse
    fake_sdk = sys.modules["openai_codex"]
    orig_cls = fake_sdk.AsyncCodex

    class _RpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            rpc_calls.append((method, params))
            if method == "thread/inject_items":
                ThreadInjectItemsParams.model_validate(params)
                return ThreadInjectItemsResponse.model_validate({})
            return SimpleNamespace()

    class _FakeCodexWithRpc(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, cfg: Any) -> None:
            super().__init__(cfg)
            self._client = _RpcClient()

    monkeypatch.setattr(fake_sdk, "AsyncCodex", _FakeCodexWithRpc)

    try:
        planner = StatelessPlanner(backend, strategy=_ThinkingReplayStrategy())
        res = planner.solve(
            system_prompt="Rules.",
            user_message="Move then finish.",
            toolkit=tools,
            max_turns=3,
        )
    finally:
        tools.close()

    assert res.stop_reason == "finish"
    assert robot.moves == [0.1]
    assert len(rpc_calls) == 1
    method, params = rpc_calls[0]
    assert method == "thread/inject_items"
    reasoning_items = [i for i in params["items"] if i["type"] == "reasoning"]
    assert reasoning_items == [
        {
            "type": "reasoning",
            "id": "rs_e2e_1",
            "summary": [{"type": "summary_text", "text": "plan move"}],
            "encrypted_content": "enc_e2e_1",
        }
    ]
