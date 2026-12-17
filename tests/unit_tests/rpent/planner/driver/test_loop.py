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

"""Behavioral tests for the unified ``ContextDriver`` outer state machine."""

from __future__ import annotations

import asyncio
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy import runtime as code_runtime
from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.planner.base import PlannerCancellation
from rpent.planner.context.strategy import Capability, Request
from rpent.planner.context.types import (
    ImagePart,
    InputTokenBudgetExceeded,
    TextPart,
)
from rpent.planner.driver.backends.codex import CodexTextBackend
from rpent.planner.driver.driver import BackendTurnResult, ContextDriver
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import (
    StatelessCodePolicyTools,
    _execute_python_cell_safely,
)
from rpent.planner.stop import resolve_stop_info
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module
from rpent.utils.logging import scoped_output_dir

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _DummyRobotToolkit(Toolkit):
    """Minimal robot toolkit supporting observe, act, finish, and slow/error hooks."""

    _capture_observations = False

    def __init__(
        self,
        *,
        output_dir: Path | None = None,
        slow_act_s: float = 0.0,
        observe_error: str | None = None,
    ):
        state = EnvState(output_dir=output_dir) if output_dir is not None else None
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=state, memory=None
        )
        self.step_count = 0
        self.slow_act_s = slow_act_s
        self.observe_error = observe_error
        self.act_started = threading.Event()
        self.add_tool(self.observe)
        self.add_tool(self.act)
        self.add_tool(self.finish)

    def _register_common_tools(self) -> None:
        return None

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        if self.observe_error is not None:
            return ToolResult(data={"error": self.observe_error})
        return ToolResult(
            data={
                "step": self.step_count,
                "images": [{"camera": "front", "label": "front_cam"}],
            },
            images=[_TINY_PNG],
        )

    @tool(readonly=False)
    def act(self, delta: int = 1) -> ToolResult:
        self.act_started.set()
        if self.slow_act_s > 0:
            time.sleep(self.slow_act_s)
        self.step_count += delta
        return ToolResult(data={"ok": True, "step": self.step_count})

    @tool(readonly=True)
    def finish(
        self,
        status: str = "success",
        summary: str = "done",
        stop_reason: str | None = None,
    ) -> ToolResult:
        payload: dict[str, Any] = {
            "_finish": True,
            "status": status,
            "summary": summary,
        }
        if stop_reason is not None:
            payload["stop_reason"] = stop_reason
        return ToolResult(data=payload)


class _ScriptedBackend:
    """Async ``Backend`` test double returning scripted ``BackendTurnResult``s."""

    transport_name = "scripted"
    model_name = "scripted-model"
    capability = Capability.PROMPT_ONLY
    submission_tool_name = "python"
    trace_stats = None
    supports_operator_tools = False

    def validate_policy_tools(self, policy_tools: Any) -> None:
        del policy_tools

    def adapt_system_prompt(
        self, raw_system_prompt: str, *, has_operator_tools: bool = False
    ) -> str:
        del has_operator_tools
        return raw_system_prompt

    def attach_capture(self, state: Any | None, conversation_id: str = "") -> None:
        del state, conversation_id

    def __init__(
        self,
        responses: list[BackendTurnResult | Exception],
        *,
        tool_captures: list[Any] | None = None,
    ) -> None:
        self._responses = list(responses)
        self._tool_captures = list(tool_captures) if tool_captures is not None else []
        self.calls: list[dict[str, Any]] = []
        self.cancelled = False
        self.closed = False

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        static_parts: list[str] = []
        dynamic_parts: list[str] = []
        images: list[ImagePart] = []
        for item in request.items:
            for part in item.parts:
                if isinstance(part, TextPart):
                    if part.cache_boundary:
                        static_parts.append(part.text)
                    else:
                        dynamic_parts.append(part.text)
                elif isinstance(part, ImagePart):
                    images.append(part)
        self.calls.append(
            {
                "request": request,
                "tools": tools,
                "system_prompt": request.system,
                "static_user_text": "".join(static_parts),
                "dynamic_user_text": "".join(dynamic_parts),
                "images": images,
                "timeout_s": timeout_s,
            }
        )
        if self._tool_captures:
            capture = self._tool_captures.pop(0)
            if capture is not None:
                tools.accepted_tool_capture = capture
        if not self._responses:
            return BackendTurnResult(code=None, status="no_code")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def cancel(self) -> None:
        self.cancelled = True

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _unsandboxed_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow real CodeSession worker subprocesses on macOS without Linux nono."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    def _local_worker_command(scratch: Path) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        env["TMPDIR"] = str(scratch)
        repo_root = Path(code_runtime.__file__).parents[2].resolve()
        env["PYTHONPATH"] = str(repo_root)
        launcher = (
            "import sys; "
            "from rpent.code_policy import worker; "
            "worker._restrict_worker = lambda pid: None; "
            "sys.argv = ['worker.py', sys.argv[1], sys.argv[2]]; "
            "worker.main()"
        )
        return [
            sys.executable,
            "-c",
            launcher,
            str(os.getpid()),
            str(repo_root),
        ], env

    monkeypatch.setattr(code_runtime, "worker_command", _local_worker_command)


def _make_policy_tools(
    tmp_path: Path, *, slow_act_s: float = 0.0, observe_error: str | None = None
) -> tuple[_DummyRobotToolkit, StatelessCodePolicyTools]:
    robot = _DummyRobotToolkit(
        output_dir=tmp_path, slow_act_s=slow_act_s, observe_error=observe_error
    )
    with scoped_output_dir(tmp_path):
        policy = StatelessCodePolicyTools(
            robot,
            output_dir=tmp_path,
            timeout_s=10.0,
            max_calls=8,
            include_images=True,
        )
    return robot, policy


def test_loop_multi_turn_and_artifacts_without_submissions_dir(tmp_path: Path) -> None:
    robot, policy = _make_policy_tools(tmp_path)
    backend = _ScriptedBackend(
        [
            BackendTurnResult(
                code="x = robo.act(delta=2)\n",
                input_tokens=100,
                cached_input_tokens=20,
                output_tokens=30,
                reasoning_output_tokens=5,
                requests=1,
            ),
            BackendTurnResult(
                code="robo.finish(status='success', summary='all good')\n",
                input_tokens=150,
                cached_input_tokens=80,
                output_tokens=25,
                requests=1,
            ),
        ]
    )
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Do the task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.error is None
    assert res.finish_result is not None
    assert res.finish_result["status"] == "success"
    assert res.finish_result["summary"] == "all good"
    assert robot.step_count == 2
    assert backend.closed is True
    assert res.stats["cells_executed"] == 2
    assert res.stats["input_tokens"] == 250
    assert res.stats["cached_input_tokens"] == 100
    assert res.stats["reasoning_output_tokens"] == 5
    assert res.stats["backend"] == "scripted"
    assert res.stats["model"] == "scripted-model"

    # Verify origin/main boundary keys in stop_info.
    assert res.stop_info is not None
    assert res.stop_info["execution_certain"] is True
    assert res.stop_info["result_delivery_complete"] is True
    assert res.stop_info["cleanup_complete"] is True
    assert res.stop_info["allow_new_session"] is True
    assert res.stop_info["process_interrupted"] is False
    assert "error_preceded_cancel" not in res.stop_info

    # Turn 2 static prefix must include cell_000001 history.
    assert "cell_000001" in backend.calls[1]["static_user_text"]
    assert "CURRENT_CONTEXT" in backend.calls[1]["dynamic_user_text"]


def test_loop_no_code_retries_and_model_output_stop(tmp_path: Path) -> None:
    _, policy = _make_policy_tools(tmp_path)
    backend = _ScriptedBackend(
        [
            BackendTurnResult(code=None, status="no_code", assistant_text="thinking 1"),
            BackendTurnResult(code=None, status="no_code", assistant_text="thinking 2"),
            BackendTurnResult(code=None, status="no_code", assistant_text="thinking 3"),
        ]
    )
    loop = ContextDriver(backend, max_no_code_retries=2, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "no_code_budget"
    assert res.error is None
    resolved = resolve_stop_info(res.stop_info, reason=res.stop_reason, error=res.error)
    assert resolved["category"] == "budget"
    assert len(backend.calls) == 3
    # Retries carry explicit instruction mentioning robo.finish(...).
    assert "robo.finish" in backend.calls[1]["dynamic_user_text"]
    assert "thinking 1" in backend.calls[1]["static_user_text"]


def test_loop_token_window_exceeded_keeps_budget_category(tmp_path: Path) -> None:
    _, policy = _make_policy_tools(tmp_path)
    backend = _ScriptedBackend(
        [InputTokenBudgetExceeded(estimated_tokens=500_000, limit=300_000)]
    )
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "token_window_exceeded"
    assert res.error is None
    resolved = resolve_stop_info(res.stop_info, reason=res.stop_reason, error=res.error)
    assert resolved["category"] == "budget"


def test_loop_transient_and_capacity_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = _make_policy_tools(tmp_path)
    monkeypatch.setattr(
        "rpent.planner.driver.retry._RetryBudget.compute_backoff_s",
        lambda self, idx: 0.0,
    )
    backend = _ScriptedBackend(
        [
            BackendTurnResult(
                code=None,
                status="error",
                error="503 service unavailable",
                retryable=True,
                is_capacity=False,
            ),
            BackendTurnResult(
                code=None,
                status="error",
                error="server is overloaded",
                retryable=True,
                is_capacity=True,
            ),
            BackendTurnResult(
                code="robo.finish(status='success', summary='recovered')\n",
                requests=1,
            ),
        ]
    )
    loop = ContextDriver(backend, max_turn_retries=2)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert res.stats["retries_used"] == 2
    assert res.stats["capacity_fast_retries"] == 1


def test_loop_cancel_drains_and_propagates_unreaped_cleanup_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = _make_policy_tools(tmp_path)
    monkeypatch.setattr(policy, "cancel_active_and_wait", lambda timeout_s=None: False)

    backend = _ScriptedBackend(
        [BackendTurnResult(code="robo.finish(status='success', summary='ok')\n")]
    )
    loop = ContextDriver(backend)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_info is not None
    assert res.stop_info["cleanup_complete"] is False
    assert res.stop_info["allow_new_session"] is False


def test_loop_input_queue_interrupt_cancels_cleanly(tmp_path: Path) -> None:
    _, policy = _make_policy_tools(tmp_path)

    entered = threading.Event()

    class _SlowBackend(_ScriptedBackend):
        async def submit_turn(self, **kwargs: Any) -> BackendTurnResult:
            del kwargs
            entered.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled"
                )
            return BackendTurnResult(code=None, status="no_code")

    backend = _SlowBackend([])
    q: queue.Queue[str | None] = queue.Queue()
    cancellation = PlannerCancellation()

    def _send_interrupt() -> None:
        assert entered.wait(timeout=5.0)
        q.put("/interrupt")

    t = threading.Thread(target=_send_interrupt, daemon=True)
    t.start()
    loop = ContextDriver(backend)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
            input_queue=q,
            cancellation=cancellation,
        )
    finally:
        t.join(timeout=1.0)
        policy.close()

    assert res.stop_reason == "cancelled"
    assert res.stop_info is not None
    assert res.stop_info["process_interrupted"] is True
    assert backend.cancelled is True


def test_loop_rejects_non_stateless_toolkit(tmp_path: Path) -> None:
    robot = _DummyRobotToolkit()
    backend = _ScriptedBackend([])
    loop = ContextDriver(backend)
    with pytest.raises(TypeError, match="StatelessCodePolicyTools"):
        loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=robot,
            max_turns=3,
        )


def test_loop_adapts_system_prompt_saves_and_passes_to_backend(tmp_path: Path) -> None:
    """adapt_system_prompt is called, saved to system_prompt.txt, and sent to submit_turn."""
    _, policy = _make_policy_tools(tmp_path)

    class _AdaptingBackend(_ScriptedBackend):
        def __init__(self, responses: list[BackendTurnResult | Exception]) -> None:
            super().__init__(responses)
            self.raw_prompts: list[str] = []

        def adapt_system_prompt(
            self, raw: str, *, has_operator_tools: bool = False
        ) -> str:
            del has_operator_tools
            self.raw_prompts.append(raw)
            return f"[ADAPTED] {raw}"

    backend = _AdaptingBackend(
        [BackendTurnResult(code="robo.finish(status='success', summary='ok')\n")]
    )
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="RAW_SYSTEM_PROMPT",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    from rpent.planner.context.history_first import HistoryFirstStrategy

    expected_after_strategy = HistoryFirstStrategy().adapt_system_prompt(
        "RAW_SYSTEM_PROMPT"
    )
    assert res.stop_reason == "finish"
    assert backend.raw_prompts == [expected_after_strategy]
    assert len(backend.calls) == 1
    assert backend.calls[0]["system_prompt"] == f"[ADAPTED] {expected_after_strategy}"


@pytest.mark.parametrize(
    ("custom_stop_reason", "expected_stop_reason"),
    [
        (None, "native_task_success"),
        ("finish_requested", "finish_requested"),
    ],
)
def test_loop_native_finish_terminates_immediately_without_calling_backend(
    tmp_path: Path,
    custom_stop_reason: str | None,
    expected_stop_reason: str,
) -> None:
    """ObservationSnapshot.native_finish terminates immediately with category='finish'."""

    class _NativeFinishRobotToolkit(_DummyRobotToolkit):
        @tool(readonly=True)
        def observe(self) -> ToolResult:
            payload: dict[str, Any] = {
                "_finish": True,
                "status": "success",
                "summary": "native goal satisfied",
            }
            if custom_stop_reason is not None:
                payload["stop_reason"] = custom_stop_reason
            return ToolResult(data=payload)

    robot = _NativeFinishRobotToolkit(output_dir=tmp_path)
    with scoped_output_dir(tmp_path):
        policy = StatelessCodePolicyTools(robot, output_dir=tmp_path, timeout_s=10.0)

    backend = _ScriptedBackend([BackendTurnResult(code="robo.act(delta=1)\n")])
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
        )
    finally:
        policy.close()

    assert res.stop_reason == expected_stop_reason
    assert res.error is None
    assert res.finish_result is not None
    assert res.finish_result["_finish"] is True
    assert backend.calls == []
    resolved = resolve_stop_info(res.stop_info, reason=res.stop_reason, error=res.error)
    assert resolved["category"] == "finish"


def test_loop_codex_rejects_operator_tools_and_api_forwards_them(
    tmp_path: Path,
) -> None:
    """Codex fails fast on operator tools; API forwards operator_tools & execute_operator_tool."""

    class _OperatorRobotToolkit(_DummyRobotToolkit):
        def __init__(self, *, output_dir: Path) -> None:
            super().__init__(output_dir=output_dir)
            self.add_tool(self.request_scene_reset)

        @tool
        def request_scene_reset(self, reason: str = "") -> ToolResult:
            return ToolResult(data={"reset": True, "reason": reason})

    robot = _OperatorRobotToolkit(output_dir=tmp_path)
    with scoped_output_dir(tmp_path):
        policy = StatelessCodePolicyTools(robot, output_dir=tmp_path, timeout_s=10.0)

    class _CodexLikeBackend(_ScriptedBackend):
        transport_name = "codex"

        def validate_policy_tools(self, policy_tools: Any) -> None:
            CodexTextBackend().validate_policy_tools(policy_tools)

    class _ApiLikeBackend(_ScriptedBackend):
        transport_name = "api"

        async def submit_turn(
            self,
            *,
            request: Request,
            tools: _ToolGate,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            res = await super().submit_turn(
                request=request,
                tools=tools,
                timeout_s=timeout_s,
            )
            self.calls[-1].update(
                {
                    "operator_tools": tools.operator_tools(),
                    "execute_operator_tool": tools._policy_tools.execute_operator_tool,
                }
            )
            return res

    try:
        with scoped_output_dir(tmp_path):
            codex_backend = _CodexLikeBackend([])
            codex_loop = ContextDriver(codex_backend, output_dir=tmp_path / "codex")
            with pytest.raises(ValueError, match="operator tools"):
                codex_loop.solve(
                    system_prompt="SYS",
                    user_message="Task",
                    toolkit=policy,
                    max_turns=3,
                )
            assert codex_backend.calls == []

            api_backend = _ApiLikeBackend(
                [
                    BackendTurnResult(
                        code="robo.finish(status='success', summary='ok')\n"
                    )
                ]
            )
            api_loop = ContextDriver(api_backend, output_dir=tmp_path / "api")
            res = api_loop.solve(
                system_prompt="SYS",
                user_message="Task",
                toolkit=policy,
                max_turns=3,
            )
        assert res.stop_reason == "finish"
        assert len(api_backend.calls) == 1
        call = api_backend.calls[0]
        assert [t.name for t in call["operator_tools"]] == ["request_scene_reset"]
        assert call["execute_operator_tool"] == policy.execute_operator_tool
    finally:
        policy.close()


def test_loop_emits_dashboard_events_and_populates_stats_aliases(
    tmp_path: Path,
) -> None:
    """dashboard_events receives TranscriptEvent & UsageEvent; stats expose compatibility aliases."""

    class _RecordingSink(DashboardEventSink):
        def __init__(self) -> None:
            self.events: list[Any] = []

        def emit(self, event: Any) -> None:
            self.events.append(event)

    sink = _RecordingSink()
    _, policy = _make_policy_tools(tmp_path)
    backend = _ScriptedBackend(
        [
            BackendTurnResult(
                code="robo.finish(status='success', summary='done')\n",
                assistant_text="Executing final cell.",
                input_tokens=120,
                output_tokens=45,
                requests=1,
            )
        ]
    )
    loop = ContextDriver(backend, output_dir=tmp_path, dashboard_events=sink)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    transcript_events = [e for e in sink.events if isinstance(e, TranscriptEvent)]
    usage_events = [e for e in sink.events if isinstance(e, UsageEvent)]
    assert any(e.payload.get("type") == "text" for e in transcript_events)
    assert any(e.payload.get("type") == "tool_call" for e in transcript_events)
    assert any(e.payload.get("type") == "tool_result" for e in transcript_events)
    assert len(usage_events) >= 1
    assert usage_events[-1].inp == 120
    assert usage_events[-1].out == 45
    assert usage_events[-1].tool_calls == 1

    assert res.stats["total_input_tokens"] == 120
    assert res.stats["total_output_tokens"] == 45
    assert res.stats["tool_calls"] == 1
    assert res.stats["usage_observed"] is True


def test_loop_unexpected_execute_tool_exception_not_swallowed_and_finishes_capture_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected execute_tool exception stops cleanly with error and marks tool_capture failed."""
    _, policy = _make_policy_tools(tmp_path)

    class _FakeToolCapture:
        def __init__(self) -> None:
            self.finished = False
            self.finish_calls: list[tuple[str, str | None]] = []

        def bind(self) -> Any:
            import contextlib

            return contextlib.nullcontext()

        def finish(self, status: str, error: str | None) -> None:
            self.finished = True
            self.finish_calls.append((status, error))

    capture = _FakeToolCapture()

    def _boom(name: str, input_dict: dict[str, Any]) -> ToolResult:
        del name, input_dict
        raise RuntimeError("unexpected host dispatch crash")

    monkeypatch.setattr(policy, "execute_tool", _boom)

    backend = _ScriptedBackend(
        [
            BackendTurnResult(
                code="robo.act(delta=1)\n",
            )
        ],
        tool_captures=[capture],
    )
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert res.stop_reason == "planner_error"
    assert res.error is not None and "unexpected host dispatch crash" in res.error
    assert res.stop_info is not None
    assert res.stop_info["category"] == "error"
    assert res.stop_info["allow_new_session"] is False
    assert capture.finished is True
    assert len(capture.finish_calls) == 1
    assert capture.finish_calls[0][0] == "failed"
    assert capture.finish_calls[0][1] is not None
    assert "unexpected host dispatch crash" in capture.finish_calls[0][1]


@pytest.mark.parametrize("trigger_item", ["/interrupt", None])
def test_loop_input_queue_interrupt_or_eof_cancels_active_cell_without_cancellation(
    tmp_path: Path, trigger_item: str | None
) -> None:
    """/interrupt or EOF on input_queue cancels an active Python cell even when cancellation=None."""
    robot, policy = _make_policy_tools(tmp_path, slow_act_s=5.0)
    backend = _ScriptedBackend([BackendTurnResult(code="robo.act(delta=1)\n")])
    q: queue.Queue[str | None] = queue.Queue()

    def _send_trigger() -> None:
        assert robot.act_started.wait(timeout=5.0)
        q.put(trigger_item)

    t = threading.Thread(target=_send_trigger, daemon=True)
    t.start()
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=5,
            input_queue=q,
            cancellation=None,
        )
    finally:
        t.join(timeout=2.0)
        policy.close()

    assert res.stop_reason == "cancelled"
    assert res.stop_info is not None
    assert res.stop_info["process_interrupted"] is True
    assert backend.cancelled is True


def test_worker_unreaped_lock_safe_and_set_on_cancel_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """policy_tools.worker_unreaped is lock-safe and set on cancel cleanup failure / second CancelledError."""
    _, policy = _make_policy_tools(tmp_path)
    try:
        assert policy.worker_unreaped is False

        started = threading.Event()
        release = threading.Event()

        def _blocking_execute_tool(name: str, input_dict: dict[str, Any]) -> ToolResult:
            del name, input_dict
            started.set()
            release.wait(timeout=5.0)
            return ToolResult(data={"ok": True})

        monkeypatch.setattr(policy, "execute_tool", _blocking_execute_tool)

        # Case 1: cancel_active_and_wait raises a second CancelledError during cleanup.
        async def _raise_second_cancel(fn: Any) -> bool:
            del fn
            raise asyncio.CancelledError("second cancel during cleanup")

        monkeypatch.setattr(
            "rpent.planner.driver.policy_tools.cancel_and_wait", _raise_second_cancel
        )

        async def _run_cancel_scenario() -> None:
            task = asyncio.create_task(_execute_python_cell_safely(policy, "x = 1"))
            await asyncio.to_thread(started.wait, 5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run_cancel_scenario())
        assert policy.worker_unreaped is True
        release.set()
    finally:
        policy.close()


def test_loop_invalid_submission_and_no_code_budget_stop_reasons(
    tmp_path: Path,
) -> None:
    """invalid_submission -> model_returned_without_code (error); no_code exhaustion -> no_code_budget (budget)."""
    # 1) invalid_submission -> model_returned_without_code (category == "error")
    _, policy_inv = _make_policy_tools(tmp_path / "inv")
    backend_inv = _ScriptedBackend(
        [
            BackendTurnResult(
                code=None,
                status="invalid_submission",
                error="syntax error in submitted cell",
            )
        ]
    )
    loop_inv = ContextDriver(backend_inv, output_dir=tmp_path / "inv")
    try:
        res_inv = loop_inv.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy_inv,
            max_turns=3,
        )
    finally:
        policy_inv.close()

    assert res_inv.stop_reason == "model_returned_without_code"
    assert res_inv.error == "syntax error in submitted cell"
    resolved_inv = resolve_stop_info(
        res_inv.stop_info, reason=res_inv.stop_reason, error=res_inv.error
    )
    assert resolved_inv["category"] == "error"

    # 2) no_code exhaustion -> no_code_budget (category == "budget")
    _, policy_nc = _make_policy_tools(tmp_path / "nc")
    backend_nc = _ScriptedBackend(
        [
            BackendTurnResult(
                code=None, status="no_code", assistant_text="still thinking"
            ),
            BackendTurnResult(
                code=None, status="no_code", assistant_text="still thinking"
            ),
        ]
    )
    loop_nc = ContextDriver(
        backend_nc, max_no_code_retries=1, output_dir=tmp_path / "nc"
    )
    try:
        res_nc = loop_nc.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy_nc,
            max_turns=3,
        )
    finally:
        policy_nc.close()

    assert res_nc.stop_reason == "no_code_budget"
    assert res_nc.error is None
    resolved_nc = resolve_stop_info(
        res_nc.stop_info, reason=res_nc.stop_reason, error=res_nc.error
    )
    assert resolved_nc["category"] == "budget"


def _make_operator_policy_tools(tmp_path: Path) -> StatelessCodePolicyTools:
    class _OpToolkit(_DummyRobotToolkit):
        def __init__(self, *, output_dir: Path) -> None:
            super().__init__(output_dir=output_dir)
            self.add_tool(self.request_scene_reset)

        @tool
        def request_scene_reset(self, reason: str = "") -> ToolResult:
            return ToolResult(data={"reset": True, "reason": reason})

    with scoped_output_dir(tmp_path):
        return StatelessCodePolicyTools(
            _OpToolkit(output_dir=tmp_path), output_dir=tmp_path, timeout_s=10.0
        )


def test_side_effect_operator_tool_disables_inplace_retry_and_reobserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient error after an operator tool does not retry in-place; it records calls and re-observes."""
    from rpent.planner.context.history_first import HistoryFirstStrategy
    from rpent.planner.context.types import ToolCallPart
    from rpent.planner.driver import retry as retry_module

    async def _no_wait(_seconds: float, _stop_event: Any) -> bool:
        return False

    monkeypatch.setattr(retry_module, "wait_with_stop", _no_wait)

    policy = _make_operator_policy_tools(tmp_path)
    submit_turns: list[int] = []

    class _OpThenTransientBackend(_ScriptedBackend):
        async def submit_turn(
            self,
            *,
            request: Any,
            tools: _ToolGate,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            del request, timeout_s
            turn_idx = len(submit_turns) + 1
            submit_turns.append(turn_idx)
            if turn_idx == 1:
                res, _ = tools.handle(
                    ToolCallPart(
                        call_id="op-1",
                        name="request_scene_reset",
                        arguments={"reason": "stuck"},
                    )
                )
                assert not res.is_error
                return BackendTurnResult(
                    status="error",
                    error="503 service unavailable",
                    retryable=True,
                )
            return BackendTurnResult(
                code="robo.finish(status='success', summary='recovered')",
                status="completed",
            )

    backend = _OpThenTransientBackend([])
    loop = ContextDriver(
        backend,
        strategy=HistoryFirstStrategy(),
        max_turn_retries=2,
        output_dir=tmp_path,
    )
    try:
        result = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert result.stop_reason == "finish"
    assert result.finish_result is not None
    assert result.finish_result["status"] == "success"
    # Only 1 attempt on turn 1 (no in-place retry) + 1 attempt on turn 2.
    assert len(submit_turns) == 2
    assert result.stats["turns"] == 2


def test_strategy_end_turn_without_code_advances_cleanly(
    tmp_path: Path,
) -> None:
    """When strategy returns Decision.END_TURN without accepting a cell, driver advances instead of planner_error."""
    from rpent.planner.context.history_first import HistoryFirstStrategy
    from rpent.planner.context.strategy import Decision
    from rpent.planner.context.types import ToolCallPart

    class _EndTurnOnOpStrategy(HistoryFirstStrategy):
        def on_tool_result(self, ctx: Any, call: ToolCallPart, result: Any) -> Decision:
            del ctx, result
            if call.name == "request_scene_reset":
                return Decision.END_TURN
            return Decision.CONTINUE

    policy = _make_operator_policy_tools(tmp_path)

    class _EndTurnBackend(_ScriptedBackend):
        def __init__(self) -> None:
            super().__init__([])
            self.calls = 0

        async def submit_turn(
            self,
            *,
            request: Any,
            tools: _ToolGate,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            del request, timeout_s
            self.calls += 1
            if self.calls == 1:
                tools.handle(
                    ToolCallPart(
                        call_id="op-1",
                        name="request_scene_reset",
                        arguments={"reason": "reset"},
                    )
                )
                return BackendTurnResult(
                    code=None,
                    status="completed",
                    assistant_text="Resetting scene first.",
                )
            return BackendTurnResult(
                code="robo.finish(status='success', summary='done')",
                status="completed",
            )

    backend = _EndTurnBackend()
    loop = ContextDriver(
        backend,
        strategy=_EndTurnOnOpStrategy(),
        output_dir=tmp_path,
    )
    try:
        result = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert result.stop_reason == "finish"
    assert backend.calls == 2


def test_tool_gate_rejects_operator_tool_after_accept_or_close(
    tmp_path: Path,
) -> None:
    """_ToolGate rejects both python and operator_tool once closed or a cell is accepted."""
    from rpent.planner.context.types import ToolCallPart
    from rpent.planner.driver.gate import _ToolGate

    policy = _make_operator_policy_tools(tmp_path)
    gate = _ToolGate(policy)
    try:
        gate.begin_turn(turn=1, next_cell_index=1)
        ok_res, ok_dec = gate.handle(
            ToolCallPart(call_id="c1", name="python", arguments={"code": "x = 1"})
        )
        assert not ok_res.is_error
        assert ok_dec.value == "end_turn"
        assert gate.accepted_call_id == "c1"

        op_res, op_dec = gate.handle(
            ToolCallPart(
                call_id="c2",
                name="request_scene_reset",
                arguments={"reason": "too late"},
            )
        )
        assert op_res.is_error is True
        assert op_dec.value == "end_turn"
        assert gate.operator_tool_calls == ()
    finally:
        policy.close()


def test_dashboard_interrupt_completes_after_cleanup_and_uncertain_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """complete_interrupt runs after cancel_active_and_wait & aclose; uncertain cancelled obs sets execution_certain=False."""
    from rpent.planner.context.types import ObservationSnapshot

    events: list[str] = []

    class _InteractionStub:
        task_replacement_requested = False
        task_finalization_cancelled = False
        planner_activity = "idle"
        interaction_version = 0

        def set_planner_activity(
            self, activity: str, *, accepting_input: bool = False
        ) -> None:
            del accepting_input
            self.planner_activity = activity

        def wait_for_interaction_change(
            self, version: int, timeout: float = 0.1
        ) -> int:
            del timeout
            return version

        def claim_interrupt_request(self) -> bool:
            events.append("claim_interrupt")
            return True

        def complete_interrupt(self, error: str | None = None) -> None:
            events.append(f"complete_interrupt:{error}")

        def seal_interaction(self) -> None:
            events.append("seal_interaction")

    _, policy = _make_policy_tools(tmp_path)
    orig_cancel = policy.cancel_active_and_wait

    def _tracked_cancel(timeout_s: float | None = None) -> bool:
        events.append("cancel_active_and_wait")
        return orig_cancel(timeout_s=timeout_s)

    monkeypatch.setattr(policy, "cancel_active_and_wait", _tracked_cancel)

    class _CloseTrackedBackend(_ScriptedBackend):
        async def aclose(self) -> None:
            events.append("aclose")
            await super().aclose()

    loop = ContextDriver(_CloseTrackedBackend([]), output_dir=tmp_path)
    try:
        result = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=2,
            dashboard_interaction=_InteractionStub(),  # type: ignore[arg-type]
        )
    finally:
        policy.close()

    assert result.stop_reason == "cancelled"
    assert events.index("claim_interrupt") < events.index("cancel_active_and_wait")
    assert events.index("cancel_active_and_wait") < events.index("aclose")
    assert events.index("aclose") < events.index("complete_interrupt:None")
    assert events.index("complete_interrupt:None") < events.index("seal_interaction")

    # Also verify execution_uncertain during cancelled observation propagates execution_certain=False.
    _, policy2 = _make_policy_tools(tmp_path / "obs_uncertain")
    monkeypatch.setattr(
        "rpent.planner.driver.driver.collect_observation",
        lambda *a, **kw: ObservationSnapshot(
            state={},
            cancelled=True,
            execution_uncertain=True,
        ),
    )
    loop2 = ContextDriver(_ScriptedBackend([]), output_dir=tmp_path / "obs_uncertain")
    try:
        res2 = loop2.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy2,
            max_turns=2,
        )
    finally:
        policy2.close()

    assert res2.stop_reason == "cancelled"
    assert res2.stop_info["execution_certain"] is False


def test_loop_halts_with_execution_state_unknown_on_uncertain_operator_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.context.types import ToolCallPart
    from rpent.tools import ToolResult, tool

    robot, policy = _make_policy_tools(tmp_path)

    @tool(name="request_scene_reset", readonly=False)
    def request_scene_reset() -> ToolResult:
        return ToolResult(data={"ok": False}, execution_uncertain=True)

    robot.add_tool(request_scene_reset, replace=True)

    class _OperatorUncertainBackend(_ScriptedBackend):
        async def submit_turn(self, *, request, tools, timeout_s=None):
            tools.handle(
                ToolCallPart(
                    call_id="op_1",
                    name="request_scene_reset",
                    arguments={},
                )
            )
            return BackendTurnResult(code=None, status="completed")

    loop = ContextDriver(_OperatorUncertainBackend([]), output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=3,
        )
    finally:
        policy.close()

    assert res.stop_reason == "execution_state_unknown"
    assert res.stop_info["execution_certain"] is False


def test_loop_can_retry_in_place_false_when_operator_tool_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.context.types import ToolCallPart
    from rpent.planner.driver import retry as retry_module

    async def _no_wait(_seconds: float, _stop_event: Any) -> bool:
        return False

    monkeypatch.setattr(retry_module, "wait_with_stop", _no_wait)

    policy = _make_operator_policy_tools(tmp_path)
    attempts = 0

    class _RetryAfterOperatorBackend(_ScriptedBackend):
        async def submit_turn(self, *, request, tools, timeout_s=None):
            del request, timeout_s
            nonlocal attempts
            attempts += 1
            res, _ = tools.handle(
                ToolCallPart(
                    call_id="op_1",
                    name="request_scene_reset",
                    arguments={"reason": "check"},
                )
            )
            assert not res.is_error
            return BackendTurnResult(
                code=None, status="error", error="transient", retryable=True
            )

    loop = ContextDriver(_RetryAfterOperatorBackend([]), output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=1,
        )
    finally:
        policy.close()

    assert attempts == 4
    assert res.stats["turns"] == 4


def test_loop_pre_cell_cancellation_and_wall_timeout_halt_before_execute_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. stop_event set when submit_turn returns status="completed" with code.
    _, policy1 = _make_policy_tools(tmp_path / "cancel")
    cancellation = PlannerCancellation()
    executed_cells: list[str] = []

    class _CancelBeforeCellBackend(_ScriptedBackend):
        async def submit_turn(self, **kwargs: Any) -> BackendTurnResult:
            del kwargs
            cancellation.cancel()
            return BackendTurnResult(code="robo.act(delta=1)\n", status="completed")

    loop1 = ContextDriver(_CancelBeforeCellBackend([]), output_dir=tmp_path / "cancel")

    async def _fail_if_exec(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        executed_cells.append("called")
        raise AssertionError("_execute_accepted_cell should not be called")

    monkeypatch.setattr(loop1, "_execute_accepted_cell", _fail_if_exec)
    try:
        res1 = loop1.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy1,
            max_turns=3,
            cancellation=cancellation,
        )
    finally:
        policy1.close()

    assert res1.stop_reason == "cancelled"
    assert executed_cells == []

    # 2. remaining_wall_s() <= 0 when submit_turn returns status="completed" with code.
    from rpent.planner.driver.retry import _RetryBudget

    _, policy2 = _make_policy_tools(tmp_path / "wall")
    remaining = [1.0]
    monkeypatch.setattr(_RetryBudget, "remaining_wall_s", lambda _self: remaining[0])

    class _WallExpireBeforeCellBackend(_ScriptedBackend):
        async def submit_turn(self, **kwargs: Any) -> BackendTurnResult:
            del kwargs
            remaining[0] = 0.0
            return BackendTurnResult(code="robo.act(delta=1)\n", status="completed")

    loop2 = ContextDriver(
        _WallExpireBeforeCellBackend([]),
        planner_timeout_s=1.0,
        output_dir=tmp_path / "wall",
    )

    def _fail_if_policy_exec(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        executed_cells.append("called")
        raise AssertionError("policy2.execute_tool should not be called")

    monkeypatch.setattr(policy2, "execute_tool", _fail_if_policy_exec)
    try:
        res2 = loop2.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy2,
            max_turns=3,
        )
    finally:
        policy2.close()

    assert res2.stop_reason == "wall_budget_exhausted"
    assert executed_cells == []


def test_loop_execution_certain_false_sets_allow_new_session_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = _make_policy_tools(tmp_path)
    monkeypatch.setattr(
        type(policy), "execution_uncertain", property(lambda _self: True)
    )
    backend = _ScriptedBackend(
        [BackendTurnResult(code="robo.finish(status='success', summary='ok')\n")]
    )
    loop = ContextDriver(backend, output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy,
            max_turns=2,
        )
    finally:
        policy.close()

    assert res.stop_info["execution_certain"] is False
    assert res.stop_info["allow_new_session"] is False


def test_custom_strategy_adapt_system_prompt_decoupled_from_history_first(
    tmp_path: Path,
) -> None:
    from rpent.planner.context.strategy import BaseContextStrategy, Item, TurnContext

    class _CustomStrategy(BaseContextStrategy):
        name = "custom_decoupled"
        required_capability = Capability.PROMPT_ONLY

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(ctx.task_prompt),)),),
            )

    _, policy = _make_policy_tools(tmp_path)
    backend = _ScriptedBackend(
        [BackendTurnResult(code="robo.finish(status='success', summary='ok')\n")]
    )
    loop = ContextDriver(backend, strategy=_CustomStrategy(), output_dir=tmp_path)
    try:
        res = loop.solve(
            system_prompt="SYS_CUSTOM",
            user_message="Task",
            toolkit=policy,
            max_turns=2,
        )
    finally:
        policy.close()

    assert res.stop_reason == "finish"
    assert len(backend.calls) == 1
    sent_sys = backend.calls[0]["system_prompt"]
    assert "SYS_CUSTOM" in sent_sys
    assert "full_feedback.history_first.v1" not in sent_sys


def test_custom_strategy_next_overflow_window_recovers_preflight_and_backend_overflow(
    tmp_path: Path,
) -> None:
    from rpent.planner.context.history_first import HistoryFirstStrategy
    from rpent.planner.context.strategy import BaseContextStrategy, Item, TurnContext

    # HistoryFirstStrategy remains fail-closed.
    assert (
        HistoryFirstStrategy().next_overflow_window(400, estimated_tokens=500) is None
    )

    class _ShrinkingStrategy(BaseContextStrategy):
        name = "shrinking_custom"
        required_capability = Capability.PROMPT_ONLY

        def __init__(self) -> None:
            self.windows_seen: list[int] = []

        def build_request(self, ctx: TurnContext) -> Request:
            self.windows_seen.append(ctx.budget.window)
            text = (
                "x " * 1500 if ctx.budget.window > 200 else f"compact:{ctx.task_prompt}"
            )
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(text),)),),
            )

        def next_overflow_window(
            self, current_window: int, *, estimated_tokens: int | None = None
        ) -> int | None:
            del estimated_tokens
            return 150 if current_window > 150 else None

    # 1. Pre-flight InputTokenBudgetExceeded recovery.
    _, policy1 = _make_policy_tools(tmp_path / "preflight")
    strat1 = _ShrinkingStrategy()
    backend1 = _ScriptedBackend(
        [BackendTurnResult(code="robo.finish(status='success', summary='ok')\n")]
    )
    loop1 = ContextDriver(
        backend1,
        strategy=strat1,
        context_window=400,
        output_dir=tmp_path / "preflight",
    )
    try:
        res1 = loop1.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy1,
            max_turns=2,
        )
    finally:
        policy1.close()

    assert res1.stop_reason == "finish"
    assert strat1.windows_seen == [400, 150]
    assert len(backend1.calls) == 1

    # 2. Backend status="token_window_exceeded" recovery.
    class _AlwaysValidThenShrinkStrategy(BaseContextStrategy):
        name = "backend_overflow_custom"
        required_capability = Capability.PROMPT_ONLY

        def __init__(self) -> None:
            self.windows_seen: list[int] = []

        def build_request(self, ctx: TurnContext) -> Request:
            self.windows_seen.append(ctx.budget.window)
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(f"w={ctx.budget.window}"),)),),
            )

        def next_overflow_window(
            self, current_window: int, *, estimated_tokens: int | None = None
        ) -> int | None:
            del estimated_tokens
            return 150 if current_window > 150 else None

    _, policy2 = _make_policy_tools(tmp_path / "backend_ovf")
    strat2 = _AlwaysValidThenShrinkStrategy()
    backend2 = _ScriptedBackend(
        [
            BackendTurnResult(
                code=None,
                status="token_window_exceeded",
                error="context_length_exceeded",
            ),
            BackendTurnResult(code="robo.finish(status='success', summary='ok')\n"),
        ]
    )
    loop2 = ContextDriver(
        backend2,
        strategy=strat2,
        context_window=400,
        output_dir=tmp_path / "backend_ovf",
    )
    try:
        res2 = loop2.solve(
            system_prompt="SYS",
            user_message="Task",
            toolkit=policy2,
            max_turns=2,
        )
    finally:
        policy2.close()

    assert res2.stop_reason == "finish"
    assert strat2.windows_seen == [400, 150]
    assert len(backend2.calls) == 2
