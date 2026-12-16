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

"""Behavioral tests for ``CodexTextBackend`` and ``_codex_config``."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.strategy import Capability, Request
from rpent.planner.context.types import ImagePart, Item, TextPart, ToolCallPart
from rpent.planner.driver.backends._codex_runtime import (
    _BridgeToolkit,
    _codex_disabled_host_skills_override,
    _CodexTurnState,
    _reject_host_mcp_servers,
    build_exception_result,
    build_stateless_codex_config,
    resolve_turn_result,
)
from rpent.planner.driver.backends.codex import CodexTextBackend
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module


def _make_gate(*, turn: int = 1, next_cell_index: int = 1) -> _ToolGate:
    policy_tools = SimpleNamespace(
        finish_result=None,
        operator_tool_names=lambda: (),
        operator_tools=lambda: [],
    )
    gate = _ToolGate(policy_tools)  # type: ignore[arg-type]
    gate.begin_turn(turn=turn, next_cell_index=next_cell_index)
    return gate


def _make_request(
    system: str = "SYS",
    text: str = "STATICDYNAMIC",
    images: tuple[ImagePart, ...] = (),
) -> Request:
    parts: list[Any] = [TextPart(text=text), *images]
    return Request(system=system, items=(Item(role="user", parts=tuple(parts)),))


def test_reject_host_mcp_servers_blocks_active_and_rpent_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = tmp_path / "work"
    cwd.mkdir()

    # Disabled third-party MCP server is allowed.
    (codex_home / "config.toml").write_text(
        "[mcp_servers.other]\nenabled = false\n", encoding="utf-8"
    )
    _reject_host_mcp_servers(str(cwd))

    # Active third-party MCP server is rejected with planner-codex-isolation hint.
    (codex_home / "config.toml").write_text(
        '[mcp_servers.other]\nurl = "http://127.0.0.1:9999"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="planner-codex-isolation"):
        _reject_host_mcp_servers(str(cwd))

    # Even disabled [mcp_servers.rpent] is rejected.
    (codex_home / "config.toml").write_text(
        "[mcp_servers.rpent]\nenabled = false\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="mcp_servers.rpent"):
        _reject_host_mcp_servers(str(cwd))


def test_disabled_host_skills_handles_symlink_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    skills_dir = codex_home / "skills" / "demo"
    skills_dir.mkdir(parents=True)
    skill_file = skills_dir / "SKILL.md"
    skill_file.write_text("# demo\n", encoding="utf-8")
    # Create a directory symlink loop inside skills_dir.
    os.symlink(skills_dir, skills_dir / "loop_back")

    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = tmp_path / "work"
    cwd.mkdir()
    override = _codex_disabled_host_skills_override(str(cwd))
    assert override is not None
    assert str(skill_file.resolve()) in override
    assert "enabled = false" in override


def test_build_stateless_codex_config_enforces_read_only_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = tmp_path / "work"
    cwd.mkdir()

    cfg = build_stateless_codex_config(
        mcp_url="http://127.0.0.1:12345/mcp",
        base_url="https://example.invalid/v1",
        api_key="sk-test",
        cwd=str(cwd),
    )
    overrides = tuple(cfg.config_overrides or ())
    assert any("features.shell_tool=false" == o for o in overrides)
    assert any("features.skip_host_skill_discovery=true" == o for o in overrides)
    assert any("mcp_servers={rpent=" in o for o in overrides)
    assert any("stream_max_retries=0" in o for o in overrides)


def test_codex_backend_accepts_single_cell_and_interrupts_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexTextBackend(
        model="gpt-5.3-codex",
        reasoning_effort="high",
        sandbox="read-only",
        cwd=tmp_path,
    )
    interrupted = False

    gate = _make_gate()

    class _FakeTurn:
        id = "turn_1"

        async def interrupt(self) -> None:
            nonlocal interrupted
            interrupted = True

        async def stream(self) -> AsyncIterator[Any]:
            # Simulate MCP python submission landing before item/completed.
            result_part, _ = gate.handle(
                ToolCallPart(
                    call_id="call_1", name="python", arguments={"code": "x = 42\n"}
                )
            )
            assert result_part.content["accepted"] is True
            yield SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={
                    "token_usage": {
                        "total": {
                            "input_tokens": 120,
                            "cached_input_tokens": 30,
                            "output_tokens": 15,
                            "reasoning_output_tokens": 4,
                        }
                    }
                },
            )
            yield SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "mcpToolCall",
                        "id": "mcp_1",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "x = 42\n"},
                    }
                },
            )
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "interrupted"}},
            )

    class _FakeThread:
        id = "thread_1"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            return _FakeTurn()

    class _FakeCodex:
        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    async def _run() -> Any:
        try:
            return await backend.submit_turn(
                request=_make_request(),
                tools=gate,
            )
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert interrupted is True
    assert res.status == "completed"
    assert res.code == "x = 42\n"
    assert gate.accepted_call_id == "mcp_1"
    assert res.input_tokens == 120
    assert res.cached_input_tokens == 30
    assert res.output_tokens == 15
    assert res.reasoning_output_tokens == 4
    assert res.metadata["thread_id"] == "thread_1"


def test_codex_backend_capacity_retry_aborts_immediately_and_marks_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)

    class _FakeTurn:
        id = "turn_cap"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="error",
                payload={
                    "will_retry": True,
                    "message": "server is overloaded, at capacity",
                },
            )

    class _FakeThread:
        id = "thread_cap"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            return _FakeTurn()

    class _FakeCodex:
        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    async def _run() -> Any:
        try:
            return await backend.submit_turn(
                request=_make_request(text="SD"),
                tools=_make_gate(),
            )
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "error"
    assert res.retryable is True
    assert res.is_capacity is True
    assert backend._needs_reset is True


def test_codex_backend_adapt_system_prompt_rewrites_python_and_injects_async_protocol() -> (
    None
):
    from rpent.prompt.stateless_code import (
        CODEX_ASYNC_TOOL_PROTOCOL,
        PYTHON_TOOL_FORMAT_GUIDANCE,
    )

    backend = CodexTextBackend(model="gpt-5.3-codex")
    assert backend.adapt_system_prompt("") == ""

    raw = (
        "Submit one `python` or `python(code)` call per turn.\n"
        "════════════════════════════════════════\n"
        "API reference\n"
        "════════════════════════════════════════\n"
        "Keep `python` untouched here.\n"
    )
    adapted = backend.adapt_system_prompt(raw)
    head, tail = adapted.split("API reference", 1)
    assert "`tools.mcp__rpent__python`" in head
    assert "`tools.mcp__rpent__python(code)`" in head
    assert CODEX_ASYNC_TOOL_PROTOCOL in head
    assert PYTHON_TOOL_FORMAT_GUIDANCE not in adapted
    assert "Keep `python` untouched here." in tail


def test_codex_backend_read_turn_stream_skips_aclose_when_pending_next_resists_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When pending __anext__() resists cancellation past grace window, skip aclose(), mark reset, and preserve result."""
    from rpent.planner.driver.backends import codex as codex_mod

    monkeypatch.setattr(codex_mod, "_POST_INTERRUPT_TIMEOUT_S", 0.02)
    monkeypatch.setattr(codex_mod, "_STREAM_CLEANUP_GRACE_S", 0.02)

    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate()
    release_stuck_gen = asyncio.Event()

    class _FakeTurn:
        id = "turn_stuck_gen"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            result_part, _ = gate.handle(
                ToolCallPart(
                    call_id="call_stuck", name="python", arguments={"code": "x = 7\n"}
                )
            )
            assert result_part.content["accepted"] is True
            yield SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "mcpToolCall",
                        "id": "mcp_stuck_1",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "x = 7\n"},
                    }
                },
            )
            # Simulate an async generator whose __anext__() does not unwind
            # within _STREAM_CLEANUP_GRACE_S after cancellation.
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                await release_stuck_gen.wait()
                raise

    class _FakeThread:
        id = "thread_stuck"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            return _FakeTurn()

    class _FakeCodex:
        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    async def _run() -> Any:
        try:
            return await backend.submit_turn(
                request=_make_request(text="SD"),
                tools=gate,
            )
        finally:
            release_stuck_gen.set()
            await asyncio.sleep(0)
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "completed"
    assert res.code == "x = 7\n"
    assert gate.accepted_call_id == "mcp_stuck_1"
    assert backend._needs_reset is True


def test_codex_backend_attach_capture_passes_trace_root_and_aclose_finalizes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """attach_capture passes trace_root to config and aclose() calls finalize_codex_capture idempotently once."""
    import openai_codex

    from rpent.planner.driver.backends import codex as codex_mod
    from rpent.planner.utils import http_mcp_server
    from rpent.session import codex_capture

    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)

    # Attaching None or a state without an active task clears capture state.
    backend.attach_capture(None, "conv_0")
    assert backend._trace_root is None
    backend.attach_capture(SimpleNamespace(get_task=lambda: None), "conv_0")
    assert backend._trace_root is None

    env_state = SimpleNamespace(
        get_task=lambda: object(),
        trajectory_dir=tmp_path / "traj",
    )
    backend.attach_capture(env_state, "conv_1")
    expected_trace_root = backend._trace_root
    assert expected_trace_root is not None
    assert expected_trace_root.parent == tmp_path / "traj" / "codex"

    captured_cfg_kwargs: list[dict[str, Any]] = []

    def _fake_build_config(**kwargs: Any) -> Any:
        captured_cfg_kwargs.append(dict(kwargs))
        return SimpleNamespace(config_overrides=())

    class _FakeMcpServer:
        def __init__(self, toolkit: Any) -> None:
            self.url = "http://127.0.0.1:12345/mcp"

        def start(self) -> None:
            return None

        def stop(self, timeout_s: float | None = None) -> bool:
            return True

    class _FakeAsyncCodex:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        async def close(self) -> None:
            return None

    finalized: list[tuple[Any, Path]] = []
    monkeypatch.setattr(codex_mod, "build_stateless_codex_config", _fake_build_config)
    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _FakeMcpServer)
    monkeypatch.setattr(openai_codex, "AsyncCodex", _FakeAsyncCodex)
    monkeypatch.setattr(
        codex_capture,
        "finalize_codex_capture",
        lambda state, root: finalized.append((state, root)),
    )

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        await backend.ensure_runtime_async(None, None, loop)
        await backend.aclose()
        # Second aclose() must be idempotent and NOT call finalize_codex_capture again.
        await backend.aclose()

    asyncio.run(_run())
    assert len(captured_cfg_kwargs) == 1
    assert captured_cfg_kwargs[0]["trace_root"] == expected_trace_root
    assert finalized == [(env_state, expected_trace_root)]


def test_codex_text_backend_capability_and_image_flattening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    assert backend.capability == Capability.PROMPT_ONLY

    captured_inputs: list[list[dict[str, Any]]] = []
    gate = _make_gate()

    class _FakeTurn:
        id = "turn_img"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_img"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            captured_inputs.append(list(turn_input))
            return _FakeTurn()

    class _FakeCodex:
        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = _make_request(
        text="hello ",
        images=(
            ImagePart(data=b"", media_type="image/png", label="empty"),
            ImagePart(
                data=b"\x89PNG\r\n\x1a\n123", media_type="image/png", label="front"
            ),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=gate)
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "no_code"
    assert len(captured_inputs) == 1
    assert captured_inputs[0][0] == {"type": "text", "text": "hello "}
    assert captured_inputs[0][1] == {"type": "text", "text": "[front]"}
    assert captured_inputs[0][2]["type"] == "image"
    assert captured_inputs[0][2]["url"].startswith("data:image/png;base64,")
    assert len(captured_inputs[0]) == 3


def test_tool_gate_bridge_toolkit_routes_python_calls_through_gate() -> None:
    toolkit = _BridgeToolkit()
    # Calling outside an active turn fails closed.
    closed_res = toolkit.execute_tool("python", {"code": "x = 1\n"})
    assert closed_res.is_error is True
    assert closed_res.data["accepted"] is False

    gate = _make_gate(turn=2, next_cell_index=5)
    toolkit.bind_gate(gate)
    ok_res = toolkit.execute_tool("python", {"code": "x = 99\n"})
    assert ok_res.is_error is False
    assert ok_res.data["accepted"] is True
    assert ok_res.data["cell_id"] == "cell_000005"
    assert gate.accepted_code == "x = 99\n"


def test_codex_transport_run_turn_invokes_pre_turn_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    events: list[str] = []

    class _FakeTurn:
        id = "turn_hook"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            events.append("stream")
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_hook_1"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            events.append("turn_start")
            return _FakeTurn()

    class _FakeCodex:
        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            events.append("thread_start")
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    async def _pre_turn(client: Any, thread_id: str) -> None:
        assert isinstance(client, _FakeCodex)
        assert thread_id == "thread_hook_1"
        events.append(f"pre_turn:{thread_id}")

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    async def _run() -> Any:
        try:
            return await backend.run_turn(
                base_instructions="SYS",
                turn_input=[{"type": "text", "text": "hi"}],
                tools=_make_gate(),
                pre_turn_hook=_pre_turn,
            )
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "no_code"
    assert events == ["thread_start", "pre_turn:thread_hook_1", "turn_start", "stream"]


def test_mcp_bridge_stop_waits_on_event_for_to_thread_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from rpent.planner.driver.backends._codex_runtime import _McpBridge
    from rpent.planner.utils import http_mcp_server

    started = threading.Event()
    release_start = threading.Event()
    stop_calls: list[str] = []

    class _FakeServer:
        def __init__(self, toolkit: Any) -> None:
            self.url = "http://127.0.0.1:19999/mcp"

        def start(self) -> None:
            started.set()
            release_start.wait(timeout=2.0)

        def stop(self) -> bool:
            stop_calls.append("stop")
            return True

    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _FakeServer)
    bridge = _McpBridge()

    async def _run() -> None:
        start_task = asyncio.create_task(asyncio.to_thread(bridge.start))
        await asyncio.to_thread(started.wait, 2.0)
        stop_task = asyncio.create_task(
            asyncio.to_thread(lambda: bridge.stop(wait_s=2.0))
        )
        await asyncio.sleep(0.05)
        assert not stop_task.done()
        release_start.set()
        await asyncio.gather(start_task, stop_task)

    asyncio.run(_run())
    assert stop_calls == ["stop"]
    assert not bridge.is_running


def test_mcp_bridge_start_keeps_server_and_logs_warning_when_stop_returns_false(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from rpent.planner.driver.backends._codex_runtime import _McpBridge
    from rpent.planner.utils import http_mcp_server

    class _FailingStopServer:
        def __init__(self, toolkit: Any) -> None:
            self.url = "http://127.0.0.1:19998/mcp"

        def start(self) -> None:
            raise RuntimeError("boom")

        def stop(self) -> bool:
            return False

    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _FailingStopServer)
    bridge = _McpBridge()
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="boom"):
            bridge.start()
    assert bridge.is_running
    assert "did not complete" in caplog.text


def test_codex_safe_interrupt_treats_no_active_turn_as_success() -> None:
    class _NoActiveTurnError(Exception):
        message = "no active turn to interrupt"

    class _Turn:
        async def interrupt(self) -> None:
            raise _NoActiveTurnError("no active turn to interrupt")

    assert asyncio.run(CodexTextBackend._safe_interrupt(_Turn())) is True


def test_codex_read_turn_stream_task_cancel_shields_drain_and_interrupts(
    tmp_path: Path,
) -> None:
    from rpent.planner.driver.backends._codex_runtime import _CodexTurnState

    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate()
    state = _CodexTurnState()
    cancel_event = asyncio.Event()
    interrupt_calls = 0
    stream_started = asyncio.Event()

    class _Turn:
        async def interrupt(self) -> None:
            nonlocal interrupt_calls
            interrupt_calls += 1

        async def stream(self) -> AsyncIterator[Any]:
            stream_started.set()
            await asyncio.sleep(5.0)
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(
            backend._read_turn_stream(
                _Turn(),
                state,
                gate,
                cancel_event,
                loop.time() + 5.0,
                loop,
            )
        )
        await stream_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert interrupt_calls == 1
    assert state.interrupt_sent is True


def test_codex_read_turn_stream_second_cancel_during_drain_reaps_pending_before_aclose(
    tmp_path: Path,
) -> None:
    from rpent.planner.driver.backends._codex_runtime import _CodexTurnState

    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate()
    state = _CodexTurnState()
    cancel_event = asyncio.Event()
    events: list[str] = []
    drain_started = asyncio.Event()
    allow_interrupt = asyncio.Event()
    anext_started = asyncio.Event()

    class _Stream:
        def __aiter__(self) -> "_Stream":
            return self

        async def __anext__(self) -> Any:
            events.append("anext_start")
            anext_started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                events.append("anext_cancelled")
                raise
            raise StopAsyncIteration

        async def aclose(self) -> None:
            events.append("aclose")

    class _Turn:
        async def interrupt(self) -> None:
            drain_started.set()
            await allow_interrupt.wait()

        def stream(self) -> _Stream:
            return _Stream()

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(
            backend._read_turn_stream(
                _Turn(),
                state,
                gate,
                cancel_event,
                loop.time() + 5.0,
                loop,
            )
        )
        await anext_started.wait()
        task.cancel()
        await drain_started.wait()
        # Deliver a second CancelledError while _drain_cancelled_stream is running.
        task.cancel()
        allow_interrupt.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert "anext_cancelled" in events
    assert "aclose" in events
    assert events.index("anext_cancelled") < events.index("aclose")


def test_bridge_toolkit_sets_deferred_capture_on_accepted_python_call(
    tmp_path: Path,
) -> None:
    from rpent.session import EnvState, Payload
    from rpent.session.env_capture import ToolCallCapture

    env_state = EnvState(tmp_path)
    env_state.start_task(instruction="demo", config=Payload("test.config", {}))
    tc_accepted = env_state.register_tool_call(
        planner_id=None,
        origin="mcp_server",
        name="python",
        arguments=Payload("mcp.tool_args", {"code": "x = 1"}),
        status="queued",
    )
    tc_rejected = env_state.register_tool_call(
        planner_id=None,
        origin="mcp_server",
        name="python",
        arguments=Payload("mcp.tool_args", {"code": "y = 2"}),
        status="queued",
    )
    gate = _make_gate()
    bridge = _BridgeToolkit()
    bridge.bind_gate(gate)

    accepted_cap = ToolCallCapture(env_state, tc_accepted)
    with accepted_cap.bind():
        res = bridge.execute_tool("python", {"code": "x = 1"})
    assert res.data["accepted"] is True
    assert accepted_cap.deferred is True
    assert accepted_cap.finished is False
    assert gate.accepted_tool_capture is accepted_cap

    # A subsequent rejected call in the same turn is finished immediately, not deferred.
    rejected_cap = ToolCallCapture(env_state, tc_rejected)
    with rejected_cap.bind():
        rej = bridge.execute_tool("python", {"code": "y = 2"})
    assert rej.data["accepted"] is False
    assert rejected_cap.deferred is False
    assert rejected_cap.finished is True


def test_handle_completed_item_ignores_prior_rejected_python_call() -> None:
    from rpent.planner.driver.backends._codex_runtime import (
        _CodexTurnState,
        handle_completed_item,
    )

    gate = _make_gate()
    state = _CodexTurnState()

    bad_res, _ = gate.handle(
        ToolCallPart(call_id="c_bad", name="python", arguments={"code": "def ("})
    )
    assert bad_res.is_error is True

    ok_res, _ = gate.handle(
        ToolCallPart(call_id="c_ok", name="python", arguments={"code": "x = 1"})
    )
    assert ok_res.content["accepted"] is True

    # Completed item for the prior rejected code must NOT trigger interrupt.
    action_bad = handle_completed_item(
        {
            "type": "mcpToolCall",
            "server": "rpent",
            "tool": "python",
            "status": "completed",
            "id": "item_bad",
            "arguments": {"code": "def ("},
        },
        state,
        gate,
    )
    assert action_bad is None
    assert state.accepted_confirmed is False

    # Completed item for the accepted code triggers interrupt.
    action_ok = handle_completed_item(
        {
            "type": "mcpToolCall",
            "server": "rpent",
            "tool": "python",
            "status": "completed",
            "id": "item_ok",
            "arguments": {"code": "x = 1"},
        },
        state,
        gate,
    )
    assert action_ok == "interrupt"
    assert state.accepted_confirmed is True
    assert gate.accepted_call_id == "item_ok"


def test_context_driver_exposes_backend_trace_stats_in_codex_trace(
    tmp_path: Path,
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.context.history_first import HistoryFirstStrategy
    from rpent.planner.driver.driver import BackendTurnResult, ContextDriver
    from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
    from rpent.session import EnvState
    from rpent.tools import Toolkit
    from rpent.utils.logging import scoped_output_dir

    class _StubToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    class _StubCodexBackend:
        transport_name = "codex"
        submission_tool_name = "python"
        model_name = "gpt-5.4"
        capability = Capability.PROMPT_ONLY
        supports_operator_tools = False
        trace_stats = {"trace_dir": str(tmp_path / "trace"), "turns": 1}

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
            self, *, request: Request, tools: _ToolGate, timeout_s: float | None = None
        ) -> BackendTurnResult:
            del request, timeout_s
            tools.handle(
                ToolCallPart(
                    call_id="fin_1",
                    name="finish",
                    arguments={"status": "success", "summary": "done"},
                )
            )
            return BackendTurnResult(status="completed")

        async def aclose(self) -> None:
            return None

        def cancel(self) -> None:
            return None

    with scoped_output_dir(tmp_path):
        policy = StatelessCodePolicyTools(
            _StubToolkit(tmp_path / "env"),
            output_dir=tmp_path,
        )
        driver = ContextDriver(
            _StubCodexBackend(),  # type: ignore[arg-type]
            strategy=HistoryFirstStrategy(),
            output_dir=tmp_path,
            dashboard_events=NullDashboardEventSink(),
        )
        result = driver.solve(
            system_prompt="SYS",
            user_message="USER",
            toolkit=policy,
        )
    assert result.stats["codex_trace"] == {
        "trace_dir": str(tmp_path / "trace"),
        "turns": 1,
    }


def test_codex_attach_capture_resets_trace_stats_and_binds_mcp_bridge_state(
    tmp_path: Path,
) -> None:
    from rpent.planner.utils.http_mcp_server import HttpMcpServer
    from rpent.session import EnvState

    backend = CodexTextBackend(model="gpt-5.3-codex", cwd=tmp_path)
    server = HttpMcpServer(backend._mcp._toolkit)
    assert backend._mcp._toolkit.optional_state is None
    assert server._toolkit.optional_state is None

    backend._trace_stats = {"trace_dir": str(tmp_path / "stale"), "turns": 2}
    state = EnvState(tmp_path / "env")
    backend.attach_capture(state, "conv-1")

    assert backend.trace_stats is None
    assert backend._mcp._toolkit.optional_state is state
    assert server._toolkit.optional_state is state

    backend._trace_stats = {"trace_dir": str(tmp_path / "run1"), "turns": 1}
    backend.attach_capture(None, "conv-2")

    assert backend.trace_stats is None
    assert backend._mcp._toolkit.optional_state is None
    assert server._toolkit.optional_state is None


def test_codex_runtime_maps_context_window_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _MinimalToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

        def _register_common_tools(self) -> None:
            self.add_tool(self.act)

        @tool(readonly=False)
        def act(self, value: int = 1) -> ToolResult:
            return ToolResult(data={"value": value})

    robot = _MinimalToolkit(tmp_path / "robot")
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


def test_codex_teardown_gives_mcp_stop_bounded_floor(tmp_path: Path) -> None:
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


def test_codex_run_turn_reraises_external_cancel_and_cleans_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _MinimalToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

        def _register_common_tools(self) -> None:
            self.add_tool(self.act)

        @tool(readonly=False)
        def act(self, value: int = 1) -> ToolResult:
            return ToolResult(data={"value": value})

    robot = _MinimalToolkit(tmp_path / "robot")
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


def test_build_context_planner_codex_forwards_base_url_and_disables_operator_tools(
    tmp_path: Path,
) -> None:
    from rpent.planner.base import build_context_planner
    from rpent.planner.context.strategy import (
        BaseContextStrategy,
        Capability,
        Request,
        TurnContext,
    )
    from rpent.planner.driver.backends.codex import CodexItemsBackend

    class _FullStrategy(BaseContextStrategy):
        name = "full_cap"
        required_capability = Capability.FULL

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(ctx.task_prompt),)),),
            )

    text_driver = build_context_planner(
        "codex",
        context_strategy="history_first",
        base_url="http://127.0.0.1:8000/v1",
        output_dir=tmp_path / "text",
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(text_driver.backend, CodexTextBackend)
    assert text_driver.backend.base_url == "http://127.0.0.1:8000/v1"
    assert text_driver.backend.supports_operator_tools is False

    items_driver = build_context_planner(
        "codex",
        strategy=_FullStrategy(),
        base_url="http://127.0.0.1:9000/v1",
        output_dir=tmp_path / "items",
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(items_driver.backend, CodexItemsBackend)
    assert items_driver.backend.base_url == "http://127.0.0.1:9000/v1"
    assert items_driver.backend.supports_operator_tools is False
