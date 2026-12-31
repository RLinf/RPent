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

"""Unit tests for ``CodexLentoRuntime`` and Codex MCP config isolation."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from rpent.planner.codex_lento.codex_runtime import (
    CodexLentoRuntime,
    _CodexTurnState,
    _McpBridge,
    _reject_host_mcp_servers,
    _to_codex_sdk_input,
    build_codex_lento_config,
    dispatch_stream_event,
    resolve_turn_result,
)
from rpent.planner.codex_lento.gate import _ToolGate

from .conftest import (
    TINY_PNG,
    install_fake_codex,
    make_mcp_completed_event,
    make_policy_tools,
)


def _sample_turn_input() -> list[dict[str, Any]]:
    b64 = base64.b64encode(TINY_PNG).decode("ascii")
    return [
        {"type": "text", "text": "Task body.\n[front]\n"},
        {"type": "image", "url": f"data:image/png;base64,{b64}"},
    ]


def test_to_codex_sdk_input_converts_text_image_and_local_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_codex(monkeypatch, lambda *a: None)
    fake_sdk = sys.modules["openai_codex"]
    converted = _to_codex_sdk_input(
        [
            {"type": "text", "text": "hello"},
            {"type": "image", "url": "data:image/png;base64,abc"},
            {"type": "local_image", "path": "/tmp/cam.png"},
        ],
        fake_sdk,
    )
    assert isinstance(converted[0], fake_sdk.TextInput)
    assert converted[0].text == "hello"
    assert isinstance(converted[1], fake_sdk.ImageInput)
    assert converted[1].url == "data:image/png;base64,abc"
    assert isinstance(converted[2], fake_sdk.LocalImageInput)
    assert converted[2].path == "/tmp/cam.png"


def test_codex_config_isolation_rejects_host_mcp_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = tmp_path / "work"
    cwd.mkdir()

    # Clean host config builds isolated overrides with skip_host_skill_discovery.
    install_fake_codex(monkeypatch, lambda *a: None)
    cfg = build_codex_lento_config(
        mcp_url="http://127.0.0.1:9999/mcp",
        base_url=None,
        api_key=None,
        cwd=str(cwd),
    )
    overrides = "\n".join(cfg.config_overrides)
    assert "features.shell_tool=false" in overrides
    assert "features.skip_host_skill_discovery=true" in overrides
    assert "http://127.0.0.1:9999/mcp" in overrides

    # Host config with active mcp_servers is rejected.
    (codex_home / "config.toml").write_text(
        '[mcp_servers.extra]\nurl = "http://localhost:1234"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="extra mcp_servers"):
        _reject_host_mcp_servers(str(cwd))

    # Disabled [mcp_servers.rpent] is still rejected.
    (codex_home / "config.toml").write_text(
        "[mcp_servers.rpent]\nenabled = false\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"\[mcp_servers\.rpent\]"):
        _reject_host_mcp_servers(str(cwd))


def test_codex_lento_runtime_happy_path_interrupts_after_accept(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    tools = make_policy_tools(unsandboxed_worker / "codex_ok")
    runtime = CodexLentoRuntime(cwd=unsandboxed_worker / "cwd")
    interrupted = False

    class _Turn:
        async def interrupt(self) -> None:
            nonlocal interrupted
            interrupted = True

        async def stream(self):
            res = runtime._mcp._toolkit.execute_tool("python", {"code": "x = 42"})
            assert res.data["accepted"] is True
            yield types.SimpleNamespace(
                method="thread/tokenUsage/updated",
                payload={"token_usage": {"input_tokens": 120, "output_tokens": 25}},
            )
            yield make_mcp_completed_event("x = 42")
            yield types.SimpleNamespace(
                method="turn/completed", payload={"turn": {"status": "interrupted"}}
            )

    recorded = install_fake_codex(monkeypatch, lambda *a: _Turn())
    try:
        try:
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            res = asyncio.run(
                runtime.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=gate,
                )
            )
        finally:
            asyncio.run(runtime.aclose())
    finally:
        tools.close()

    assert res.status == "completed" and res.code == "x = 42"
    assert res.input_tokens == 120 and res.output_tokens == 25
    assert interrupted is True
    assert len(recorded["closes"]) == 1


def test_codex_lento_runtime_errors_overflow_timeout_and_cancel(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    tools = make_policy_tools(unsandboxed_worker / "codex_err")
    try:
        # 1. Context-window failure from turn/completed -> token_window_exceeded.
        class _OverflowTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                yield types.SimpleNamespace(
                    method="turn/completed",
                    payload={
                        "turn": {
                            "status": "failed",
                            "error": {"message": "context_length_exceeded"},
                        }
                    },
                )

        install_fake_codex(monkeypatch, lambda *a: _OverflowTurn())
        r_overflow = CodexLentoRuntime(cwd=unsandboxed_worker / "cwd1")
        try:
            g1 = _ToolGate(tools)
            g1.begin_turn(turn=1, next_cell_index=1)
            res1 = asyncio.run(
                r_overflow.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g1,
                )
            )
        finally:
            asyncio.run(r_overflow.aclose())
        assert res1.status == "token_window_exceeded"

        # 2. Stream ends without turn/completed -> retryable error.
        class _EofTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                if False:
                    yield None

        install_fake_codex(monkeypatch, lambda *a: _EofTurn())
        r_eof = CodexLentoRuntime(cwd=unsandboxed_worker / "cwd2")
        try:
            g2 = _ToolGate(tools)
            g2.begin_turn(turn=1, next_cell_index=1)
            res2 = asyncio.run(
                r_eof.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g2,
                )
            )
        finally:
            asyncio.run(r_eof.aclose())
        assert res2.status == "error" and res2.retryable is True

        # 3. Timeout triggers retryable timeout error; pre-cancelled returns cancelled.
        class _HangTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                await asyncio.sleep(5.0)
                yield None

        install_fake_codex(monkeypatch, lambda *a: _HangTurn())
        r_hang = CodexLentoRuntime(cwd=unsandboxed_worker / "cwd3")
        try:
            g3 = _ToolGate(tools)
            g3.begin_turn(turn=1, next_cell_index=1)
            res3 = asyncio.run(
                r_hang.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g3,
                    timeout_s=0.05,
                )
            )
            assert res3.status == "error" and res3.retryable is True
            r_hang.cancel()
            res3_c = asyncio.run(
                r_hang.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g3,
                )
            )
            assert res3_c.status == "cancelled"
        finally:
            asyncio.run(r_hang.aclose())
    finally:
        tools.close()


def test_codex_isolation_profiles_non_utf8_prefix_eof_and_real_mcp_loopback(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. [profiles.<name>.mcp_servers] and non-UTF-8 config files are rejected.
    codex_home = unsandboxed_worker / "prof_codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    cwd = unsandboxed_worker / "prof_cwd"
    cwd.mkdir()

    (codex_home / "config.toml").write_text(
        '[profiles.work.mcp_servers.extra]\nurl = "http://127.0.0.1:9999/mcp"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="profiles.work.mcp_servers"):
        _reject_host_mcp_servers(str(cwd))

    (codex_home / "config.toml").write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(RuntimeError, match="Cannot verify Codex MCP isolation"):
        _reject_host_mcp_servers(str(cwd))
    (codex_home / "config.toml").unlink()

    # 2. Prefixed mcp__rpent__python event confirms acceptance and mid-turn EOF forces reset.
    tools = make_policy_tools(unsandboxed_worker / "codex_prefix")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        gate._submit_python({"code": "x = 1"})

        state = _CodexTurnState()
        prefixed_evt = types.SimpleNamespace(
            method="item/completed",
            payload={
                "item": {
                    "type": "mcpToolCall",
                    "server": "rpent",
                    "tool": "mcp__rpent__python",
                    "status": "completed",
                    "arguments": {"code": "x = 1"},
                }
            },
        )
        assert dispatch_stream_event(prefixed_evt, state, gate) == "interrupt"
        assert state.accepted_confirmed is True

        # Stream EOF without turn/completed -> needs_reset=True even after accepted cell.
        res, needs_reset = resolve_turn_result(
            state, gate, elapsed_s=0.1, timeout_s=10.0, cancelled=False
        )
        assert res.status == "completed" and res.code == "x = 1"
        assert needs_reset is True

        # 3. Real loopback HttpMcpServer accepts tools/call over HTTP.
        bridge = _McpBridge()
        gate2 = _ToolGate(tools)
        gate2.begin_turn(turn=2, next_cell_index=1)
        bridge.bind_gate(gate2)
        bridge.start()
        try:
            assert bridge.url is not None
            payload = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "python", "arguments": {"code": "y = 2"}},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                bridge.url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=5) as resp:
                assert resp.status == 200
            assert gate2.accepted_code == "y = 2"
        finally:
            bridge.stop()
    finally:
        tools.close()


def test_codex_runtime_sdk_input_types_capture_aclose_and_startup_rollback(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import EnvState
    from rpent.session.planner_capture import start_planner_task

    codex_home = unsandboxed_worker / "sdk_codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    # 1. Verified SDK TextInput/ImageInput, capture finalization with backend="codex_lento",
    #    sdk_version, and skip_reason when close() fails.
    finalize_calls: list[dict[str, Any]] = []

    def _fake_finalize(
        state: Any,
        trace_root: Path,
        *,
        skip_reason: str | None = None,
        backend: str = "codex",
    ) -> dict[str, Any]:
        finalize_calls.append(
            {
                "trace_root": trace_root,
                "skip_reason": skip_reason,
                "backend": backend,
            }
        )
        return {"bundles": 1, "errors": [skip_reason] if skip_reason else []}

    monkeypatch.setattr(
        "rpent.session.codex_capture.finalize_codex_capture", _fake_finalize
    )

    class _SimpleTurn:
        async def interrupt(self) -> None:
            return None

        async def stream(self):
            yield types.SimpleNamespace(
                method="turn/completed", payload={"turn": {"status": "completed"}}
            )

    recorded = install_fake_codex(
        monkeypatch,
        lambda *a: _SimpleTurn(),
        close_hook=lambda: (_ for _ in ()).throw(RuntimeError("close boom")),
    )
    fake_sdk = sys.modules["openai_codex"]

    tools = make_policy_tools(unsandboxed_worker / "codex_sdk_types")
    try:
        env_state = EnvState(unsandboxed_worker / "codex_cap_env")
        start_planner_task(
            env_state, instruction="go", system_prompt="sys", config={}, tools=()
        )
        # Never-started runtime does not invoke finalize_codex_capture on aclose().
        unused_runtime = CodexLentoRuntime(cwd=unsandboxed_worker / "unused_cwd")
        unused_runtime.attach_capture(env_state, "c0")
        asyncio.run(unused_runtime.aclose())
        assert finalize_calls == []

        # Started runtime passes TextInput/ImageInput to thread.turn() and forwards
        # backend="codex_lento", skip_reason, and sdk_version when close() raises.
        runtime = CodexLentoRuntime(cwd=unsandboxed_worker / "started_cwd")
        runtime.attach_capture(env_state, "c1")
        try:
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            asyncio.run(
                runtime.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=gate,
                )
            )
            turn_input, _ = recorded["turns"][0]
            assert isinstance(turn_input[0], fake_sdk.TextInput)
            assert isinstance(turn_input[1], fake_sdk.ImageInput)
        finally:
            with pytest.raises(RuntimeError, match="close boom"):
                asyncio.run(runtime.aclose())
        assert len(finalize_calls) == 1
        assert finalize_calls[0]["backend"] == "codex_lento"
        assert "close boom" in (finalize_calls[0]["skip_reason"] or "")
        assert runtime.extra_stats()["codex_trace"]["sdk_version"] == "0.0.0-test"

        # 2. If AsyncCodex(cfg) fails during _ensure_runtime, _mcp is rolled back.
        def _boom_codex(cfg: Any) -> Any:
            raise RuntimeError("spawn failed")

        monkeypatch.setattr(fake_sdk, "AsyncCodex", _boom_codex)
        rollback_runtime = CodexLentoRuntime(cwd=unsandboxed_worker / "rollback_cwd")
        with pytest.raises(RuntimeError, match="spawn failed"):
            asyncio.run(rollback_runtime._ensure_runtime())
        assert rollback_runtime._mcp.is_running is False
    finally:
        tools.close()


def test_codex_teardown_timeout_non_retryable_override_and_inflight_cancel(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home_2"))
    tools = make_policy_tools(unsandboxed_worker / "codex_edge")
    try:
        # 1. Explicit non-retryable terminal error stays retryable=False even with retry_count > 0.
        state = _CodexTurnState(
            retry_count=2,
            turn_finished=True,
            turn_failed_msg="insufficient_quota",
            turn_failed_payload={"status_code": 429, "message": "insufficient_quota"},
        )
        gate0 = _ToolGate(tools)
        gate0.begin_turn(turn=1, next_cell_index=1)
        res0, _ = resolve_turn_result(
            state, gate0, elapsed_s=0.1, timeout_s=10.0, cancelled=False
        )
        assert res0.status == "error" and res0.retryable is False

        # Nested SDK error payload preserves retryable HTTP 503 status, and
        # turn/completed with error=None does not mask stream_error.
        nested_state = _CodexTurnState(
            stream_error="upstream failed",
            stream_error_payload={
                "error": {"codex_error_info": {"http_status_code": 503}}
            },
        )
        nested_state.apply_turn_completed(
            {"turn": {"status": "failed", "error": None}}, capture_error=True
        )
        nested_res, _ = resolve_turn_result(
            nested_state, gate0, elapsed_s=0.1, timeout_s=10.0, cancelled=False
        )
        assert (
            nested_res.status == "error"
            and nested_res.retryable is True
            and nested_res.error == "upstream failed"
        )

        # Repeated invalid python submissions interrupt the turn after the cap
        # and resolve to invalid_submission.
        reject_gate = _ToolGate(tools)
        reject_gate.begin_turn(turn=1, next_cell_index=1)
        reject_state = _CodexTurnState()
        bad_event = types.SimpleNamespace(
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
        actions = []
        for _ in range(3):
            reject_gate._submit_python({"code": "def bad(:"})
            actions.append(dispatch_stream_event(bad_event, reject_state, reject_gate))
        assert actions == [None, None, "interrupt"]
        reject_state.turn_finished = True
        reject_res, _ = resolve_turn_result(
            reject_state, reject_gate, elapsed_s=0.1, timeout_s=10.0, cancelled=False
        )
        assert reject_res.status == "invalid_submission"

        # 2. Teardown TimeoutError during _needs_reset preserves real error and retryable=False.
        class _OkTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                yield types.SimpleNamespace(
                    method="turn/completed", payload={"turn": {"status": "completed"}}
                )

        close_calls = 0

        def _timeout_close() -> None:
            nonlocal close_calls
            close_calls += 1
            if close_calls == 1:
                raise TimeoutError("codex close hung")

        install_fake_codex(monkeypatch, lambda *a: _OkTurn(), close_hook=_timeout_close)
        r_reset = CodexLentoRuntime(cwd=unsandboxed_worker / "reset_cwd")
        try:
            g_reset = _ToolGate(tools)
            g_reset.begin_turn(turn=1, next_cell_index=1)
            asyncio.run(
                r_reset.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g_reset,
                )
            )
            r_reset._needs_reset = True
            g_reset2 = _ToolGate(tools)
            g_reset2.begin_turn(turn=2, next_cell_index=1)
            r_teardown = asyncio.run(
                r_reset.submit_turn(
                    system_prompt="System rules.",
                    turn_input=_sample_turn_input(),
                    tools=g_reset2,
                )
            )
            assert r_teardown.status == "error" and r_teardown.retryable is False
            assert "codex close hung" in (r_teardown.error or "")
        finally:
            asyncio.run(r_reset.aclose())

        # 3. External in-flight task.cancel() propagates CancelledError.
        entered = asyncio.Event()

        class _WaitTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                entered.set()
                await asyncio.sleep(10.0)
                yield None

        install_fake_codex(monkeypatch, lambda *a: _WaitTurn())
        r_cancel = CodexLentoRuntime(cwd=unsandboxed_worker / "cancel_cwd")
        try:
            g_cancel = _ToolGate(tools)
            g_cancel.begin_turn(turn=1, next_cell_index=1)

            async def _run_cancel() -> None:
                task = asyncio.create_task(
                    r_cancel.submit_turn(
                        system_prompt="System rules.",
                        turn_input=_sample_turn_input(),
                        tools=g_cancel,
                    )
                )
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            asyncio.run(_run_cancel())
        finally:
            asyncio.run(r_cancel.aclose())
    finally:
        tools.close()
