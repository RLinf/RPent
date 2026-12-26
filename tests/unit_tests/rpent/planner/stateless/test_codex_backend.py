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

"""Unit tests for ``CodexTextBackend`` and stateless Codex config isolation."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

import pytest

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import ImagePart, Item, TextPart
from rpent.planner.stateless.gate import _ToolGate
from rpent.planner.stateless.model_backends._codex_runtime import (
    _reject_host_mcp_servers,
    build_stateless_codex_config,
)
from rpent.planner.stateless.model_backends.codex import (
    CodexTextBackend,
    _flatten_request_to_turn_input,
)

from .conftest import (
    TINY_PNG,
    install_fake_codex,
    make_mcp_completed_event,
    make_policy_tools,
)


def _sample_request() -> Request:
    return Request(
        system="System rules.",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("Task body."),
                    ImagePart(data=TINY_PNG, label="front"),
                ),
            ),
        ),
    )


def test_flatten_request_to_turn_input_handles_images_and_no_images() -> None:
    with_img = _flatten_request_to_turn_input(_sample_request(), no_images=False)
    assert with_img[0] == {"type": "text", "text": "Task body.\n[front]\n"}
    assert with_img[1]["type"] == "image"
    assert with_img[1]["url"].startswith("data:image/png;base64,")

    # Multi-item requests preserve item order and interleaved image placement.
    multi = Request(
        system="System rules.",
        items=(
            Item(
                role="user",
                parts=(TextPart("Item 1"), ImagePart(data=TINY_PNG, label="cam1")),
            ),
            Item(role="assistant", parts=(TextPart("Item 2"),)),
        ),
    )
    flattened = _flatten_request_to_turn_input(multi, no_images=False)
    assert flattened[0]["type"] == "text" and "Item 1" in flattened[0]["text"]
    assert flattened[1]["type"] == "image"
    assert flattened[2]["type"] == "text" and "Item 2" in flattened[2]["text"]

    no_img = _flatten_request_to_turn_input(_sample_request(), no_images=True)
    assert no_img == [{"type": "text", "text": "Task body."}]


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
    cfg = build_stateless_codex_config(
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


def test_codex_text_backend_happy_path_interrupts_after_accept(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home"))
    tools = make_policy_tools(unsandboxed_worker / "codex_ok")
    backend = CodexTextBackend(cwd=unsandboxed_worker / "cwd")
    interrupted = False

    class _Turn:
        async def interrupt(self) -> None:
            nonlocal interrupted
            interrupted = True

        async def stream(self):
            res = backend._mcp._toolkit.execute_tool("python", {"code": "x = 42"})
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
                backend.submit_turn(request=_sample_request(), tools=gate)
            )
        finally:
            asyncio.run(backend.aclose())
    finally:
        tools.close()

    assert res.status == "completed" and res.code == "x = 42"
    assert res.input_tokens == 120 and res.output_tokens == 25
    assert interrupted is True
    assert len(recorded["closes"]) == 1


def test_codex_text_backend_errors_overflow_timeout_and_cancel(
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
        b1 = CodexTextBackend(cwd=unsandboxed_worker / "cwd1")
        try:
            g1 = _ToolGate(tools)
            g1.begin_turn(turn=1, next_cell_index=1)
            r1 = asyncio.run(b1.submit_turn(request=_sample_request(), tools=g1))
        finally:
            asyncio.run(b1.aclose())
        assert r1.status == "token_window_exceeded"

        # 2. Stream ends without turn/completed -> retryable error.
        class _EofTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                if False:
                    yield None

        install_fake_codex(monkeypatch, lambda *a: _EofTurn())
        b2 = CodexTextBackend(cwd=unsandboxed_worker / "cwd2")
        try:
            g2 = _ToolGate(tools)
            g2.begin_turn(turn=1, next_cell_index=1)
            r2 = asyncio.run(b2.submit_turn(request=_sample_request(), tools=g2))
        finally:
            asyncio.run(b2.aclose())
        assert r2.status == "error" and r2.retryable is True

        # 3. Timeout triggers retryable timeout error; pre-cancelled returns cancelled.
        class _HangTurn:
            async def interrupt(self) -> None:
                return None

            async def stream(self):
                await asyncio.sleep(5.0)
                yield None

        install_fake_codex(monkeypatch, lambda *a: _HangTurn())
        b3 = CodexTextBackend(cwd=unsandboxed_worker / "cwd3")
        try:
            g3 = _ToolGate(tools)
            g3.begin_turn(turn=1, next_cell_index=1)
            r3 = asyncio.run(
                b3.submit_turn(request=_sample_request(), tools=g3, timeout_s=0.05)
            )
            assert r3.status == "error" and r3.retryable is True
            b3.cancel()
            r3_c = asyncio.run(b3.submit_turn(request=_sample_request(), tools=g3))
            assert r3_c.status == "cancelled"
        finally:
            asyncio.run(b3.aclose())
    finally:
        tools.close()


def test_codex_isolation_profiles_non_utf8_prefix_eof_and_real_mcp_loopback(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import urllib.request

    from rpent.planner.stateless.model_backends._codex_runtime import (
        _CodexTurnState,
        _McpBridge,
        _reject_host_mcp_servers,
        dispatch_stream_event,
        resolve_turn_result,
    )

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
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
            assert gate2.accepted_code == "y = 2"
        finally:
            bridge.stop()
    finally:
        tools.close()


def test_codex_backend_sdk_input_types_capture_aclose_and_startup_rollback(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from rpent.session import EnvState
    from rpent.session.planner_capture import start_planner_task

    codex_home = unsandboxed_worker / "sdk_codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    # 1. Verified SDK TextInput/ImageInput, capture finalization with sdk_version,
    #    and skip_reason when close() fails.
    finalize_calls: list[dict[str, Any]] = []

    def _fake_finalize(state: Any, trace_root: Path, *, skip_reason: str | None = None):
        finalize_calls.append({"trace_root": trace_root, "skip_reason": skip_reason})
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
        # Never-started backend does not invoke finalize_codex_capture on aclose().
        unused_backend = CodexTextBackend(cwd=unsandboxed_worker / "unused_cwd")
        unused_backend.attach_capture(env_state, "c0")
        asyncio.run(unused_backend.aclose())
        assert finalize_calls == []

        # Started backend passes TextInput/ImageInput to thread.turn() and forwards
        # skip_reason + sdk_version when close() raises.
        backend = CodexTextBackend(cwd=unsandboxed_worker / "started_cwd")
        backend.attach_capture(env_state, "c1")
        try:
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            asyncio.run(backend.submit_turn(request=_sample_request(), tools=gate))
            turn_input, _ = recorded["turns"][0]
            assert isinstance(turn_input[0], fake_sdk.TextInput)
            assert isinstance(turn_input[1], fake_sdk.ImageInput)
        finally:
            with pytest.raises(RuntimeError, match="close boom"):
                asyncio.run(backend.aclose())
        assert len(finalize_calls) == 1
        assert "close boom" in (finalize_calls[0]["skip_reason"] or "")
        assert backend.extra_stats()["codex_trace"]["sdk_version"] == "0.0.0-test"

        # 2. If AsyncCodex(cfg) fails during _ensure_runtime, _mcp is rolled back.
        def _boom_codex(cfg: Any) -> Any:
            raise RuntimeError("spawn failed")

        monkeypatch.setattr(fake_sdk, "AsyncCodex", _boom_codex)
        rollback_backend = CodexTextBackend(cwd=unsandboxed_worker / "rollback_cwd")
        with pytest.raises(RuntimeError, match="spawn failed"):
            asyncio.run(rollback_backend._ensure_runtime())
        assert rollback_backend._mcp.is_running is False
    finally:
        tools.close()


def test_codex_teardown_timeout_non_retryable_override_and_inflight_cancel(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.stateless.model_backends._codex_runtime import (
        _CodexTurnState,
        resolve_turn_result,
    )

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
        from rpent.planner.stateless.model_backends._codex_runtime import (
            dispatch_stream_event,
        )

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
        b_reset = CodexTextBackend(cwd=unsandboxed_worker / "reset_cwd")
        try:
            g_reset = _ToolGate(tools)
            g_reset.begin_turn(turn=1, next_cell_index=1)
            asyncio.run(b_reset.submit_turn(request=_sample_request(), tools=g_reset))
            b_reset._needs_reset = True
            g_reset2 = _ToolGate(tools)
            g_reset2.begin_turn(turn=2, next_cell_index=1)
            r_teardown = asyncio.run(
                b_reset.submit_turn(request=_sample_request(), tools=g_reset2)
            )
            assert r_teardown.status == "error" and r_teardown.retryable is False
            assert "codex close hung" in (r_teardown.error or "")
        finally:
            asyncio.run(b_reset.aclose())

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
        b_cancel = CodexTextBackend(cwd=unsandboxed_worker / "cancel_cwd")
        try:
            g_cancel = _ToolGate(tools)
            g_cancel.begin_turn(turn=1, next_cell_index=1)

            async def _run_cancel() -> None:
                task = asyncio.create_task(
                    b_cancel.submit_turn(request=_sample_request(), tools=g_cancel)
                )
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            asyncio.run(_run_cancel())
        finally:
            asyncio.run(b_cancel.aclose())
    finally:
        tools.close()


def test_codex_backend_captures_reasoning_and_encrypted_content_without_duplication(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home_rs"))
    tools = make_policy_tools(unsandboxed_worker / "codex_reasoning")

    class _ReasoningTurn:
        async def interrupt(self) -> None:
            return None

        async def stream(self):
            # Case 1: item/completed arrives before rawResponseItem/completed for same id.
            yield types.SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": ["step one"],
                        "content": ["detailed reasoning"],
                    }
                },
            )
            yield types.SimpleNamespace(
                method="rawResponseItem/completed",
                payload={
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{"type": "summary_text", "text": "step one"}],
                        "encrypted_content": "enc_blob_1",
                    }
                },
            )
            # Case 2: rawResponseItem/completed arrives before item/completed for same id.
            yield types.SimpleNamespace(
                method="rawResponseItem/completed",
                payload={
                    "item": {
                        "type": "reasoning",
                        "id": "rs_2",
                        "summary": [],
                        "encrypted_content": "enc_blob_2",
                    }
                },
            )
            yield types.SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "reasoning",
                        "id": "rs_2",
                        "summary": ["second step"],
                        "content": [],
                    }
                },
            )
            yield types.SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    install_fake_codex(monkeypatch, lambda *a: _ReasoningTurn())
    backend = CodexTextBackend(cwd=unsandboxed_worker / "cwd_rs")
    try:
        try:
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            res = asyncio.run(
                backend.submit_turn(request=_sample_request(), tools=gate)
            )
        finally:
            asyncio.run(backend.aclose())
    finally:
        tools.close()

    assert res.status == "no_code"
    assert len(res.thinking_parts) == 2
    p1, p2 = res.thinking_parts
    assert p1.id == "rs_1"
    assert p1.text == "step one\ndetailed reasoning"
    assert p1.signature == "enc_blob_1"
    assert p1.provider_name == "codex"
    assert p2.id == "rs_2"
    assert p2.text == "second step"
    assert p2.signature == "enc_blob_2"
    assert p2.provider_name == "codex"


def test_codex_runtime_unwraps_real_response_item_and_handles_text_none(
    unsandboxed_worker: Path,
) -> None:
    from openai_codex.generated.v2_all import ResponseItem

    from rpent.planner.stateless.model_backends._codex_runtime import (
        _CodexTurnState,
        _extract_reasoning_text,
        dispatch_stream_event,
    )

    tools = make_policy_tools(unsandboxed_worker / "codex_real_item")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        state = _CodexTurnState()
        real_item = ResponseItem.model_validate(
            {
                "type": "reasoning",
                "id": "rs_real_1",
                "summary": [{"type": "summary_text", "text": "plan summary"}],
                "content": [
                    {"type": "reasoning_text", "text": "detailed chain"},
                    {"type": "text", "text": "extra text"},
                ],
                "encrypted_content": "enc_real_1",
            }
        )
        evt = types.SimpleNamespace(
            method="rawResponseItem/completed",
            payload={"item": real_item},
        )
        assert dispatch_stream_event(evt, state, gate) is None
        assert len(state.thinking_parts) == 1
        part = state.thinking_parts[0]
        assert part.id == "rs_real_1"
        assert part.text == "plan summary\ndetailed chain\nextra text"
        assert part.signature == "enc_real_1"
        assert part.provider_name == "codex"

        # text=None must never be coerced into the literal string "None".
        none_item = {
            "type": "reasoning",
            "id": "rs_none",
            "summary": [{"type": "summary_text", "text": None}],
            "content": [{"type": "reasoning_text", "text": None}, "valid"],
        }
        assert _extract_reasoning_text(none_item) == "valid"

        # Repeated lines are preserved verbatim without value-based deduplication.
        repeated_item = {
            "type": "reasoning",
            "id": "rs_rep",
            "summary": [{"type": "summary_text", "text": "same line"}],
            "content": [
                {"type": "reasoning_text", "text": "same line"},
                {"type": "reasoning_text", "text": "same line"},
            ],
        }
        assert (
            _extract_reasoning_text(repeated_item) == "same line\nsame line\nsame line"
        )
    finally:
        tools.close()


def test_codex_turn_state_record_thinking_no_idless_cross_merge_and_per_field_merge(
    unsandboxed_worker: Path,
) -> None:
    from rpent.planner.stateless.model_backends._codex_runtime import (
        _CodexTurnState,
        dispatch_stream_event,
    )

    # 1. Negative test: ID-less entry is NOT cross-merged into a subsequent/preceding
    #    entry that has an item_id or signature; only adjacent exact duplicate ID-less
    #    entries are deduplicated.
    state = _CodexTurnState()
    state.record_thinking(text="step one", signature=None, item_id=None)
    state.record_thinking(text="step one", signature=None, item_id=None)
    assert len(state.thinking_parts) == 1

    state.record_thinking(text="step one\ndetail", signature="enc_1", item_id="rs_1")
    assert len(state.thinking_parts) == 2
    assert state.thinking_parts[0].id is None
    assert state.thinking_parts[0].signature is None
    assert state.thinking_parts[1].id == "rs_1"
    assert state.thinking_parts[1].signature == "enc_1"

    state.record_thinking(text="step two", signature="enc_2", item_id="rs_2")
    state.record_thinking(text="step two", signature=None, item_id=None)
    assert len(state.thinking_parts) == 4
    assert state.thinking_parts[2].id == "rs_2"
    assert state.thinking_parts[2].signature == "enc_2"
    assert state.thinking_parts[3].id is None
    assert state.thinking_parts[3].signature is None

    # 2. Same-ID per-field summary/raw_content merge preserves non-substring text;
    #    conflicting non-empty signatures are kept separately without overwriting.
    merged_state = _CodexTurnState()
    merged_state.record_thinking(
        text="alpha",
        signature="sig_first",
        item_id="rs_m",
        summary=("alpha",),
        raw_content=(),
    )
    merged_state.record_thinking(
        text="beta",
        signature=None,
        item_id="rs_m",
        summary=("gamma",),
        raw_content=("raw line 1", "raw line 1"),
    )
    assert len(merged_state.thinking_parts) == 1
    mp = merged_state.thinking_parts[0]
    assert mp.id == "rs_m"
    assert mp.signature == "sig_first"
    assert mp.text == "alpha\ngamma\nraw line 1\nraw line 1"
    assert mp.provider_details is not None
    assert mp.provider_details["summary"] == ("alpha", "gamma")
    assert mp.provider_details["raw_content"] == ("raw line 1", "raw line 1")

    merged_state.record_thinking(
        text="delta",
        signature="sig_conflict",
        item_id="rs_m",
        summary=("delta",),
        raw_content=(),
    )
    assert len(merged_state.thinking_parts) == 2
    assert merged_state.thinking_parts[0].signature == "sig_first"
    assert merged_state.thinking_parts[1].signature == "sig_conflict"
    assert merged_state.thinking_parts[1].text == "delta"

    # 3. Single summary without raw_content leaves provider_details as None.
    simple_state = _CodexTurnState()
    simple_state.record_thinking(
        text="only one",
        signature="sig_only",
        item_id="rs_simple",
        summary=("only one",),
        raw_content=(),
    )
    assert simple_state.thinking_parts[0].provider_details is None

    # 4. Rejected mcpToolCall clears thinking ONLY when tools.accepted_cell is None.
    tools = make_policy_tools(unsandboxed_worker / "codex_reject_clear")
    try:
        gate_open = _ToolGate(tools)
        gate_open.begin_turn(turn=1, next_cell_index=1)
        gate_open._submit_python({"code": "def bad(:"})
        s_clear = _CodexTurnState()
        s_clear.record_thinking(text="bad attempt", signature="sig_b", item_id="rs_b")
        rejected_evt = types.SimpleNamespace(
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
        dispatch_stream_event(rejected_evt, s_clear, gate_open)
        assert s_clear.thinking_parts == []

        gate_accepted = _ToolGate(tools)
        gate_accepted.begin_turn(turn=2, next_cell_index=1)
        gate_accepted._submit_python({"code": "x = 1"})
        s_keep = _CodexTurnState()
        s_keep.record_thinking(
            text="accepted thought", signature="sig_a", item_id="rs_a"
        )
        dispatch_stream_event(rejected_evt, s_keep, gate_accepted)
        assert [p.id for p in s_keep.thinking_parts] == ["rs_a"]
    finally:
        tools.close()


def test_codex_text_backend_rejects_empty_thread_id(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setenv("CODEX_HOME", str(unsandboxed_worker / "clean_codex_home_eid"))
    tools = make_policy_tools(unsandboxed_worker / "codex_empty_tid")

    class _FakeTurn:
        async def interrupt(self) -> None:
            return None

        async def stream(self):
            if False:
                yield None

    install_fake_codex(monkeypatch, lambda *a: _FakeTurn())
    fake_sdk = sys.modules["openai_codex"]
    orig_cls = fake_sdk.AsyncCodex

    class _EmptyThreadIdCodex(orig_cls):  # type: ignore[misc,valid-type]
        async def thread_start(self, **kwargs: Any) -> Any:
            thread = await super().thread_start(**kwargs)
            thread.id = ""
            return thread

    monkeypatch.setattr(fake_sdk, "AsyncCodex", _EmptyThreadIdCodex)
    backend = CodexTextBackend(cwd=unsandboxed_worker / "cwd_empty_tid")
    try:
        try:
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            res = asyncio.run(
                backend.submit_turn(request=_sample_request(), tools=gate)
            )
        finally:
            asyncio.run(backend.aclose())
    finally:
        tools.close()

    assert res.status == "error"
    assert "thread_start did not return a thread id" in (res.error or "")
    assert backend._needs_reset is True
