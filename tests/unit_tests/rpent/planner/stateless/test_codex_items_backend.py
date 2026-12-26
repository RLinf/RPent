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

"""Unit tests for ``CodexItemsBackend``."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai_codex.generated.v2_all import (
    ResponseItem,
    ThreadInjectItemsParams,
    ThreadInjectItemsResponse,
)

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    InvalidRequestError,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.stateless.gate import _ToolGate
from rpent.planner.stateless.model_backends import (
    CodexItemsBackend,
    CodexTextBackend,
)
from rpent.planner.stateless.model_backends.codex import _BaseCodexBackend

from .conftest import TINY_PNG, install_fake_codex, make_mcp_completed_event


def _make_gate(*, turn: int = 1, next_cell_index: int = 1) -> _ToolGate:
    policy_tools = SimpleNamespace(
        finish_result=None,
        operator_tool_names=lambda: (),
        operator_tools=lambda: [],
    )
    gate = _ToolGate(policy_tools)  # type: ignore[arg-type]
    gate.begin_turn(turn=turn, next_cell_index=next_cell_index)
    return gate


def _install_fake_codex_with_inject(
    monkeypatch: pytest.MonkeyPatch,
    turn_factory: Any,
    *,
    rpc_calls: list[tuple[str, dict[str, Any]]] | None = None,
    events: list[str] | None = None,
) -> dict[str, list[Any]]:
    recorded = install_fake_codex(monkeypatch, turn_factory)
    fake_v2 = sys.modules["openai_codex.generated.v2_all"]
    fake_v2.ResponseItem = ResponseItem
    fake_v2.ThreadInjectItemsParams = ThreadInjectItemsParams
    fake_v2.ThreadInjectItemsResponse = ThreadInjectItemsResponse
    fake_sdk = sys.modules["openai_codex"]
    orig_codex_cls = fake_sdk.AsyncCodex

    class _RpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            if events is not None:
                events.append(f"rpc:{method}")
            if rpc_calls is not None:
                rpc_calls.append((method, params))
            if method == "thread/inject_items":
                ThreadInjectItemsParams.model_validate(params)
                return ThreadInjectItemsResponse.model_validate({})
            return SimpleNamespace()

    class _FakeCodexWithRpc(orig_codex_cls):  # type: ignore[misc,valid-type]
        def __init__(self, cfg: Any) -> None:
            super().__init__(cfg)
            self._client = _RpcClient()

        async def thread_start(self, **kwargs: Any) -> Any:
            if events is not None:
                events.append("thread_start")
            thread = await super().thread_start(**kwargs)
            orig_turn = thread.turn

            async def _wrapped_turn(turn_input: Any, **t_kwargs: Any) -> Any:
                if events is not None:
                    events.append("turn_start")
                return await orig_turn(turn_input, **t_kwargs)

            thread.turn = _wrapped_turn
            return thread

    fake_sdk.AsyncCodex = _FakeCodexWithRpc
    return recorded


def test_codex_items_backend_metadata_and_inheritance() -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex")
    assert isinstance(backend, _BaseCodexBackend)
    assert issubclass(CodexTextBackend, _BaseCodexBackend)
    assert backend.transport_name == "codex-items"
    assert backend.submission_tool_name == "tools.mcp__rpent__python"


def test_codex_items_backend_skips_inject_items_for_single_user_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeTurn:
        id = "turn_single"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    recorded = _install_fake_codex_with_inject(
        monkeypatch, lambda *a: _FakeTurn(), rpc_calls=rpc_calls
    )
    fake_sdk = sys.modules["openai_codex"]

    req = Request(
        system="SYS_SINGLE",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("hello "),
                    ImagePart(data=TINY_PNG, label="cam"),
                ),
            ),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=_make_gate())
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "no_code"
    assert rpc_calls == []
    assert recorded["thread_starts"][0]["base_instructions"] == "SYS_SINGLE"
    turn_input, _ = recorded["turns"][0]
    assert isinstance(turn_input[0], fake_sdk.TextInput)
    assert isinstance(turn_input[1], fake_sdk.ImageInput)


def test_codex_items_backend_injects_history_mcp_prefix_raw_args_and_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate(turn=2, next_cell_index=3)
    events: list[str] = []
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeTurn:
        id = "turn_multi"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            events.append("stream")
            result_part, _ = gate.handle(
                ToolCallPart(
                    call_id="call_gate_1",
                    name="python",
                    arguments={"code": "ans = 42\n"},
                )
            )
            assert result_part.content["accepted"] is True
            yield make_mcp_completed_event("ans = 42\n", item_id="mcp_1")
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    recorded = _install_fake_codex_with_inject(
        monkeypatch,
        lambda *a: _FakeTurn(),
        rpc_calls=rpc_calls,
        events=events,
    )
    fake_sdk = sys.modules["openai_codex"]

    raw_args = '{"code":  "x = 1"}'
    req = Request(
        system="SYS_MULTI",
        items=(
            Item(role="user", parts=(TextPart("Turn 1 prompt"),)),
            Item(
                role="assistant",
                parts=(
                    ThinkingPart(
                        text="plan step",
                        signature="enc_sig_1",
                        id="rs_prev_1",
                        provider_name="codex",
                    ),
                    ThinkingPart(
                        text="foreign thought",
                        signature="anthropic_sig",
                        id="anth_1",
                        provider_name="anthropic",
                    ),
                    ToolCallPart(
                        call_id="call_prev",
                        name="python",
                        arguments={"code": "x = 1"},
                        raw_arguments=raw_args,
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="call_prev",
                        name="python",
                        content="boom",
                        is_error=True,
                    ),
                ),
            ),
            Item(role="user", parts=(TextPart("Turn 2 prompt"),)),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=gate)
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "completed"
    assert res.code == "ans = 42\n"
    assert gate.accepted_code == "ans = 42\n"
    assert gate.accepted_cell is not None
    assert gate.accepted_cell["cell_id"] == "cell_000003"
    assert events == ["thread_start", "rpc:thread/inject_items", "turn_start", "stream"]
    assert len(rpc_calls) == 1

    method, params = rpc_calls[0]
    assert method == "thread/inject_items"
    assert params["threadId"] == "thread-test"
    injected = params["items"]
    assert len(injected) == 5
    assert injected[0] == {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Turn 1 prompt"}],
    }
    assert injected[1] == {
        "type": "reasoning",
        "id": "rs_prev_1",
        "summary": [{"type": "summary_text", "text": "plan step"}],
        "encrypted_content": "enc_sig_1",
    }
    # Non-Codex encrypted signature is omitted while summary text is preserved.
    assert injected[2]["type"] == "reasoning"
    assert injected[2]["summary"] == [
        {"type": "summary_text", "text": "foreign thought"}
    ]
    assert "encrypted_content" not in injected[2]
    assert injected[3] == {
        "type": "function_call",
        "call_id": "call_prev",
        "name": "mcp__rpent__python",
        "arguments": raw_args,
    }
    assert injected[4] == {
        "type": "function_call_output",
        "call_id": "call_prev",
        "output": "Error: boom",
    }
    turn_input, _ = recorded["turns"][0]
    assert turn_input == [fake_sdk.TextInput("Turn 2 prompt")]


def test_codex_items_backend_rejects_missing_final_user_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate()
    assert gate._open is True

    req = Request(
        system="SYS",
        items=(
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="c1",
                        name="python",
                        arguments={"code": "a = 1"},
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="python", content="ok"),),
            ),
        ),
    )

    with pytest.raises(InvalidRequestError, match="end with a 'user' item"):
        asyncio.run(backend.submit_turn(request=req, tools=gate))
    assert gate._open is False


def test_codex_items_backend_ensure_runtime_capability_check_fails_fast_and_tears_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    single_user_req = Request(
        system="SYS",
        items=(Item(role="user", parts=(TextPart("hello"),)),),
    )

    class _FakeTurn:
        id = "turn_unused"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            if False:
                yield None

    # 1. Missing ThreadInjectItemsParams on openai_codex.generated.v2_all fails fast
    #    even for a single user item, and tears down MCP server.
    recorded1 = _install_fake_codex_with_inject(monkeypatch, lambda *a: _FakeTurn())
    fake_v2 = sys.modules["openai_codex.generated.v2_all"]
    delattr(fake_v2, "ThreadInjectItemsParams")
    backend1 = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    try:
        res1 = asyncio.run(
            backend1.submit_turn(request=single_user_req, tools=_make_gate())
        )
    finally:
        asyncio.run(backend1.aclose())
    assert res1.status == "error"
    assert backend1._mcp.is_running is False
    assert recorded1["thread_starts"] == []

    # 2. Missing codex._client.request tears down the started Codex client and MCP.
    recorded2 = _install_fake_codex_with_inject(monkeypatch, lambda *a: _FakeTurn())
    fake_sdk = sys.modules["openai_codex"]
    orig_cls = fake_sdk.AsyncCodex

    class _NoClientCodex(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, cfg: Any) -> None:
            super().__init__(cfg)
            self._client = None

    monkeypatch.setattr(fake_sdk, "AsyncCodex", _NoClientCodex)
    backend2 = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    try:
        res2 = asyncio.run(
            backend2.submit_turn(request=single_user_req, tools=_make_gate())
        )
    finally:
        asyncio.run(backend2.aclose())
    assert res2.status == "error"
    assert backend2._mcp.is_running is False
    assert len(recorded2["closes"]) == 1
    assert recorded2["thread_starts"] == []


def test_codex_items_backend_inject_items_rpc_error_sets_needs_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)

    class _FakeTurn:
        id = "turn_unused"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            if False:
                yield None

    _install_fake_codex_with_inject(monkeypatch, lambda *a: _FakeTurn())
    fake_sdk = sys.modules["openai_codex"]
    orig_cls = fake_sdk.AsyncCodex

    class _FailingRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            raise RuntimeError("inject_items failed: 503 service unavailable")

    class _FailingCodex(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, cfg: Any) -> None:
            super().__init__(cfg)
            self._client = _FailingRpcClient()

    monkeypatch.setattr(fake_sdk, "AsyncCodex", _FailingCodex)

    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("Turn 1"),)),
            Item(role="assistant", parts=(TextPart("Reply 1"),)),
            Item(role="user", parts=(TextPart("Turn 2"),)),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=_make_gate())
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "error"
    assert res.retryable is True
    assert "inject_items failed" in (res.error or "")
    assert backend._needs_reset is True


def test_codex_items_backend_rejects_empty_thread_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "clean_codex_home"))
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)

    class _FakeTurn:
        id = "turn_unused"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            if False:
                yield None

    _install_fake_codex_with_inject(monkeypatch, lambda *a: _FakeTurn())
    fake_sdk = sys.modules["openai_codex"]
    orig_cls = fake_sdk.AsyncCodex

    class _EmptyThreadIdCodex(orig_cls):  # type: ignore[misc,valid-type]
        async def thread_start(self, **kwargs: Any) -> Any:
            thread = await super().thread_start(**kwargs)
            thread.id = ""
            return thread

    monkeypatch.setattr(fake_sdk, "AsyncCodex", _EmptyThreadIdCodex)

    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("Turn 1"),)),
            Item(role="assistant", parts=(TextPart("Reply 1"),)),
            Item(role="user", parts=(TextPart("Turn 2"),)),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=_make_gate())
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "error"
    assert "thread_start did not return a thread id" in (res.error or "")
    assert backend._needs_reset is True
