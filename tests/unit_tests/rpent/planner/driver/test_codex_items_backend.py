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
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.planner.context.strategy import Capability, Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from rpent.planner.driver.backends.codex import CodexItemsBackend
from rpent.planner.driver.gate import _ToolGate

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_gate(*, turn: int = 1, next_cell_index: int = 1) -> _ToolGate:
    policy_tools = SimpleNamespace(
        finish_result=None,
        operator_tool_names=lambda: (),
        operator_tools=lambda: [],
    )
    gate = _ToolGate(policy_tools)  # type: ignore[arg-type]
    gate.begin_turn(turn=turn, next_cell_index=next_cell_index)
    return gate


def test_codex_items_backend_metadata_and_capability() -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex")
    assert backend.transport_name == "codex-items"
    assert backend.capability == Capability.FULL


def test_codex_items_backend_skips_inject_items_for_single_user_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []
    captured_turns: list[tuple[Any, str | None]] = []

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            rpc_calls.append((method, params))
            return SimpleNamespace()

    class _FakeTurn:
        id = "turn_single"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_single"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            return _FakeTurn()

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            captured_turns.append(("base", kwargs.get("base_instructions")))
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = Request(
        system="SYS_SINGLE",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("hello "),
                    ImagePart(data=_TINY_PNG, label="cam"),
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
    assert captured_turns == [("base", "SYS_SINGLE")]


def test_codex_items_backend_injects_history_and_routes_tool_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate(turn=2, next_cell_index=3)
    events: list[str] = []
    rpc_calls: list[tuple[str, dict[str, Any]]] = []
    captured_inputs: list[Any] = []

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            events.append(f"rpc:{method}")
            rpc_calls.append((method, params))
            return SimpleNamespace()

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
            yield SimpleNamespace(
                method="item/completed",
                payload={
                    "item": {
                        "type": "mcpToolCall",
                        "id": "mcp_1",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "ans = 42\n"},
                    }
                },
            )
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_multi_1"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            events.append("turn_start")
            captured_inputs.append(turn_input)
            return _FakeTurn()

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            events.append("thread_start")
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = Request(
        system="SYS_MULTI",
        items=(
            Item(role="user", parts=(TextPart("Turn 1 prompt"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="call_prev",
                        name="python",
                        arguments={"code": "x = 1"},
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id="call_prev",
                        name="python",
                        content={"accepted": True},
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
    assert gate.accepted_call_id == "mcp_1"
    assert events == ["thread_start", "rpc:thread/inject_items", "turn_start", "stream"]
    assert len(rpc_calls) == 1
    method, params = rpc_calls[0]
    assert method == "thread/inject_items"
    assert params["threadId"] == "thread_multi_1"
    assert len(params["items"]) == 3
    assert params["items"][0]["role"] == "user"
    assert params["items"][1]["type"] == "function_call"
    assert params["items"][2]["type"] == "function_call_output"
    assert captured_inputs == [[{"type": "text", "text": "Turn 2 prompt"}]]


def test_codex_items_backend_uses_continue_when_no_trailing_user_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    captured_inputs: list[Any] = []
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeTurn:
        id = "turn_cont"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_cont"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            captured_inputs.append(turn_input)
            return _FakeTurn()

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            rpc_calls.append((method, params))
            return SimpleNamespace()

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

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

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=_make_gate())
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == "no_code"
    assert len(rpc_calls) == 1
    assert len(rpc_calls[0][1]["items"]) == 2
    assert captured_inputs == [[{"type": "text", "text": "Continue."}]]


def test_codex_items_backend_rejects_operator_tools(tmp_path: Path) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    policy_tools = SimpleNamespace(
        finish_result=None,
        operator_tool_names=lambda: ("move_robot",),
        operator_tools=lambda: [],
    )
    gate = _ToolGate(policy_tools)  # type: ignore[arg-type]
    gate.begin_turn(turn=1, next_cell_index=1)
    req = Request(system="SYS", items=(Item(role="user", parts=(TextPart("hi"),)),))

    with pytest.raises(ValueError, match="operator tools"):
        asyncio.run(backend.submit_turn(request=req, tools=gate))


def test_codex_items_backend_no_images_omits_images_from_injected_and_turn_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", no_images=True, cwd=tmp_path)
    rpc_calls: list[tuple[str, dict[str, Any]]] = []
    captured_inputs: list[Any] = []

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            rpc_calls.append((method, params))
            return SimpleNamespace()

    class _FakeTurn:
        id = "turn_no_img"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"status": "completed"}},
            )

    class _FakeThread:
        id = "thread_no_img"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            captured_inputs.append(turn_input)
            return _FakeTurn()

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = Request(
        system="SYS_NO_IMG",
        items=(
            Item(
                role="user",
                parts=(
                    TextPart("Turn 1"),
                    ImagePart(data=_TINY_PNG, label="old_cam"),
                ),
            ),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="c1",
                        name="python",
                        arguments={"code": "x = 1"},
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(
                    ToolResultPart(call_id="c1", name="python", content={"ok": True}),
                    ImagePart(data=_TINY_PNG, label="tool_cam"),
                ),
            ),
            Item(
                role="user",
                parts=(ImagePart(data=_TINY_PNG, label="latest_cam"),),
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
    assert len(rpc_calls) == 1
    injected = rpc_calls[0][1]["items"]
    for item in injected:
        content = item.get("content")
        if isinstance(content, list):
            assert all(part.get("type") != "input_image" for part in content)
        output = item.get("output")
        if isinstance(output, list):
            assert all(part.get("type") != "input_image" for part in output)
    assert captured_inputs == [[{"type": "text", "text": "[images omitted]"}]]


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_needs_reset"),
    [
        (RuntimeError("inject rpc boom"), "error", True),
        (RuntimeError("context_length_exceeded"), "token_window_exceeded", True),
    ],
)
def test_codex_items_backend_inject_items_error_maps_status_and_cleans_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_status: str,
    expected_needs_reset: bool,
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)
    gate = _make_gate(turn=2, next_cell_index=2)
    finished_statuses: list[str] = []

    class _FakeCapture:
        finished = False

        def finish(self, status: str) -> None:
            self.finished = True
            finished_statuses.append(status)

    gate.accepted_tool_capture = _FakeCapture()

    class _FailingRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            raise exc

    class _FakeThread:
        id = "thread_err"

    class _FakeCodex:
        _client = _FailingRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("Turn 1"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="c1", name="python", arguments={"code": "x = 1"}
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="python", content="ok"),),
            ),
            Item(role="user", parts=(TextPart("Turn 2"),)),
        ),
    )

    async def _run() -> Any:
        try:
            return await backend.submit_turn(request=req, tools=gate)
        finally:
            await backend.aclose()

    res = asyncio.run(_run())
    assert res.status == expected_status
    assert backend._needs_reset is expected_needs_reset
    assert finished_statuses == ["cancelled"]
    assert gate.accepted_tool_capture is None


def test_codex_items_backend_stream_failure_maps_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = CodexItemsBackend(model="gpt-5.3-codex", cwd=tmp_path)

    class _FakeRpcClient:
        async def request(
            self, method: str, params: dict[str, Any], **kwargs: Any
        ) -> Any:
            return SimpleNamespace()

    class _FakeTurn:
        id = "turn_fail"

        async def interrupt(self) -> None:
            return None

        async def stream(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                method="turn/completed",
                payload={
                    "turn": {
                        "status": "failed",
                        "error": {"message": "upstream server error"},
                    }
                },
            )

    class _FakeThread:
        id = "thread_fail"

        async def turn(self, turn_input: Any, **kwargs: Any) -> _FakeTurn:
            return _FakeTurn()

    class _FakeCodex:
        _client = _FakeRpcClient()

        async def thread_start(self, **kwargs: Any) -> _FakeThread:
            return _FakeThread()

        async def close(self) -> None:
            return None

    async def _fake_ensure(cancel_event: Any, deadline: Any, loop: Any) -> Any:
        backend._codex = _FakeCodex()
        return backend._codex

    monkeypatch.setattr(backend, "ensure_runtime_async", _fake_ensure)

    req = Request(
        system="SYS",
        items=(
            Item(role="user", parts=(TextPart("Turn 1"),)),
            Item(
                role="assistant",
                parts=(
                    ToolCallPart(
                        call_id="c1", name="python", arguments={"code": "x = 1"}
                    ),
                ),
            ),
            Item(
                role="tool",
                parts=(ToolResultPart(call_id="c1", name="python", content="ok"),),
            ),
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
    assert "upstream server error" in (res.error or "")
