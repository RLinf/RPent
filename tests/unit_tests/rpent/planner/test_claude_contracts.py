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

from __future__ import annotations

import asyncio
import base64
import json
import queue
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import claude_agent_sdk
import httpx
import pytest
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.memory import create_connected_server_and_client_session

from rpent.dashboard.events import TranscriptEvent, UsageEvent
from rpent.memory import MemoryManager
from rpent.planner.base import exploration_handoff
from rpent.planner.claude_code import (
    ClaudeCodePlanner,
    _build_rpent_server,
    _ClaudeSessionDriver,
    _Recorder,
)
from rpent.planner.utils.http_mcp_server import HttpMcpServer
from rpent.session import EnvState, Payload
from rpent.session.claude_capture import import_claude_trace
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.common import CommonTools
from rpent.tools.toolkit import current_tool_operation
from rpent.utils.logging import init_output_dir


@pytest.fixture(autouse=True)
def logging_directory(tmp_path):
    init_output_dir(tmp_path / "logs")


def patch_client_stream(monkeypatch, stream_factory, *, close_error=None):
    """Exercise the persistent-client surface without starting a real CLI."""

    class Client:
        def __init__(self, *, options):
            self.options = options
            self.stream = None

        async def __aenter__(self):
            self.owner = asyncio.current_task()
            return self

        async def __aexit__(self, *args):
            assert asyncio.current_task() is self.owner
            if self.stream is not None:
                await self.stream.aclose()
            if close_error is not None:
                raise close_error

        async def query(self, prompt):
            self.stream = stream_factory(prompt=prompt, options=self.options)

        async def receive_messages(self):
            async for message in self.stream:
                yield message

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Client)

    def forbidden_query(**kwargs):
        pytest.fail("Planner tasks must use ClaudeSDKClient in every mode")

    monkeypatch.setattr(claude_agent_sdk, "query", forbidden_query)


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[Any] = []

    @property
    def enabled(self) -> bool:
        return True

    def emit(self, event: Any) -> None:
        self.events.append(event)


class FakeToolkit(Toolkit):
    def __init__(self, result: dict[str, Any] | None = None, *, images=None) -> None:
        self.result = result or {"value": "ok"}
        self.images = images or []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cancel_calls = 0
        super().__init__(dashboard_events=RecordingSink(), memory=Mock())

    def _register_common_tools(self):
        self.add_tool(self.inspect_scene)
        self.add_tool(
            CommonTools.finish.with_handler(
                lambda **kwargs: ToolResult(data=dict(self.result), images=self.images)
            )
        )

    @tool(readonly=True)
    def inspect_scene(self, detail: str = "") -> ToolResult:
        """Inspect the current scene."""
        return ToolResult(data=dict(self.result), images=list(self.images))

    def execute_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.calls.append((name, args))
        return super().execute_tool(name, args)

    def cancel_active_and_wait(self) -> None:
        self.cancel_calls += 1
        super().cancel_active_and_wait()


class FakeSdkTools:
    def __init__(self) -> None:
        self.options: dict[str, Any] | None = None
        self.created_server: dict[str, Any] | None = None

    def ClaudeAgentOptions(self, **kwargs: Any) -> dict[str, Any]:
        self.options = kwargs
        return kwargs

    @staticmethod
    def tool(name: str, description: str, schema: dict[str, Any]):
        def decorate(function: Any) -> Any:
            function.sdk_name = name
            function.sdk_description = description
            function.sdk_schema = schema
            return function

        return decorate

    def create_sdk_mcp_server(
        self,
        *,
        name: str,
        version: str,
        tools: list[Any],
    ) -> dict[str, Any]:
        self.created_server = {"name": name, "version": version, "tools": tools}
        return self.created_server


def patch_sdk_surface(monkeypatch: pytest.MonkeyPatch, fake: FakeSdkTools) -> None:
    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", fake.ClaudeAgentOptions)
    monkeypatch.setattr(claude_agent_sdk, "tool", fake.tool)
    monkeypatch.setattr(
        claude_agent_sdk,
        "create_sdk_mcp_server",
        fake.create_sdk_mcp_server,
    )


def make_planner(tmp_path: Path, sink: RecordingSink, *, timeout_s: float = 1):
    return ClaudeCodePlanner(
        output_dir=str(tmp_path),
        repo_root=tmp_path,
        model="fake-claude",
        allowed_tools="Read,Grep,mcp__external__keep",
        timeout_s=timeout_s,
        max_budget_usd=2.5,
        extra_dirs=[str(tmp_path / "memory")],
        output_path=tmp_path / "claude.out",
        dashboard_events=sink,
    )


def test_options_translate_builtin_and_rpent_tools_without_mutating_specs(
    tmp_path: Path,
) -> None:
    sink = RecordingSink()
    planner = make_planner(tmp_path, sink)
    toolkit = FakeToolkit()
    original_specs = toolkit.list_tools()
    fake_sdk = FakeSdkTools()

    options = planner._build_options(fake_sdk, toolkit=toolkit)

    assert options is fake_sdk.options
    assert options["cwd"] == str(tmp_path)
    assert options["model"] == "fake-claude"
    assert "max_turns" not in options
    assert options["max_budget_usd"] == 2.5
    assert options["tools"] == ["Read", "Grep"]
    assert options["allowed_tools"] == [
        "Read",
        "Grep",
        "mcp__external__keep",
        "mcp__rpent__inspect_scene",
        "mcp__rpent__finish",
    ]
    assert options["add_dirs"] == [str(tmp_path), str(tmp_path / "memory")]
    assert options["setting_sources"] == []
    assert toolkit.list_tools() == original_specs


def test_options_construct_with_the_installed_claude_sdk(tmp_path: Path) -> None:
    planner = make_planner(tmp_path, RecordingSink())

    options = planner._build_options(
        claude_agent_sdk,
        toolkit=FakeToolkit(),
    )

    assert isinstance(options, claude_agent_sdk.ClaudeAgentOptions)
    assert options.agents is None
    assert options.cwd == str(tmp_path)
    assert options.model == "fake-claude"
    assert options.max_turns is None
    assert options.allowed_tools[-2:] == [
        "mcp__rpent__inspect_scene",
        "mcp__rpent__finish",
    ]


@pytest.mark.parametrize("override", [None, "haiku"])
def test_narrator_uses_the_rpent_bridge_and_selected_model(tmp_path, override):
    planner = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        model="sonnet",
        subagent_name="narrator",
        subagent_model=override,
    )
    toolkit = FakeToolkit()
    for name in ("read_image", "tts__synthesize", "tts__preview_synthesize"):
        toolkit.add_tool(replace(toolkit.inspect_scene, name=name))
    options = planner._build_options(claude_agent_sdk, toolkit=toolkit)

    assert set(options.mcp_servers) == {"rpent"}
    assert "Agent" in options.tools and "Agent" in options.allowed_tools
    role = options.agents["scene_narrator"]
    assert role.model == (override or options.model)
    assert role.background and role.maxTurns == 200
    assert set(role.tools) == {
        "mcp__rpent_subagent__read_image",
        "mcp__rpent_subagent__tts__synthesize",
    }
    assert "view_env_state" not in role.prompt
    assert set(role.tools).issubset(options.allowed_tools)


def test_narrator_mcp_calls_preserve_the_main_tool_budget(tmp_path, monkeypatch):
    toolkit = FakeToolkit()
    for name in ("read_image", "tts__synthesize", "move"):
        toolkit.add_tool(replace(toolkit.inspect_scene, name=name))
    planner = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
    )
    child_urls = []

    async def query(*, prompt, options):
        role = options.agents["scene_narrator"]
        assert set(options.mcp_servers) == {"rpent"}
        config = role.mcpServers[0]["rpent_subagent"]
        assert config["type"] == "http"
        child_urls.append(config["url"])
        async with (
            httpx.AsyncClient(trust_env=False) as client,
            streamable_http_client(config["url"], http_client=client) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            listed = await session.list_tools()
            assert {entry.name for entry in listed.tools} == {
                "read_image",
                "tts__synthesize",
            }
            rejected = await session.call_tool("move", {})
            assert rejected.isError
            assert toolkit.calls == []
            for name in ("read_image", "tts__synthesize", "read_image"):
                reply = await session.call_tool(name, {})
                assert not reply.isError
            assert toolkit.tool_calls_used == 0

        async with create_connected_server_and_client_session(
            options.mcp_servers["rpent"]["instance"]
        ) as session:
            reply = await session.call_tool("read_image", {})
            assert not reply.isError
            assert toolkit.tool_calls_used == 1
        yield {"type": "ResultMessage"}

    patch_client_stream(monkeypatch, query)
    result = planner.solve(
        system_prompt="",
        user_message="Narrate the scene.",
        toolkit=toolkit,
        max_turns=1,
    )

    assert result.error is None
    assert result.stats["turns_used"] == 1
    assert toolkit.calls == [
        ("read_image", {}),
        ("tts__synthesize", {}),
        ("read_image", {}),
        ("read_image", {}),
    ]
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(child_urls[0])


def test_main_tool_limit_cancels_an_active_narrator_call(tmp_path, monkeypatch):
    toolkit = FakeToolkit()
    toolkit.add_tool(replace(toolkit.inspect_scene, name="read_image"))
    started = threading.Event()
    stopped = threading.Event()

    @tool(readonly=True)
    def wait_for_cancel() -> ToolResult:
        operation = current_tool_operation()
        started.set()
        try:
            assert operation.cancel_event.wait(3)
            toolkit.raise_if_cancelled()
            raise AssertionError("Expected the child tool to be cancelled")
        finally:
            stopped.set()

    toolkit.add_tool(replace(wait_for_cancel, name="tts__synthesize"))

    async def query(*, prompt, options):
        role = options.agents["scene_narrator"]
        child_url = role.mcpServers[0]["rpent_subagent"]["url"]
        async with (
            httpx.AsyncClient(trust_env=False) as client,
            streamable_http_client(child_url, http_client=client) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            child = asyncio.create_task(session.call_tool("tts__synthesize", {}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                async with create_connected_server_and_client_session(
                    options.mcp_servers["rpent"]["instance"]
                ) as main_session:
                    reply = await main_session.call_tool("read_image", {})
                    assert not reply.isError
                await asyncio.Event().wait()
                yield  # pragma: no cover
            finally:
                child.cancel()
                await asyncio.gather(child, return_exceptions=True)

    patch_client_stream(monkeypatch, query)
    result = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
        timeout_s=1,
    ).solve(
        system_prompt="",
        user_message="Narrate.",
        toolkit=toolkit,
        max_turns=1,
    )
    assert result.error is None
    assert result.stop_reason == "tool_limit"
    assert result.stats["turns_used"] == 1
    assert stopped.is_set()


def test_slow_narrator_synthesis_does_not_block_main_robot_actions(
    tmp_path, monkeypatch, runtime_toolkit
):
    toolkit = runtime_toolkit
    toolkit.get_env_state = lambda **kwargs: ToolResult(data={"step": 1})
    toolkit.add_tool(
        tool(name="read_image", readonly=True)(lambda: ToolResult(data={"ok": True}))
    )
    tts_started = threading.Event()
    release_tts = threading.Event()
    moved = []

    @tool(name="tts__synthesize", readonly=True, synchronized=False)
    def slow_synthesize(text: str) -> ToolResult:
        tts_started.set()
        assert release_tts.wait(3)
        return ToolResult(data={"text": text})

    @tool
    def move_arm() -> ToolResult:
        moved.append("moved")
        return ToolResult(data={"moved": True})

    toolkit.add_tool(slow_synthesize)
    toolkit.add_tool(move_arm)

    async def query(*, prompt, options):
        role = options.agents["scene_narrator"]
        child_url = role.mcpServers[0]["rpent_subagent"]["url"]
        async with (
            httpx.AsyncClient(trust_env=False) as client,
            streamable_http_client(child_url, http_client=client) as streams,
            ClientSession(streams[0], streams[1]) as child_session,
        ):
            await child_session.initialize()
            speaking = asyncio.create_task(
                child_session.call_tool("tts__synthesize", {"text": "机械臂移动中"})
            )
            try:
                assert await asyncio.to_thread(tts_started.wait, 2)
                async with create_connected_server_and_client_session(
                    options.mcp_servers["rpent"]["instance"]
                ) as main_session:
                    reply = await main_session.call_tool("move_arm", {})
                    assert not reply.isError
                    assert moved == ["moved"]
                    assert not speaking.done()
            finally:
                release_tts.set()
                assert not (await speaking).isError
        yield {"type": "ResultMessage"}

    patch_client_stream(monkeypatch, query)
    result = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
        timeout_s=5,
    ).solve(
        system_prompt="",
        user_message="Move and narrate.",
        toolkit=toolkit,
        max_turns=2,
    )
    assert result.error is None
    assert result.stats["turns_used"] == 1
    assert moved == ["moved"]


@pytest.mark.parametrize("failure", ["startup", "sdk", "timeout"])
def test_narrator_mcp_server_closes_after_failures(tmp_path, monkeypatch, failure):
    toolkit = FakeToolkit()
    for name in ("read_image", "tts__synthesize"):
        toolkit.add_tool(replace(toolkit.inspect_scene, name=name))
    child_urls = []
    start = HttpMcpServer.start

    def start_server(self):
        url = start(self)
        child_urls.append(url)
        if failure == "startup":
            raise RuntimeError("server startup failed")
        return url

    monkeypatch.setattr(HttpMcpServer, "start", start_server)

    async def query(*, prompt, options):
        if failure == "sdk":
            raise RuntimeError("sdk unavailable")
        await asyncio.Event().wait()
        yield  # pragma: no cover

    patch_client_stream(monkeypatch, query)
    result = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
        timeout_s=0.01,
    ).solve(
        system_prompt="",
        user_message="Narrate the scene.",
        toolkit=toolkit,
        max_turns=1,
    )

    expected = {
        "startup": "RuntimeError: server startup failed",
        "sdk": "RuntimeError: sdk unavailable",
        "timeout": "Claude Agent SDK timed out after 0.01s",
    }
    assert result.error == expected[failure]
    assert len(child_urls) == 1
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(child_urls[0])


def test_narrator_mcp_startup_finishes_before_cancelled_session_closes(
    tmp_path, monkeypatch
):
    toolkit = FakeToolkit()
    for name in ("read_image", "tts__synthesize"):
        toolkit.add_tool(replace(toolkit.inspect_scene, name=name))
    started = threading.Event()
    release = threading.Event()
    child_urls = []
    start = HttpMcpServer.start

    def start_server(self):
        url = start(self)
        child_urls.append(url)
        started.set()
        assert release.wait(timeout=3)
        return url

    monkeypatch.setattr(HttpMcpServer, "start", start_server)
    planner = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
    )

    async def scenario():
        running = asyncio.create_task(
            planner._solve_async("Narrate.", toolkit=toolkit, max_turns=1)
        )
        try:
            assert await asyncio.to_thread(started.wait, 2)
            running.cancel()
            await asyncio.sleep(0)
            assert not running.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await running

    asyncio.run(scenario())
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(child_urls[0])


@pytest.mark.parametrize(
    ("available", "missing"),
    [("read_image", "synthesize"), ("tts__synthesize", "view_env_state|read_image")],
)
def test_narrator_requires_registered_observation_and_speech_tools(
    tmp_path, available, missing
):
    planner = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
    )
    toolkit = FakeToolkit()
    toolkit.add_tool(replace(toolkit.inspect_scene, name=available))
    with pytest.raises(ValueError, match=missing):
        planner.solve(
            system_prompt="",
            user_message="Narrate the scene.",
            toolkit=toolkit,
            max_turns=4,
        )


def test_in_process_mcp_bridge_maps_schema_dispatch_and_errors() -> None:
    toolkit = FakeToolkit({"error": "rejected"}, images=[b"contract-image"])
    fake_sdk = FakeSdkTools()

    server = _build_rpent_server(fake_sdk, toolkit=toolkit)

    assert server["name"] == "rpent"
    assert server["version"] == "0.1.0"
    tools = {tool.sdk_name: tool for tool in server["tools"]}
    assert tools["inspect_scene"].sdk_description == "Inspect the current scene."
    assert tools["inspect_scene"].sdk_schema == toolkit.list_tools()[0].input_schema

    response = asyncio.run(tools["inspect_scene"]({"detail": "high"}))

    assert toolkit.calls == [("inspect_scene", {"detail": "high"})]
    assert response["is_error"] is True
    assert [block["type"] for block in response["content"]] == ["text", "image"]
    assert response["content"][1]["mimeType"] == "image/png"


def test_successful_fake_sdk_stream_accounts_for_finish_and_hides_image_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)
    embedded = "embedded-image-secret"

    async def query(*, prompt: str, options: Any):
        assert prompt == "system rules\n\nuser task"
        assert options is fake_sdk.options
        yield {
            "type": "AssistantMessage",
            "message_id": "assistant-1",
            "parent_tool_use_id": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
            "content": [
                {"type": "TextBlock", "text": "working"},
                {
                    "type": "ToolUseBlock",
                    "id": "finish-1",
                    "name": "mcp__rpent__finish",
                    "input": {"status": "success", "summary": "done"},
                },
            ],
        }
        handler = next(
            tool
            for tool in options["mcp_servers"]["rpent"]["tools"]
            if tool.sdk_name == "finish"
        )
        await handler({"status": "success", "summary": "done"})
        yield {
            "type": "UserMessage",
            "parent_tool_use_id": "finish-1",
            "content": [
                {"type": "image", "source": {"data": embedded}},
            ],
        }

    patch_client_stream(monkeypatch, query)
    sink = RecordingSink()
    result = make_planner(tmp_path, sink).solve(
        system_prompt="system rules",
        user_message="user task",
        toolkit=FakeToolkit({"_finish": True, "status": "success", "summary": "done"}),
        max_turns=3,
    )

    assert result.finish_result == {
        "_finish": True,
        "status": "success",
        "summary": "done",
    }
    assert result.error is None
    assert result.stats["backend"] == "claude_agent_sdk"
    assert result.stats["turns_used"] == 1
    assert result.stats["tool_calls"] == 1
    assert result.stats["total_input_tokens"] == 5
    assert result.stats["total_output_tokens"] == 2
    transcript = json.dumps(result.messages)
    assert "working" in transcript
    assert "images" in transcript
    assert embedded not in transcript
    assert any(isinstance(event, TranscriptEvent) for event in sink.events)
    assert any(isinstance(event, UsageEvent) for event in sink.events)


def test_rejected_finish_result_is_not_promoted(tmp_path: Path) -> None:
    recorder = _Recorder(dashboard_events=RecordingSink())
    recorder.observe(
        {
            "type": "AssistantMessage",
            "message_id": "assistant-1",
            "parent_tool_use_id": None,
            "content": [
                {
                    "type": "ToolUseBlock",
                    "id": "finish-1",
                    "name": "mcp__rpent__finish",
                    "input": {"status": "success", "summary": "too early"},
                }
            ],
        }
    )

    rendered = recorder.observe(
        {
            "type": "UserMessage",
            "parent_tool_use_id": None,
            "content": [
                {
                    "type": "ToolResultBlock",
                    "tool_use_id": "finish-1",
                    "content": "finish refused",
                    "is_error": True,
                }
            ],
        }
    )

    assert recorder.finish_result is None
    assert recorder.tool_calls == 1
    assert "is_error" in rendered
    assert str(tmp_path) not in rendered


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_fake_sdk_failure_and_timeout_are_returned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)

    async def failed_query(*, prompt: str, options: Any):
        del prompt, options
        raise error_type("sdk unavailable")
        yield  # pragma: no cover

    patch_client_stream(monkeypatch, failed_query)
    failure = make_planner(tmp_path / "failure", RecordingSink()).solve(
        system_prompt="",
        user_message="task",
        toolkit=FakeToolkit(),
        max_turns=1,
    )

    slow_stream_closed = False

    async def slow_query(*, prompt: str, options: Any):
        nonlocal slow_stream_closed
        del prompt, options
        try:
            await asyncio.sleep(10)
            yield  # pragma: no cover
        finally:
            slow_stream_closed = True

    patch_client_stream(monkeypatch, slow_query)
    timeout = make_planner(
        tmp_path / "timeout",
        RecordingSink(),
        timeout_s=0.01,
    ).solve(
        system_prompt="",
        user_message="task",
        toolkit=FakeToolkit(),
        max_turns=1,
    )

    assert failure.error == f"{error_type.__name__}: sdk unavailable"
    assert timeout.error == "Claude Agent SDK timed out after 0.01s"
    assert timeout.stop_reason == "timeout"
    assert exploration_handoff(timeout) == "recover"
    assert failure.stop_reason == "planner_error"
    assert slow_stream_closed is True


def test_noninteractive_timeout_cancels_active_toolkit_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)
    stream_closed = False

    async def slow_query(*, prompt: str, options: Any):
        nonlocal stream_closed
        del prompt, options
        try:
            await asyncio.sleep(10)
            yield  # pragma: no cover
        finally:
            stream_closed = True

    patch_client_stream(monkeypatch, slow_query)
    toolkit = FakeToolkit()
    result = make_planner(
        tmp_path,
        RecordingSink(),
        timeout_s=0.01,
    ).solve(
        system_prompt="",
        user_message="task",
        toolkit=toolkit,
        max_turns=1,
    )

    assert result.error == "Claude Agent SDK timed out after 0.01s"
    assert stream_closed is True
    assert toolkit.cancel_calls == 1


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("provider TIMEOUT"), RuntimeError("fetch failed / TRANSPORT")],
)
def test_provider_failures_are_not_planner_deadlines(tmp_path, monkeypatch, failure):
    patch_sdk_surface(monkeypatch, FakeSdkTools())

    async def stream(**kwargs):
        raise failure
        yield  # pragma: no cover

    patch_client_stream(monkeypatch, stream)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="", user_message="task", toolkit=FakeToolkit(), max_turns=1
    )
    assert result.stop_reason == "planner_error"
    assert result.stop_info.get("cleanup_complete") is None
    assert exploration_handoff(result) == "stop"
    assert result.error == f"{type(failure).__name__}: {failure}"


@pytest.mark.parametrize("provider_error", [False, True])
def test_sdk_exit_failure_records_incomplete_cleanup(
    tmp_path, monkeypatch, provider_error
):
    patch_sdk_surface(monkeypatch, FakeSdkTools())

    async def stream(**kwargs):
        if provider_error:
            raise RuntimeError("provider unavailable")
        yield {"type": "ResultMessage", "subtype": "success"}

    patch_client_stream(monkeypatch, stream, close_error=RuntimeError("close failed"))
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="", user_message="task", toolkit=FakeToolkit(), max_turns=1
    )
    assert result.stop_reason == "planner_error"
    assert result.stop_info["cleanup_complete"] is False
    assert exploration_handoff(result) == "stop"
    assert "SDK cleanup failed: close failed" in result.error
    assert ("RuntimeError: provider unavailable" in result.error) is provider_error


@pytest.mark.parametrize("stage", ["toolkit", "stream"])
def test_deadline_cleanup_failure_preserves_both_causes(tmp_path, monkeypatch, stage):
    patch_sdk_surface(monkeypatch, FakeSdkTools())

    async def stream(**kwargs):
        try:
            await asyncio.Event().wait()
            yield  # pragma: no cover
        finally:
            if stage == "stream":
                raise RuntimeError("stream cleanup failed: drain failed")

    patch_client_stream(monkeypatch, stream)
    toolkit = FakeToolkit()
    if stage == "toolkit":
        monkeypatch.setattr(
            toolkit,
            "cancel_active_and_wait",
            Mock(side_effect=RuntimeError("drain failed")),
        )
    result = make_planner(tmp_path, RecordingSink(), timeout_s=0.01).solve(
        system_prompt="", user_message="task", toolkit=toolkit, max_turns=1
    )
    assert result.stop_reason == "planner_error"
    assert exploration_handoff(result) == "stop"
    assert "Claude Agent SDK timed out after 0.01s" in result.error
    assert "cleanup failed: drain failed" in result.error
    assert result.stop_info["cleanup_complete"] is False


def test_stateful_sdk_driver_drains_tools_before_closing_tasks_and_client():
    events = []

    class Client:
        async def __aenter__(self):
            self.owner = asyncio.current_task()
            events.append("client-enter")
            return self

        async def __aexit__(self, *args):
            assert asyncio.current_task() is self.owner
            events.append("client-exit")

        async def query(self, text):
            message = await anext(text)
            events.append(f"query:{message['message']['content']}")

        async def receive_messages(self):
            events.append("consumer-started")
            try:
                await asyncio.Event().wait()
                yield  # pragma: no cover
            finally:
                events.append("consumer-closed")

    class Sdk:
        @staticmethod
        def ClaudeSDKClient(*, options):
            return Client()

    class Control:
        async def start(self):
            events.append("initial-succeeded")

        async def run(self, driver):
            events.append("command-pump-complete")

        def end(self):
            events.append("control-end")

    class Toolkit(FakeToolkit):
        def cancel_active_and_wait(self):
            events.append("tools-drained")

    driver = _ClaudeSessionDriver(
        sdk=Sdk(),
        options={},
        recorder=_Recorder(dashboard_events=RecordingSink()),
        emit=lambda message: None,
        toolkit=Toolkit(),
        control=Control(),
    )
    asyncio.run(driver.run("initial prompt"))

    assert events[:3] == ["client-enter", "query:initial prompt", "initial-succeeded"]
    assert "consumer-started" in events
    assert "command-pump-complete" in events
    assert events[-3:] == ["tools-drained", "consumer-closed", "client-exit"]


def test_queue_and_dashboard_are_mutually_exclusive_before_sdk_use(
    tmp_path: Path,
) -> None:
    planner = make_planner(tmp_path, RecordingSink())

    with pytest.raises(ValueError, match="cannot be used together"):
        planner.solve(
            system_prompt="",
            user_message="task",
            toolkit=FakeToolkit(),
            max_turns=1,
            input_queue=queue.Queue(),
            dashboard_interaction=object(),
        )


@pytest.fixture
def runtime_toolkit(tmp_path):
    toolkit = Toolkit(
        dashboard_events=RecordingSink(),
        state=EnvState(tmp_path / "state"),
        memory=MemoryManager(tmp_path / "memory"),
    )
    try:
        yield toolkit
    finally:
        toolkit.close()


@pytest.fixture
def capture_cli(monkeypatch):
    monkeypatch.setattr(claude_agent_sdk, "__version__", "0.2.154")
    monkeypatch.setattr(SubprocessCLITransport, "_find_cli", lambda self: "claude")
    version = Mock(return_value="2.1.274 (Claude Code)")
    monkeypatch.setattr("rpent.session.claude_capture.subprocess.check_output", version)
    return version


@pytest.mark.parametrize("child_has_tool_id", [False, True])
def test_narrator_http_execution_links_to_its_native_trace_once(
    tmp_path, monkeypatch, runtime_toolkit, capture_cli, child_has_tool_id
):
    state = runtime_toolkit.state
    state.start_task(instruction="Narrate.", config=Payload("test", {}))

    @tool(readonly=True)
    def speak(text: str) -> ToolResult:
        return ToolResult(data={"spoken": text})

    for name in ("read_image", "tts__synthesize"):
        runtime_toolkit.add_tool(replace(speak, name=name))
    run_dirs = []

    async def query(*, prompt, options):
        role = options.agents["scene_narrator"]
        child_url = role.mcpServers[0]["rpent_subagent"]["url"]
        async with (
            httpx.AsyncClient(trust_env=False) as client,
            streamable_http_client(child_url, http_client=client) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            reply = await session.call_tool(
                "tts__synthesize",
                {"text": "child"},
                meta={"claudecode/toolUseId": "child-use"} if child_has_tool_id else {},
            )
            assert not reply.isError
        async with create_connected_server_and_client_session(
            options.mcp_servers["rpent"]["instance"]
        ) as session:
            reply = await session.call_tool(
                "tts__synthesize",
                {"text": "main"},
                meta={"claudecode/toolUseId": "main-use"},
            )
            assert not reply.isError

        run_dir = Path(options.env["OTEL_LOG_RAW_API_BODIES"].removeprefix("file:"))
        run_dirs.append(run_dir)
        (run_dir / "one.request.json").write_text(json.dumps({"messages": []}))
        (run_dir / "one.response.json").write_text(
            json.dumps(
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"{speaker}-use",
                            "name": f"mcp__{server}__tts__synthesize",
                            "input": {"text": speaker},
                        }
                        for speaker, server in (
                            ("child", "rpent_subagent"),
                            ("main", "rpent"),
                        )
                    ]
                }
            )
        )
        (run_dir / "index.jsonl").write_text(
            json.dumps(
                {
                    "request_file": "one.request.json",
                    "response_file": "one.response.json",
                }
            )
            + "\n"
        )
        yield {"type": "ResultMessage"}

    patch_client_stream(monkeypatch, query)
    result = ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=RecordingSink(),
        subagent_name="narrator",
    ).solve(
        system_prompt="",
        user_message="Narrate.",
        toolkit=runtime_toolkit,
        max_turns=2,
    )

    assert result.error is None
    assert result.stats["claude_trace"]["errors"] == []
    assert result.stats["turns_used"] == 1
    child, main = state.tool_call_records()
    (planner,) = state.planner_records()
    assert main.planner_id == planner.planner_id
    assert child.raw_result.data["data"] == {"spoken": "child"}
    assert main.raw_result.data["data"] == {"spoken": "main"}
    assert child.source_ids["claude.run_id"] == main.source_ids["claude.run_id"]
    if child_has_tool_id:
        assert child.source_ids["claude.tool_use_id"] == "child-use"
        assert child.planner_id == planner.planner_id and child.origin == "model"
        assert [call.tool_call_id for call in planner.tool_calls] == [
            child.tool_call_id,
            main.tool_call_id,
        ]
    else:
        assert "claude.tool_use_id" not in child.source_ids
        assert child.planner_id is None and child.origin == "unknown"
        assert child.missing["planner_id"].reason == "not_exposed"
        assert len(planner.tool_calls) == 1
    assert import_claude_trace(state, run_dirs[0]) == {"planners": 0, "errors": []}
    assert len(state.tool_call_records()) == 2


@pytest.mark.parametrize("capture_enabled", [False, True])
def test_claude_bridge_readonly_calls_execute_concurrently(
    tmp_path, monkeypatch, runtime_toolkit, capture_cli, capture_enabled
):
    state = runtime_toolkit.state
    if capture_enabled:
        state.start_task(instruction="Sense.", config=Payload("test", {}))
    first_started = threading.Event()
    release_first = threading.Event()
    images = iter((b"first", b"second"))

    @tool(readonly=True)
    def sense(label: str) -> ToolResult:
        image = next(images)
        if image == b"first":
            first_started.set()
            assert release_first.wait(5)
        return ToolResult(data={"label": label}, images=[image])

    runtime_toolkit.add_tool(sense)
    args = {"label": "front"}
    replies = {}

    async def query(*, prompt, options):
        assert ("OTEL_LOG_RAW_API_BODIES" in options.env) == capture_enabled
        app = options.mcp_servers["rpent"]["instance"]
        async with create_connected_server_and_client_session(app) as session:
            first = asyncio.create_task(
                session.call_tool("sense", args, meta={"claudecode/toolUseId": "first"})
            )
            try:
                assert await asyncio.to_thread(first_started.wait, 5)
                replies["second"] = await session.call_tool(
                    "sense", args, meta={"claudecode/toolUseId": "second"}
                )
            finally:
                release_first.set()
            replies["first"] = await first
        yield {"type": "ResultMessage"}

    patch_client_stream(monkeypatch, query)
    result = make_planner(tmp_path, RecordingSink(), timeout_s=10).solve(
        system_prompt="", user_message="Sense.", toolkit=runtime_toolkit, max_turns=3
    )
    assert result.error is None
    assert list(replies) == ["second", "first"]
    for call_id, reply in replies.items():
        assert not reply.isError
        assert json.loads(reply.content[0].text) == args
        assert base64.b64decode(reply.content[1].data) == call_id.encode()

    calls = state.tool_call_records()
    if capture_enabled:
        assert result.stats["claude_trace"]["planners"] == 0
        assert (
            "No Claude request recordings" in result.stats["claude_trace"]["errors"][0]
        )
        assert len(calls) == 2
        assert len({call.source_ids["claude.run_id"] for call in calls}) == 1
        assert {
            call.source_ids["claude.tool_use_id"] for call in calls
        } == replies.keys()
        for call in calls:
            call_id = call.source_ids["claude.tool_use_id"]
            assert call.name == "sense" and call.arguments.data == args
            assert call.status == "completed" and call.planner_id is None
            assert call.missing["planner_id"].reason == "not_recorded"
            assert call.raw_result.data == {"data": args, "images": [call_id.encode()]}
            assert call.feedback.data == {
                "content": [
                    block.model_dump(by_alias=True, exclude_none=True)
                    for block in replies[call_id].content
                ]
            }
            assert call.feedback.base64_paths == {"/content/1/data": ""}
    else:
        assert calls == []
        assert "claude_trace" not in result.stats
        capture_cli.assert_not_called()


@pytest.mark.parametrize(
    ("sdk_version", "cli_version", "required"),
    [
        ("0.2.153", "2.1.274", "claude-agent-sdk >= 0.2.154, found 0.2.153"),
        ("0.2.154", "2.1.273", "Claude Code >= 2.1.274, found 2.1.273"),
    ],
)
def test_capture_checks_versions_before_query(
    tmp_path,
    monkeypatch,
    runtime_toolkit,
    capture_cli,
    sdk_version,
    cli_version,
    required,
):
    monkeypatch.setattr(claude_agent_sdk, "__version__", sdk_version)
    capture_cli.return_value = f"{cli_version} (Claude Code)"
    monkeypatch.setattr(
        claude_agent_sdk,
        "ClaudeSDKClient",
        lambda **kw: pytest.fail("unexpected client"),
    )
    state = runtime_toolkit.state
    state.start_task(instruction="Inspect.", config=Payload("test", {}))

    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="", user_message="Inspect.", toolkit=runtime_toolkit, max_turns=1
    )

    assert required in result.error
    assert not (state.trajectory_dir / "claude").exists()


@pytest.mark.parametrize("cancelled", [False, True])
def test_capture_imports_last_write_after_finish_or_cancel(
    tmp_path, monkeypatch, runtime_toolkit, capture_cli, cancelled
):
    state = runtime_toolkit.state
    state.start_task(instruction="Finish.", config=Payload("test", {}))

    async def query(*, prompt, options):
        location = options.env["OTEL_LOG_RAW_API_BODIES"]
        run_dir = Path(location.removeprefix("file:"))
        assert location.startswith("file:") and run_dir.is_absolute()
        assert run_dir.parent == state.trajectory_dir / "claude"
        try:
            if cancelled:
                raise asyncio.CancelledError
            async with create_connected_server_and_client_session(
                options.mcp_servers["rpent"]["instance"]
            ) as session:
                result = await session.call_tool(
                    "finish", {"status": "success", "summary": "Done."}
                )
                assert not result.isError
            yield {"type": "ResultMessage"}
            pytest.fail("finish requested another SDK message")
        finally:
            (run_dir / "last.request.json").write_text('{"messages": []}')

    patch_client_stream(monkeypatch, query)
    planner = make_planner(tmp_path, RecordingSink())
    args = {
        "system_prompt": "",
        "user_message": "Finish.",
        "toolkit": runtime_toolkit,
        "max_turns": 1,
    }
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            planner.solve(**args)
    else:
        result = planner.solve(**args)
        assert result.error is None and result.finish_result["status"] == "success"
        assert result.stats["claude_trace"] == {
            "sdk_version": "0.2.154",
            "cli_version": "2.1.274",
            "planners": 1,
            "errors": [],
        }
    (record,) = state.planner_records()
    assert record.request.data == {"messages": []}
    assert record.response is None
    assert state.get_task().status == "running"


def test_capture_import_error_preserves_sdk_error(
    tmp_path, monkeypatch, runtime_toolkit, capture_cli
):
    runtime_toolkit.state.start_task(instruction="Inspect.", config=Payload("test", {}))

    async def query(**kwargs):
        raise RuntimeError("model unavailable")
        yield  # pragma: no cover

    def fail_import(state, run_dir):
        raise OSError("unreadable trace")

    patch_client_stream(monkeypatch, query)
    monkeypatch.setattr("rpent.session.claude_capture.import_claude_trace", fail_import)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="", user_message="Inspect.", toolkit=runtime_toolkit, max_turns=1
    )
    assert result.error == "RuntimeError: model unavailable"
    assert result.stats["claude_trace"]["errors"] == ["OSError: unreadable trace"]


def test_claude_tool_errors_preserve_execution_boundary(runtime_toolkit):
    state = runtime_toolkit.state
    state.start_task(instruction="Sense.", config=Payload("test", {}))

    @tool(readonly=True)
    def sense(label: str) -> ToolResult:
        return ToolResult(data={"error": label})

    runtime_toolkit.add_tool(sense)
    server = _build_rpent_server(
        claude_agent_sdk, toolkit=runtime_toolkit, run_id="run-1"
    )

    async def scenario():
        async with create_connected_server_and_client_session(
            server["instance"]
        ) as session:
            rejected = await session.call_tool("sense", {"label": []})
            assert rejected.isError and state.tool_call_records() == []
            failed = await session.call_tool("sense", {"label": "offline"})
            runtime_toolkit.cancel_active_and_wait()
            paused = await session.call_tool("sense", {"label": "paused"})
            return failed, paused

    replies = asyncio.run(scenario())
    failed, paused = state.tool_call_records()
    assert failed.status == "failed" and failed.raw_result.data["data"] == {
        "error": "offline"
    }
    assert (
        paused.status == "not_executed"
        and paused.started_at is None
        and paused.raw_result is None
    )
    assert paused.missing["raw_result"].reason == "not_applicable"
    for call, reply in zip((failed, paused), replies, strict=True):
        assert reply.isError
        assert call.feedback.data == {
            "is_error": True,
            "content": [{"type": "text", "text": reply.content[0].text}],
        }
        assert call.source_ids == {"claude.run_id": "run-1"}
        assert call.missing["planner_id"].reason == "not_exposed"
    assert state.action_records() == []


def test_claude_interrupt_waits_for_old_results_before_next_query():
    async def scenario():
        messages = asyncio.Queue()
        acknowledged = asyncio.Event()
        interrupted = asyncio.Event()
        queries = []

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def query(self, text):
                message = await anext(text)
                self.query_id = message["uuid"]
                queries.append(message["message"]["content"])

            async def interrupt(self):
                acknowledged.set()

            async def receive_messages(self):
                while True:
                    yield await messages.get()

        client = Client()

        class Sdk:
            @staticmethod
            def ClaudeSDKClient(**kwargs):
                return client

        class Control:
            async def start(self):
                pass

            async def run(self, driver):
                assert await driver.interrupt() == 1
                interrupted.set()
                await driver.query("follow-up")

            async def complete(self, driver):
                raise AssertionError("Interrupted results must not flush new input")

            def end(self):
                pass

        recorder = _Recorder(dashboard_events=RecordingSink())
        driver = _ClaudeSessionDriver(
            sdk=Sdk(),
            options={},
            recorder=recorder,
            emit=recorder.observe,
            toolkit=FakeToolkit(),
            control=Control(),
        )
        running = asyncio.create_task(driver.run("initial"))
        try:
            await asyncio.wait_for(acknowledged.wait(), timeout=2)
            assert not interrupted.is_set()
            assert queries == ["initial"]
            await messages.put(
                {
                    "type": "ResultMessage",
                    "subtype": "success",
                    "is_error": True,
                    "terminal_reason": "aborted_streaming",
                    "user_message_uuid": client.query_id,
                    "result": "interrupted model",
                }
            )
            await asyncio.wait_for(running, timeout=2)
            assert interrupted.is_set()
            assert recorder.error is None
            assert recorder.stats()["interruption_diagnostics"] == ["aborted_streaming"]
            assert queries == ["initial", "follow-up"]
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        {"terminal_reason": None},
        {"api_error_status": 429},
        {"errors": ["provider failed"]},
        {"user_message_uuid": "previous-query"},
        {"user_message_uuid": None, "origin": {"kind": "task-notification"}},
        {"user_message_uuid": None},
    ],
)
def test_interrupt_does_not_hide_unconfirmed_or_provider_errors(change):
    recorder = _Recorder(dashboard_events=RecordingSink())
    recorder.query_id = "active"
    recorder.interrupt_requested = True
    recorder.observe(
        {
            "type": "ResultMessage",
            "subtype": "error_during_execution",
            "is_error": True,
            "terminal_reason": "aborted_streaming",
            "user_message_uuid": "active",
            **change,
        }
    )
    assert recorder.error
    assert "interruption_diagnostics" not in recorder.stats()


@pytest.mark.parametrize(
    "verdict",
    [
        {"_finish": True, "status": "success", "summary": "verified"},
        {"_finish": True, "status": "failure", "summary": "operator aborted"},
        {"status": "pending", "awaiting_operator": True},
        {"error": "finish refused", "_finish": True, "status": "success"},
    ],
)
def test_finish_uses_actual_tool_verdict(tmp_path, monkeypatch, verdict):
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)
    toolkit = FakeToolkit(verdict)
    continued = []

    async def stream(*, prompt, options):
        yield {
            "type": "AssistantMessage",
            "content": [
                {
                    "type": "ToolUseBlock",
                    "id": "finish-1",
                    "name": "mcp__rpent__finish",
                    "input": {"status": "success", "summary": "model claim"},
                }
            ],
        }
        handler = next(
            tool
            for tool in options["mcp_servers"]["rpent"]["tools"]
            if tool.sdk_name == "finish"
        )
        response = await handler({"status": "success", "summary": "model claim"})
        yield {
            "type": "UserMessage",
            "content": [
                {
                    "type": "ToolResultBlock",
                    "tool_use_id": "finish-1",
                    **response,
                }
            ],
        }
        continued.append(True)
        yield {"type": "ResultMessage", "subtype": "success"}

    patch_client_stream(monkeypatch, stream)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="",
        user_message="task",
        toolkit=toolkit,
        max_turns=3,
    )
    accepted = verdict.get("_finish") is True and "error" not in verdict
    assert result.finish_result == (verdict if accepted else None)
    assert continued == ([] if accepted else [True])
    assert result.error is None
    assert toolkit.cancel_calls == 1


@pytest.mark.parametrize(
    "subtype,errors,expected_reason",
    [
        ("success", [], "completed"),
        ("error_max_turns", ["Reached maximum number of turns (3)"], "budget"),
        ("error_max_budget_usd", ["Reached maximum budget ($2.5)"], "budget"),
        (
            "error_max_turns",
            ["Reached maximum number of turns (3)", "provider failed"],
            "planner_error",
        ),
        ("error_max_budget_usd", ["Session cost is not a number"], "planner_error"),
        ("error_during_execution", ["provider failed"], "planner_error"),
    ],
)
def test_noninteractive_client_stops_at_first_result(
    tmp_path, monkeypatch, subtype, errors, expected_reason
):
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)

    async def stream(**kwargs):
        yield {
            "type": "ResultMessage",
            "subtype": subtype,
            "is_error": subtype != "success",
            "errors": errors,
        }
        pytest.fail("A non-interactive task must not wait for another user turn")

    patch_client_stream(monkeypatch, stream)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="",
        user_message="task",
        toolkit=FakeToolkit(),
        max_turns=3,
    )
    assert result.stop_reason == expected_reason
    assert bool(result.error) is (expected_reason == "planner_error")
    assert result.finish_result is None


def test_sdk_result_preserves_provider_status_and_redacted_cause(tmp_path, monkeypatch):
    patch_sdk_surface(monkeypatch, FakeSdkTools())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-provider-key")

    async def stream(**kwargs):
        yield claude_agent_sdk.ResultMessage(
            subtype="success",
            is_error=True,
            api_error_status=429,
            result="rate limit for secret-provider-key",
            num_turns=1,
            session_id="session",
            duration_ms=0,
            duration_api_ms=0,
        )

    patch_client_stream(monkeypatch, stream)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="", user_message="task", toolkit=FakeToolkit(), max_turns=1
    )
    assert result.stop_reason == "planner_error"
    assert "API error (HTTP 429): rate limit for " in result.error
    assert "secret-provider-key" not in result.error
    assert exploration_handoff(result) == "stop"


@pytest.mark.parametrize("stage", ["connect", "query", None])
@pytest.mark.parametrize("cleanup_error", [False, True])
def test_terminal_startup_failure_closes_input_and_drains_tools(
    tmp_path, monkeypatch, stage, cleanup_error, caplog
):
    fake_sdk = FakeSdkTools()
    patch_sdk_surface(monkeypatch, fake_sdk)
    closed = []
    secret = "private-cleanup-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)

    class Toolkit(FakeToolkit):
        def cancel_active_and_wait(self):
            super().cancel_active_and_wait()
            if cleanup_error:
                raise RuntimeError(f"toolkit boom with {secret}")

    toolkit = Toolkit()

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            if stage == "connect":
                raise RuntimeError("connect failed")
            return self

        async def __aexit__(self, *args):
            assert toolkit.cancel_calls == 1
            closed.append(True)

        async def query(self, prompt):
            if stage == "query":
                raise RuntimeError("query failed")

        async def receive_messages(self):
            yield {"type": "ResultMessage", "subtype": "success"}

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Client)
    result = make_planner(tmp_path, RecordingSink()).solve(
        system_prompt="",
        user_message="task",
        toolkit=toolkit,
        max_turns=3,
        input_queue=queue.Queue() if stage else None,
    )
    expected = (
        f"RuntimeError: {stage} failed"
        if stage
        else "Toolkit cleanup failed: toolkit boom with <ANTHROPIC_API_KEY>"
        if cleanup_error
        else None
    )
    if stage and cleanup_error:
        expected += "; Toolkit cleanup failed: toolkit boom with <ANTHROPIC_API_KEY>"
    assert result.error == expected
    assert result.stop_reason == ("planner_error" if expected else "completed")
    assert (result.stop_info or {}).get("cleanup_complete") is (
        False if cleanup_error else None
    )
    assert toolkit.cancel_calls == 1
    assert closed == ([] if stage == "connect" else [True])
    assert secret not in caplog.text
    for name in ("output_path", "raw_stream_path"):
        text = Path(result.stats[name]).read_text()
        assert secret not in text
        if expected:
            assert expected in text
