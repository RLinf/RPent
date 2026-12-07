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

import asyncio
import queue
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import acp
import claude_agent_sdk
import httpx
import pytest
from acp.schema import PromptResponse
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from rpent.dashboard.events import NullDashboardEventSink, RunStartedEvent
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager
from rpent.planner import claude_code, codex, gemini_cli, opencode
from rpent.planner.base import execute_tool
from rpent.planner.utils import agent_session as interactive
from rpent.planner.utils.acp import AcpRecorder
from rpent.planner.utils.agent_runtime import AgentArtifacts
from rpent.tools import Toolkit as BaseToolkit
from rpent.tools import ToolResult, tool
from rpent.tools.common import CommonTools
from rpent.tools.toolkit import current_tool_operation
from rpent.utils.logging import init_output_dir


@pytest.fixture(autouse=True)
def logging_directory(tmp_path):
    init_output_dir(tmp_path)


@pytest.fixture
def dashboard(tmp_path):
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec={
            "task": {
                "command": "/rpent-task",
                "usage": "/rpent-task",
                "fields": (),
                "display": "test",
                "output_slug": "test",
            },
            "runtime_components": (),
            "primitives": (),
        },
    )
    state.shared_services_ready()
    state.submit_input("/rpent-task")
    assert state.wait_for_task(timeout=0) is not None
    state.emit(RunStartedEvent())
    return state


def test_repeated_terminal_shutdown_does_not_stop_the_next_session():
    async def scenario():
        input_queue = queue.Queue()
        for _ in range(2):
            terminal = interactive.TerminalInteraction(input_queue)
            reader = asyncio.create_task(terminal.read_input())
            input_queue.put("follow-up")

            async def wait_for_input():
                while terminal.interaction_version == 0:
                    await asyncio.sleep(0)

            try:
                await asyncio.wait_for(wait_for_input(), timeout=2)
                assert not terminal.task_replacement_requested
                assert terminal.claim_next_pending_message().text == "follow-up"
            finally:
                terminal.seal_interaction()
                terminal.seal_interaction()
                await asyncio.wait_for(reader, timeout=2)
            assert input_queue.empty()

    asyncio.run(scenario())


def test_tool_budget_end_cancels_and_drains_exempt_background_call(tmp_path):
    toolkit = BaseToolkit(
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    child_started = threading.Event()
    child_drained = threading.Event()
    child_results = []
    closed = []

    @tool(readonly=True)
    def narrate() -> ToolResult:
        operation = current_tool_operation()
        child_started.set()
        try:
            assert operation.cancel_event.wait(5), "background call was not cancelled"
            toolkit.raise_if_cancelled()
            return ToolResult()
        finally:
            child_drained.set()

    toolkit.add_tool(narrate)

    class Session:
        stop_reason = None
        cleanup_complete = None

        def __init__(self, url, control, emit):
            self.url = url
            self.diagnostics = []

        async def run(self, prompt):
            with toolkit.tool_budget_scope(charge=False):
                self.child = asyncio.create_task(execute_tool(toolkit, "narrate", {}))
            assert await asyncio.to_thread(child_started.wait, 2)
            async with httpx.AsyncClient(trust_env=False) as client:
                async with streamable_http_client(self.url, http_client=client) as (
                    read,
                    write,
                    _,
                ):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            "list_dir", {"path": str(tmp_path)}
                        )
                        assert not result.isError
                        await asyncio.Event().wait()

        async def close(self):
            assert child_drained.is_set(), "session closed before background drain"
            child_results.append(await self.child)
            closed.append(True)

    artifacts = AgentArtifacts("test", tmp_path / "agent.out")
    try:
        error, stop_reason, cleanup_complete = asyncio.run(
            interactive.run_agent(
                prompt="inspect",
                toolkit=toolkit,
                max_turns=1,
                artifacts=artifacts,
                recorder=AcpRecorder(NullDashboardEventSink()),
                events=NullDashboardEventSink(),
                create_session=Session,
                timeout_s=3,
                label="test agent",
                input_queue=None,
                interaction=None,
            )
        )
    finally:
        toolkit.close()
    assert error is None
    assert stop_reason == "tool_limit"
    assert cleanup_complete is None
    assert toolkit.tool_calls_used == 1
    assert child_results[0].data["code"] == "tool_cancelled"
    assert closed == [True]


@pytest.mark.parametrize("backend", ["codex", "gemini_cli", "claude_code", "opencode"])
@pytest.mark.parametrize("channel", ["terminal", "dashboard"])
def test_queue_interrupt_and_continuation_share_one_session(
    tmp_path, monkeypatch, backend, channel, dashboard
):
    events = []
    turns = []
    sessions = []
    input_queue = queue.Queue()

    class Toolkit(BaseToolkit):
        def __init__(self):
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                memory=MemoryManager(tmp_path / "memory"),
            )

        def _register_common_tools(self):
            self.add_tool(
                tool(name="inspect_scene", readonly=True)(lambda: ToolResult(data={}))
            )

        def cancel_active_and_wait(self):
            events.append("cancel_tools")
            super().cancel_active_and_wait()

        def resume_calls(self):
            events.append("resume_tools")
            super().resume_calls()

    class Server:
        def __init__(self, toolkit, **kwargs):
            pass

        def start(self):
            events.append("mcp_start")
            return "http://127.0.0.1:12345/mcp/"

        def stop(self):
            events.append("mcp_stop")

    class Turn:
        def __init__(self, text):
            self.text = text
            assert not toolkit.execute_tool("inspect_scene", {}).is_error
            self.result = asyncio.get_running_loop().create_future()
            turns.append(self)
            events.append(f"submit:{text}")

        async def stream(self):
            status = await self.result
            yield {"method": "turn/completed", "payload": {"turn": {"status": status}}}

        async def interrupt(self):
            events.append("interrupt")
            if not self.result.done():
                self.result.set_result("interrupted")

        async def steer(self, text):
            pytest.fail("queued input must not steer an active turn")

    class Thread:
        async def turn(self, text, **kwargs):
            return Turn(text)

    class Codex:
        def __init__(self, config):
            pass

        async def thread_start(self, **kwargs):
            sessions.append("codex-thread")
            return Thread()

        async def close(self):
            events.append("agent_close")

    class Connection:
        async def initialize(self, **kwargs):
            return acp.schema.InitializeResponse(
                protocol_version=acp.PROTOCOL_VERSION,
                agent_capabilities=acp.schema.AgentCapabilities(
                    mcp_capabilities=acp.schema.McpCapabilities(http=True)
                ),
            )

        async def new_session(self, **kwargs):
            sessions.append("gemini-session")
            return acp.schema.NewSessionResponse(session_id="gemini-session")

        async def prompt(self, session_id, prompt):
            assert session_id == "gemini-session"
            turn = Turn(prompt[0].text)
            status = await turn.result
            return PromptResponse(
                stop_reason="cancelled" if status == "interrupted" else "end_turn"
            )

        async def cancel(self, session_id):
            assert session_id == "gemini-session"
            await turns[-1].interrupt()

    class ClaudeClient:
        def __init__(self, *, options):
            self.pending = asyncio.Queue()

        async def __aenter__(self):
            self.owner = asyncio.current_task()
            sessions.append("claude-session")
            return self

        async def __aexit__(self, *args):
            assert asyncio.current_task() is self.owner
            events.append("agent_close")

        async def query(self, text):
            message = await anext(text)
            turn = Turn(message["message"]["content"])
            await self.pending.put((turn, message["uuid"]))

        async def receive_messages(self):
            while True:
                turn, query_id = await self.pending.get()
                status = await turn.result
                yield {
                    "type": "ResultMessage",
                    "subtype": "success",
                    "is_error": status == "interrupted",
                    "terminal_reason": "aborted_tools"
                    if status == "interrupted"
                    else "completed",
                    "user_message_uuid": query_id,
                }

        async def interrupt(self):
            await turns[-1].interrupt()

    @asynccontextmanager
    async def spawn(client, binary, *args, **kwargs):
        assert "acp" in args if backend == "opencode" else "--acp" in args
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        try:
            yield Connection(), SimpleNamespace(stderr=stderr)
        finally:
            events.append("agent_close")

    monkeypatch.setattr(interactive, "HttpMcpServer", Server)
    monkeypatch.setattr(codex.openai_codex, "AsyncCodex", Codex)
    monkeypatch.setattr(acp, "spawn_agent_process", spawn)
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", ClaudeClient)
    monkeypatch.setenv("GEMINI_BIN", "/fake/gemini")
    monkeypatch.setenv("OPENCODE_BIN", "/fake/opencode")
    cls = {
        "codex": codex.CodexPlanner,
        "gemini_cli": gemini_cli.GeminiCliPlanner,
        "claude_code": claude_code.ClaudeCodePlanner,
        "opencode": opencode.OpenCodePlanner,
    }[backend]
    planner = cls(
        output_dir=str(tmp_path),
        output_path=tmp_path / "agent.out",
        dashboard_events=NullDashboardEventSink(),
        timeout_s=5,
    )

    async def wait_until(condition):
        async def poll():
            while not condition():
                await asyncio.sleep(0.001)

        await asyncio.wait_for(poll(), timeout=2)

    toolkit = Toolkit()

    async def scenario():
        solve = (
            planner._solve_async(
                "initial",
                toolkit=toolkit,
                max_turns=5,
                input_queue=input_queue if channel == "terminal" else None,
                dashboard_interaction=dashboard if channel == "dashboard" else None,
            )
            if backend == "claude_code"
            else planner._solve(
                prompt="initial",
                toolkit=toolkit,
                max_turns=5,
                input_queue=input_queue if channel == "terminal" else None,
                interaction=dashboard if channel == "dashboard" else None,
            )
        )
        task = asyncio.create_task(solve)
        try:
            await wait_until(lambda: len(turns) == 1)
            if channel == "terminal":
                input_queue.put("ordinary")
            else:
                dashboard.submit_input("ordinary")
            await wait_until(input_queue.empty)
            await asyncio.sleep(0.02)
            assert [turn.text for turn in turns] == ["initial"]
            assert "interrupt" not in events
            turns[0].result.set_result("completed")
            await wait_until(lambda: len(turns) == 2)
            assert turns[1].text == "ordinary"
            if channel == "terminal":
                input_queue.put("later")
                input_queue.put("/interrupt urgent")
            else:
                dashboard.submit_input("urgent")
                dashboard.submit_input("later")
                assert dashboard.request_interrupt() == "accepted"
            await wait_until(lambda: len(turns) == 3)
            assert turns[2].text == "urgent"
            assert events.index("cancel_tools") < events.index("interrupt")
            assert (
                events.index("interrupt")
                < events.index("resume_tools")
                < events.index("submit:urgent")
            )
            turns[2].result.set_result("completed")
            await wait_until(lambda: len(turns) == 4)
            assert turns[3].text == "later"
        finally:
            if channel == "terminal":
                input_queue.put(None)
            else:
                dashboard.seal_interaction()
            result = await asyncio.wait_for(task, timeout=3)
        assert result.error is None
        assert result.stats["turns_used"] == 4
        assert len(sessions) == 1
        assert events[-1] == ("agent_close" if backend == "claude_code" else "mcp_stop")
        if backend == "claude_code":
            assert "mcp_start" not in events
        assert "agent_close" in events
        assert "[user] ordinary" in (tmp_path / "agent.out").read_text()
        assert "[user] urgent" in (tmp_path / "agent.out").read_text()

    asyncio.run(scenario())


@pytest.mark.parametrize("channel", ["terminal", "dashboard"])
def test_claude_confirmed_finish_does_not_send_pending_input(
    tmp_path, monkeypatch, channel, dashboard
):
    # Use the real SDK MCP registration with a fake client, not a model request.
    input_queue = queue.Queue()
    queries = []
    verdict = {"_finish": True, "status": "failure", "summary": "operator aborted"}

    toolkit = BaseToolkit(
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    toolkit.add_tool(
        CommonTools.finish.with_handler(lambda **kwargs: ToolResult(data=verdict)),
        replace=True,
    )

    class Client:
        def __init__(self, *, options):
            self.options = options

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def query(self, text):
            message = await anext(text)
            queries.append(message["message"]["content"])

        async def receive_messages(self):
            if channel == "terminal":
                input_queue.put("must remain unsent")
            else:
                dashboard.submit_input("must remain unsent")
            await asyncio.sleep(0.02)
            # Invoke the SDK server's registered handler through its MCP API.
            server = self.options.mcp_servers["rpent"]["instance"]
            from mcp.types import CallToolRequest, CallToolRequestParams

            response = await server.request_handlers[CallToolRequest](
                CallToolRequest(
                    params=CallToolRequestParams(
                        name="finish",
                        arguments={"status": "success", "summary": "claim"},
                    )
                )
            )
            assert not response.root.isError
            yield {"type": "ResultMessage", "subtype": "success"}

    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", Client)
    planner = claude_code.ClaudeCodePlanner(
        output_dir=str(tmp_path),
        dashboard_events=NullDashboardEventSink(),
    )
    result = planner.solve(
        system_prompt="",
        user_message="initial",
        toolkit=toolkit,
        max_turns=3,
        input_queue=input_queue if channel == "terminal" else None,
        dashboard_interaction=dashboard if channel == "dashboard" else None,
    )
    assert result.error is None
    assert result.finish_result == verdict
    assert queries == ["initial"]
    if channel == "dashboard":
        message = dashboard.snapshot()["interaction"]["messages"][0]
        assert message["status"] == "unsent"


@pytest.mark.parametrize(
    "outcome, expected_error",
    [
        ("mcp_error", "RuntimeError: MCP did not start"),
        ("startup_error", "RuntimeError: backend startup failed"),
        ("timeout", "test agent timed out after 0.05s"),
        ("cleanup_error", "Toolkit cleanup failed: <redacted>"),
        ("session_errors", "backend returned an error; session close failed"),
        (
            "both_errors",
            "RuntimeError: backend startup failed; Toolkit cleanup failed: <redacted>",
        ),
        ("finish", None),
    ],
)
def test_interactive_cleanup_and_finish_preserve_unsent_input(
    tmp_path, monkeypatch, dashboard, outcome, expected_error, caplog
):
    events = []

    class Server:
        def __init__(self, toolkit, **kwargs):
            pass

        def start(self):
            events.append("mcp_start")
            if outcome == "mcp_error":
                raise RuntimeError("MCP did not start")
            return "http://127.0.0.1:12345/mcp/"

        def stop(self):
            events.append("mcp_stop")

    class Session:
        stop_reason = None
        cleanup_complete = None

        def __init__(self, url, control, emit):
            self.control, self.emit = control, emit
            self.diagnostics = []

        async def run(self, prompt):
            if outcome in {"startup_error", "both_errors"}:
                raise RuntimeError("backend startup failed")
            await self.control.start()
            dashboard.submit_input("never send after finish or timeout")
            if outcome == "session_errors":
                self.diagnostics.append("backend returned an error")
            elif outcome == "finish":
                self.emit(
                    {
                        "type": "rpent_tool",
                        "name": "finish",
                        "args": {},
                        "is_error": False,
                        "result": {"_finish": True, "status": "success"},
                    }
                )
                await self.control.complete(self)
            elif outcome == "timeout":
                await asyncio.Event().wait()

        async def submit(self, message):
            pytest.fail("pending input must not be sent after task termination")

        async def close(self):
            events.append("agent_close")
            if outcome == "session_errors":
                self.diagnostics.append("session close failed")
                self.cleanup_complete = False

    monkeypatch.setattr(interactive, "HttpMcpServer", Server)
    artifacts = AgentArtifacts("test", tmp_path / "agent.out")
    recorder = AcpRecorder(NullDashboardEventSink())

    def cancel():
        events.append("cancel_tools")
        if outcome in {"cleanup_error", "both_errors"}:
            raise RuntimeError("private-key-value")

    toolkit = BaseToolkit(
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    toolkit.cancel_active_and_wait = cancel
    error, stop_reason, cleanup_complete = asyncio.run(
        interactive.run_agent(
            prompt="initial",
            toolkit=toolkit,
            max_turns=3,
            artifacts=artifacts,
            recorder=recorder,
            events=NullDashboardEventSink(),
            create_session=Session,
            timeout_s=0.05,
            label="test agent",
            input_queue=None,
            interaction=dashboard,
            redact=lambda text: text.replace("private-key-value", "<redacted>"),
        )
    )
    expected_events = ["mcp_start", "cancel_tools"]
    if outcome != "mcp_error":
        expected_events.append("agent_close")
    assert events == [*expected_events, "mcp_stop"]
    assert error == expected_error
    assert cleanup_complete is (
        False if outcome in {"cleanup_error", "both_errors", "session_errors"} else None
    )
    assert stop_reason == (
        "timeout" if outcome == "timeout" else "planner_error" if error else "finish"
    )
    assert dashboard.planner_activity == "ended"
    assert "private-key-value" not in caplog.text
    for path in (artifacts.output_path, artifacts.raw_stream_path):
        assert "private-key-value" not in path.read_text()
        if error:
            assert error in path.read_text()
    if outcome not in {"mcp_error", "startup_error", "both_errors"}:
        assert dashboard.snapshot()["interaction"]["messages"][0]["status"] == "unsent"
    if outcome == "finish":
        assert recorder.finish_result["status"] == "success"
