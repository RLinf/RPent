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

"""Claude Agent SDK planner.

A thin, SDK-first backend for RPent. ``solve()`` does four things:
prepare output files, bind the in-process tool runtime, drive the SDK
query, and assemble a ``PlannerResult``. Event rendering and stats
collection live in a single observation layer (``_Recorder``) that has
no backend state of its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import queue
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from rpent.dashboard.events import (
    DashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort, DashboardMessage
from rpent.dashboard.planner_control import PlannerInteractionControl
from rpent.planner.base import (
    REASONING_EFFORTS,
    Planner,
    PlannerResult,
    _wait_for_cleanup,
    add_mcp_prefix,
    cancel_and_wait,
    execute_tool,
    strip_mcp_prefix,
)
from rpent.planner.check import redact_secrets
from rpent.planner.utils.agent_runtime import AgentArtifacts, short_json, write_jsonl
from rpent.planner.utils.agent_session import TerminalInteraction
from rpent.planner.utils.http_mcp_server import HttpMcpServer, mcp_result
from rpent.planner.utils.sdk import get_field, jsonable
from rpent.session import MissingInfo, Payload
from rpent.session.claude_capture import ClaudeTraceCapture
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import SubagentToolkit, Toolkit, ToolResult
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.templates import substitute

logger = get_logger("claude")

_MAX_STREAM_BUFFER_BYTES = 8 * 1024 * 1024
_SUBAGENT_TOOL_PREFIX = "mcp__rpent_subagent__"

# ---------------------------------------------------------------------------
# Public backend
# ---------------------------------------------------------------------------


class ClaudeCodePlanner(Planner):
    """Planner backed by the Claude Agent SDK."""

    def __init__(
        self,
        *,
        output_dir: str,
        dashboard_events: DashboardEventSink,
        repo_root: str | Path | None = None,
        model: str = "sonnet",
        allowed_tools: str = "Bash Read Write Glob Grep",
        timeout_s: int = 600,
        max_budget_usd: float = 10.0,
        extra_dirs: list[str] | None = None,
        output_path: str | Path | None = None,
        reasoning_effort: str = "none",
        subagent_name: str | None = None,
        subagent_model: str | None = None,
    ):
        """Initialize the backend with an optional role sharing the main model by default."""
        self._output_dir = str(output_dir)
        self._repo_root = str(repo_root) if repo_root else str(get_repo_root())
        self._model = model
        self._subagent_name = subagent_name
        self._subagent_model = subagent_model or model
        self._allowed_tools = allowed_tools
        self._timeout_s = timeout_s
        self._max_budget_usd = max_budget_usd
        self._extra_dirs = extra_dirs or []
        self._output_path = Path(output_path) if output_path else None
        self._dashboard_events = dashboard_events
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        self._reasoning_effort = reasoning_effort

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        """Run a Claude Agent SDK session for the given prompt."""
        if input_queue is not None and dashboard_interaction is not None:
            raise ValueError(
                "input_queue and dashboard_interaction cannot be used together"
            )
        prompt = f"{system_prompt}\n\n{user_message}" if system_prompt else user_message
        try:
            return asyncio.run(
                self._solve_async(
                    prompt,
                    toolkit=toolkit,
                    max_turns=max_turns,
                    input_queue=input_queue,
                    dashboard_interaction=dashboard_interaction,
                )
            )
        finally:
            toolkit.set_tool_budget(None)

    # -- internal lifecycle -------------------------------------------------

    async def _solve_async(
        self,
        prompt: str,
        *,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        import claude_agent_sdk

        toolkit.set_tool_budget(max_turns)
        artifacts = AgentArtifacts("claude_agent_sdk", self._output_path)
        recorder = _Recorder(dashboard_events=self._dashboard_events)
        terminal = TerminalInteraction(input_queue) if input_queue is not None else None
        interaction = terminal if terminal is not None else dashboard_interaction
        init_output_dir(self._output_dir)
        try:
            task = toolkit.state.get_task()
        except RuntimeError:
            task = None
        run_id = uuid4().hex if task is not None and task.status == "running" else None
        capture = None
        error = None
        stop_reason = None
        reader = None
        driver = None
        run_task = None
        with (
            contextlib.ExitStack() as servers,
            artifacts.output_path.open("w") as output,
            artifacts.raw_stream_path.open("w") as raw,
        ):

            def emit(message: Any) -> None:
                write_jsonl(raw, _message_to_json(message))
                if rendered := recorder.observe(message):
                    output.write(rendered)
                    output.flush()
                    logger.info(rendered.rstrip())

            def emit_user(text: str | None = None) -> None:
                display = (
                    "[initial task instructions submitted]" if text is None else text
                )
                output.write(f"\n[user] {display}\n")
                output.flush()
                self._dashboard_events.emit(
                    TranscriptEvent(
                        {"type": "initial_prompt"}
                        if text is None
                        else {"type": "user", "text": text}
                    )
                )

            options = self._build_options(
                claude_agent_sdk,
                toolkit=toolkit,
                on_tool_result=lambda name, result: driver.observe_tool_result(
                    name, result
                ),
                run_id=run_id,
            )

            def capture_source_ids(meta: dict[str, Any]) -> dict[str, str]:
                source_ids = {"claude.run_id": run_id} if run_id is not None else {}
                tool_use_id = meta.get("claudecode/toolUseId")
                if isinstance(tool_use_id, str) and tool_use_id:
                    source_ids["claude.tool_use_id"] = tool_use_id
                return source_ids

            control = (
                PlannerInteractionControl(
                    interaction=interaction,
                    cancel_active_and_wait=toolkit.cancel_active_and_wait,
                    resume_calls=toolkit.resume_calls,
                    emit_user=emit_user,
                    emit_initial_user=emit_user,
                    queue_until_complete=True,
                )
                if interaction is not None
                else None
            )
            try:
                if self._subagent_name is not None:
                    for definition in options.agents.values():
                        subagent_toolkit = SubagentToolkit(toolkit)
                        servers.callback(subagent_toolkit.close)
                        server = HttpMcpServer(
                            subagent_toolkit,
                            allowed_tools=tuple(
                                name.removeprefix(_SUBAGENT_TOOL_PREFIX)
                                for name in definition.tools
                                if name.startswith(_SUBAGENT_TOOL_PREFIX)
                            ),
                            charge_tool_budget=False,
                            capture_source_ids=capture_source_ids,
                        )

                        def close_subagent_bridge(
                            bridge: HttpMcpServer = server,
                            child_toolkit: SubagentToolkit = subagent_toolkit,
                        ) -> None:
                            try:
                                child_toolkit.close()
                            finally:
                                bridge.stop()

                        servers.callback(close_subagent_bridge)
                        await _wait_for_cleanup(
                            asyncio.create_task(asyncio.to_thread(server.start))
                        )
                        definition.mcpServers = [
                            {"rpent_subagent": {"type": "http", "url": server.url}}
                        ]
                if run_id is not None:
                    capture = ClaudeTraceCapture(toolkit.state, run_id, prompt, options)
                driver = _ClaudeSessionDriver(
                    sdk=claude_agent_sdk,
                    options=options,
                    recorder=recorder,
                    emit=emit,
                    toolkit=toolkit,
                    control=control,
                )
                if terminal is not None:
                    reader = asyncio.create_task(terminal.read_input())
                # Human-supervised terminal sessions have no wall-clock cap.
                run_task = asyncio.create_task(driver.run(prompt))
                done, _ = await asyncio.wait(
                    (run_task,),
                    timeout=None if terminal is not None else self._timeout_s,
                )
                if not done:
                    stop_reason = "timeout"
                    error = f"Claude Agent SDK timed out after {self._timeout_s}s"
                    write_jsonl(raw, {"type": "timeout", "message": error})
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await run_task
                else:
                    await run_task
                    stop_reason = (
                        "finish"
                        if recorder.finish_result is not None
                        else "tool_limit"
                        if toolkit.tool_limit_reached
                        else recorder.stop_reason
                    )
            except Exception as exc:
                stop_reason = "planner_error"
                failure = redact_secrets(f"{type(exc).__name__}: {exc}")
                error = f"{error}; {failure}" if error else failure
            finally:
                if run_task is not None and not run_task.done():
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await _wait_for_cleanup(run_task)
                if control is not None:
                    control.end()
                if reader is not None:
                    await reader
                if capture is not None:
                    await _wait_for_cleanup(asyncio.create_task(capture.finish()))
            failures = [recorder.error, *(driver.errors if driver is not None else [])]
            if any(failures):
                stop_reason = "planner_error"
                error = "; ".join(
                    dict.fromkeys(item for item in [error, *failures] if item)
                )
            if error:
                write_jsonl(raw, {"type": "error", "message": error})
                output.write(f"\n[cc-planner] {error}\n")
                logger.info("[cc-planner] %s", error)

        return artifacts.result(
            finish_result=recorder.finish_result,
            final_response=None,
            stats={
                **recorder.stats(),
                "turns_used": toolkit.tool_calls_used,
                **({"claude_trace": capture.stats} if capture else {}),
            },
            error=error,
            stop_reason=stop_reason,
            cleanup_complete=driver.cleanup_complete if driver is not None else None,
        )

    # -- options + tool bridge ---------------------------------------------

    def _build_options(
        self,
        sdk: Any,
        *,
        toolkit: Toolkit,
        on_tool_result: Callable[[str, ToolResult], None] | None = None,
        run_id: str | None = None,
    ) -> Any:
        allowed = [
            part for part in self._allowed_tools.replace(",", " ").split() if part
        ]
        builtins = [name for name in allowed if "__" not in name]
        allowed.extend(
            add_mcp_prefix(declaration.name) for declaration in toolkit.list_tools()
        )
        agents = None
        if self._subagent_name is not None:
            from rpent.planner.subagents import build_claude_subagent

            name, definition = build_claude_subagent(
                self._subagent_name, sdk, toolkit=toolkit, model=self._subagent_model
            )
            definition.tools = [
                f"{_SUBAGENT_TOOL_PREFIX}{strip_mcp_prefix(tool_name)}"
                if tool_name.startswith("mcp__rpent__")
                else tool_name
                for tool_name in definition.tools
            ]
            allowed.extend(definition.tools)
            agents = {name: definition}
            if "Agent" not in builtins:
                builtins.append("Agent")
                allowed.append("Agent")

        thinking = {"type": "disabled"} if self._reasoning_effort == "none" else None
        effort = None if self._reasoning_effort == "none" else self._reasoning_effort
        return sdk.ClaudeAgentOptions(
            agents=agents,
            cwd=self._repo_root,
            model=self._model,
            max_budget_usd=self._max_budget_usd,
            max_buffer_size=_MAX_STREAM_BUFFER_BYTES,
            tools=builtins or None,
            allowed_tools=list(dict.fromkeys(allowed)),
            mcp_servers={
                "rpent": _build_rpent_server(
                    sdk,
                    toolkit=toolkit,
                    on_tool_result=on_tool_result,
                    run_id=run_id,
                ),
            },
            add_dirs=[self._output_dir, *self._extra_dirs],
            # Ignore user/project .claude configuration; RPent owns the loop.
            setting_sources=[],
            thinking=thinking,
            effort=effort,
            stderr=lambda line: logger.debug("[claude-sdk] %s", line.rstrip()),
        )


# ---------------------------------------------------------------------------
# SDK session driver
# ---------------------------------------------------------------------------


class _ClaudeSessionDriver:
    """Own one SDK client, queued turns, and its single message consumer."""

    def __init__(
        self,
        *,
        sdk: Any,
        options: Any,
        recorder: "_Recorder",
        emit: Callable[[Any], None],
        toolkit: Toolkit,
        control: PlannerInteractionControl | None = None,
    ) -> None:
        self._sdk = sdk
        self._options = options
        self._recorder = recorder
        self._emit = emit
        self._toolkit = toolkit
        self._control = control
        self._client: Any | None = None
        self._turn_done = asyncio.Event()
        self._turn_done.set()
        self._finished = asyncio.Event()
        self.errors: list[str] = []
        self.cleanup_complete: bool | None = None

    def observe_tool_result(self, name: str, result: ToolResult) -> None:
        """Record the tool verdict before ending a budget-limited session."""
        self._recorder.observe_tool_result(name, result)
        if self._toolkit.tool_limit_reached:
            self._finished.set()

    async def run(self, prompt: str) -> None:
        """Run one turn without input, or keep the same client for queued turns."""
        tasks: list[asyncio.Task[Any]] = []
        # Enter and exit the SDK context in the same task: its transport owns
        # an AnyIO task group. Drain tools before closing that transport.
        async with contextlib.AsyncExitStack() as stack:
            try:
                client = self._sdk.ClaudeSDKClient(options=self._options)
                self._client = await client.__aenter__()

                async def close_client(*exc_info):
                    try:
                        return await client.__aexit__(*exc_info)
                    except Exception as exc:
                        # Preserve a query or stream error already in flight.
                        self.cleanup_complete = False
                        self.errors.append(redact_secrets(f"SDK cleanup failed: {exc}"))
                        return False

                stack.push_async_exit(close_client)
                await self.query(prompt)
                if self._control is not None:
                    await self._control.start()
                tasks.append(asyncio.create_task(self._consume()))
                tasks.append(asyncio.create_task(self._finished.wait()))
                if self._control is not None:
                    tasks.append(asyncio.create_task(self._control.run(self)))
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
                if self._finished.is_set():
                    await asyncio.to_thread(
                        self._toolkit.wait_for_calls, budgeted_only=True
                    )
            finally:
                if self._control is not None:
                    self._control.end()
                try:
                    await cancel_and_wait(self._toolkit.cancel_active_and_wait)
                except Exception as exc:
                    self.cleanup_complete = False
                    failure = redact_secrets(f"Toolkit cleanup failed: {exc}")
                    self.errors.append(failure)
                    logger.error("%s", failure)
                finally:
                    cancelled = {task for task in tasks if task.cancel()}
                    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                    for task, outcome in zip(tasks, outcomes, strict=True):
                        if isinstance(outcome, Exception):
                            if task in cancelled:
                                self.cleanup_complete = False
                            self.errors.append(
                                redact_secrets(f"{type(outcome).__name__}: {outcome}")
                            )
                    self._client = None

    async def query(self, text: str) -> None:
        """Submit one user turn after the previous turn has drained."""
        if not self._turn_done.is_set():
            raise RuntimeError("Cannot submit while a Claude turn is active")
        self._turn_done.clear()
        self._recorder.stop_reason = None
        try:
            if self._control is None:
                await self._client.query(text)
            else:
                # A Claude result can originate from an injected background turn.
                self._recorder.query_id = str(uuid4())

                async def prompt():
                    yield {
                        "type": "user",
                        "uuid": self._recorder.query_id,
                        "message": {"role": "user", "content": text},
                        "parent_tool_use_id": None,
                    }

                await self._client.query(prompt())
        except BaseException:
            self._turn_done.set()
            raise

    async def submit(self, message: DashboardMessage) -> int:
        """Submit queued input as a new Claude query."""
        await self.query(message.text)
        return 1

    async def interrupt(self) -> int:
        """Wait for the interrupted turn's result before accepting new input."""
        if self._turn_done.is_set():
            return 0
        self._recorder.interrupt_requested = True
        try:
            await self._client.interrupt()
            # The SDK acknowledgement can precede old tool request completion.
            await asyncio.wait_for(self._turn_done.wait(), timeout=15)
        finally:
            self._recorder.interrupt_requested = False
        return 1

    async def _consume(self) -> None:
        async for message in self._client.receive_messages():
            self._emit(message)
            completed = _kind(message) == "ResultMessage"
            if completed and self._recorder.matches_query(message) is False:
                if self._recorder.error:
                    return
                continue
            if completed:
                self._turn_done.set()
            # A confirmed finish ends the task before queued input can flush.
            if (
                self._recorder.finish_result is not None
                or self._recorder.stop_reason == "budget"
                or self._recorder.error
            ):
                return
            if completed and not self._recorder.interrupt_requested:
                if self._control is None:
                    return
                await self._control.complete(self)


# ---------------------------------------------------------------------------
# Observation layer
# ---------------------------------------------------------------------------


@dataclass
class _Recorder:
    """Pure adapter: consume SDK messages, emit text + accumulate stats.

    Holds no backend state. Errors that the SDK itself reports become
    ``recorder.error``; transport-level errors are written beside the transcript.
    """

    dashboard_events: DashboardEventSink
    turns: int = 0
    _seen_assistant_ids: set[str] = field(default_factory=set)
    tool_calls: int = 0
    tool_names: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(
        default_factory=lambda: {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cache_creation_input_tokens": 0,
            "total_cache_read_input_tokens": 0,
        }
    )
    total_cost_usd: float | None = None
    finish_result: dict[str, Any] | None = None
    error: str | None = None
    stop_reason: str | None = None
    query_id: str | None = None
    interrupt_requested: bool = False
    interruption_diagnostics: list[str] = field(default_factory=list)

    # -- public ------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {
            **(
                {"interruption_diagnostics": self.interruption_diagnostics}
                if self.interruption_diagnostics
                else {}
            ),
            "tool_calls": self.tool_calls,
            "total_cost_usd": self.total_cost_usd,
            **self.usage,
        }

    def observe_tool_result(self, name: str, result: ToolResult) -> None:
        """Accept only the toolkit's authoritative finish verdict."""
        if (
            name == "finish"
            and not result.is_error
            and result.data.get("_finish") is True
            and self.finish_result is None
        ):
            self.finish_result = dict(result.data)

    def observe(self, message: Any) -> str:
        kind = _kind(message)
        if kind == "SystemMessage":
            rendered = self._system(message)
        elif kind == "AssistantMessage":
            rendered = self._assistant(message)
        elif kind == "UserMessage":
            rendered = self._user(message)
        elif kind == "ResultMessage":
            rendered = self._result(message)
        else:
            rendered = ""
        self.dashboard_events.emit(
            UsageEvent(
                inp=self.usage["total_input_tokens"],
                out=self.usage["total_output_tokens"],
                tool_calls=self.tool_calls,
            )
        )
        return rendered

    # -- per-message handlers ---------------------------------------------

    def _system(self, message: Any) -> str:
        subtype = get_field(message, "subtype", "")
        if subtype == "thinking_tokens":
            return ""
        data = get_field(message, "data", {})
        session = data.get("session_id") if isinstance(data, dict) else ""
        return f"[cc-system] subtype={subtype} session={session}\n"

    def _assistant(self, message: Any) -> str:
        self._add_usage(get_field(message, "usage"))
        lines: list[str] = []
        if get_field(message, "parent_tool_use_id") is None:
            # One Claude response may arrive as multiple messages with the same ID.
            assistant_id = get_field(message, "message_id") or get_field(
                message, "uuid"
            )
            if not assistant_id or assistant_id not in self._seen_assistant_ids:
                if assistant_id:
                    self._seen_assistant_ids.add(str(assistant_id))
                self.turns += 1
                lines.append(f"\n[agent] === model response {self.turns} ===\n")
        for block in get_field(message, "content", []) or []:
            block_kind = _kind(block)
            if block_kind == "TextBlock":
                text = str(get_field(block, "text", "")).strip()
                if text:
                    lines.append(f"[claude] {text}\n")
                    self.dashboard_events.emit(
                        TranscriptEvent({"type": "text", "text": text})
                    )
            elif block_kind == "ThinkingBlock":
                thinking = str(get_field(block, "thinking", "")).strip()
                if thinking:
                    lines.append(f"[claude-thinking] {thinking}\n")
                    self.dashboard_events.emit(
                        TranscriptEvent({"type": "thinking", "text": thinking})
                    )
            elif block_kind == "ToolUseBlock":
                tool_id = str(get_field(block, "id", ""))
                name = strip_mcp_prefix(str(get_field(block, "name", "tool")))
                self.tool_names[tool_id] = name
                tool_input = get_field(block, "input", {}) or {}
                lines.append(f"[tool->] {name}: {short_json(tool_input, limit=500)}\n")
                self.dashboard_events.emit(
                    TranscriptEvent(
                        {"type": "tool_call", "tool": name, "args": tool_input}
                    )
                )
            elif block_kind == "ToolResultBlock":
                lines.append(self._tool_result(block))
        if assistant_error := get_field(message, "error"):
            self.error = redact_secrets(f"Claude assistant error: {assistant_error}")
            lines.append(f"[cc-assistant-error] {assistant_error}\n")
        return "".join(lines)

    def _user(self, message: Any) -> str:
        tool_use_id = get_field(message, "parent_tool_use_id")
        content = get_field(message, "content", "")
        if tool_use_id:
            return self._tool_result_content(content, tool_use_id=str(tool_use_id))
        if isinstance(content, list):
            return "".join(
                self._tool_result(block)
                for block in content
                if _kind(block) == "ToolResultBlock"
            )
        return ""

    def _tool_result(self, block: Any, *, tool_use_id: str | None = None) -> str:
        return self._tool_result_content(
            get_field(block, "content", ""),
            tool_use_id=tool_use_id or str(get_field(block, "tool_use_id", "")),
            is_error=get_field(block, "is_error"),
        )

    def _tool_result_content(
        self,
        content: Any,
        *,
        tool_use_id: str,
        is_error: Any = None,
    ) -> str:
        self.tool_calls += 1
        name = self.tool_names.get(tool_use_id, "tool_result")
        summary: dict[str, Any] = {"size": _payload_size(content)}
        image_count = _content_image_count(content)
        if image_count:
            summary["images"] = image_count
        if is_error:
            summary["is_error"] = bool(is_error)
        self.dashboard_events.emit(
            TranscriptEvent(
                {
                    "type": "tool_result",
                    "tool": name,
                    "result": {**summary, "is_error": bool(is_error)},
                }
            )
        )
        return f"[tool<-] {name}: {json.dumps(summary, ensure_ascii=False)}\n"

    def matches_query(self, message: Any) -> bool | None:
        """Match an attributed result, retaining legacy completions without IDs."""
        query = get_field(message, "user_message_uuid")
        queries = get_field(message, "user_message_uuids") or []
        if self.query_id is not None and (query or queries):
            return self.query_id == query or self.query_id in queries
        if get_field(get_field(message, "origin"), "kind") not in (None, "human"):
            return False
        return None

    def _result(self, message: Any) -> str:
        if usage := get_field(message, "usage"):
            self._set_usage(usage)
        if cost := get_field(message, "total_cost_usd"):
            self.total_cost_usd = float(cost)
        subtype = get_field(message, "subtype", "")
        terminal = get_field(message, "terminal_reason")
        api_error = get_field(message, "api_error_status")
        errors = get_field(message, "errors") or []
        cancelled = terminal in {"aborted_streaming", "aborted_tools"}
        matches = self.matches_query(message)
        if (
            matches is True
            and self.interrupt_requested
            and cancelled
            and not (api_error or errors)
            and subtype in {"success", "error_during_execution"}
        ):
            self.stop_reason = "cancelled"
            self.interruption_diagnostics.append(terminal)
        elif matches is not False and not api_error and _budget_result(subtype, errors):
            self.stop_reason = "budget"
        elif get_field(message, "is_error", False) or api_error or errors:
            cause = f"API error (HTTP {api_error})" if api_error else subtype or "error"
            detail = "; ".join(errors)
            if api_error and not detail:
                detail = get_field(message, "result") or ""
            self.error = self.error or redact_secrets(
                f"Claude Agent SDK result {cause}" + (f": {detail}" if detail else "")
            )
        elif matches is not False and cancelled:
            self.stop_reason = "cancelled"
        elif matches is not False and subtype == "success":
            self.stop_reason = "completed"

        parts = ["[cc-result]", str(get_field(message, "subtype", ""))]
        if duration_ms := get_field(message, "duration_ms"):
            parts.append(f"duration={duration_ms / 1000:.1f}s")
        if self.total_cost_usd is not None:
            parts.append(f"cost=${self.total_cost_usd:.4f}")
        if result := str(get_field(message, "result", "") or ""):
            parts.append(f"result_size={len(result)}")
        usage_line = (
            f"\n[usage] in={self.usage['total_input_tokens']} "
            f"cache_create={self.usage['total_cache_creation_input_tokens']} "
            f"cache_read={self.usage['total_cache_read_input_tokens']} "
            f"out={self.usage['total_output_tokens']} tool_calls={self.tool_calls}"
        )
        return " ".join(p for p in parts if p) + usage_line + "\n"

    # -- usage helpers ----------------------------------------------------

    def _add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        self.usage["total_input_tokens"] += int(usage.get("input_tokens") or 0)
        self.usage["total_output_tokens"] += int(usage.get("output_tokens") or 0)
        self.usage["total_cache_creation_input_tokens"] += int(
            usage.get("cache_creation_input_tokens") or 0
        )
        self.usage["total_cache_read_input_tokens"] += int(
            usage.get("cache_read_input_tokens") or 0
        )

    def _set_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        self.usage = {
            "total_input_tokens": int(usage.get("input_tokens") or 0),
            "total_output_tokens": int(usage.get("output_tokens") or 0),
            "total_cache_creation_input_tokens": int(
                usage.get("cache_creation_input_tokens") or 0
            ),
            "total_cache_read_input_tokens": int(
                usage.get("cache_read_input_tokens") or 0
            ),
        }


# ---------------------------------------------------------------------------
# Tool bridge (RPent registry -> SDK MCP server)
# ---------------------------------------------------------------------------


def _build_rpent_server(
    sdk: Any,
    *,
    toolkit: Toolkit,
    on_tool_result: Callable[[str, ToolResult], None] | None = None,
    run_id: str | None = None,
) -> Any:
    sdk_tools = []
    for declaration in toolkit.list_tools():
        name = declaration.name
        description = declaration.description
        input_schema = substitute(declaration.input_schema)

        async def run_tool(
            args: dict[str, Any],
            *,
            tool_name: str = name,
        ) -> dict[str, Any]:
            arguments = args or {}
            if run_id is None:
                result = await execute_tool(toolkit, tool_name, arguments)
                if on_tool_result is not None:
                    on_tool_result(tool_name, result)
                return _tool_result_to_mcp(result)
            try:
                meta = server["instance"].request_context.meta
            except LookupError:
                meta = None
            return await _run_captured_tool(
                toolkit,
                tool_name,
                arguments,
                run_id,
                getattr(meta, "claudecode/toolUseId", None),
                on_tool_result=on_tool_result,
            )

        run_tool.__name__ = f"rpent_{name}"
        sdk_tools.append(sdk.tool(name, description, input_schema)(run_tool))

    server = sdk.create_sdk_mcp_server(name="rpent", version="0.1.0", tools=sdk_tools)
    return server


async def _run_captured_tool(
    toolkit: Toolkit,
    name: str,
    arguments: dict[str, Any],
    run_id: str,
    tool_use_id: str | None,
    *,
    on_tool_result: Callable[[str, ToolResult], None] | None = None,
) -> dict[str, Any]:
    state = toolkit.state
    source_ids = {"claude.run_id": run_id}
    if isinstance(tool_use_id, str) and tool_use_id:
        source_ids["claude.tool_use_id"] = tool_use_id
        planner_missing = MissingInfo("pending", "Waiting for Claude trace import.")
    else:
        planner_missing = MissingInfo(
            "not_exposed", "Claude did not provide a tool use ID."
        )
    tool_id = state.register_tool_call(
        planner_id=None,
        origin="unknown",
        name=name,
        arguments=Payload("mcp.tool_args", arguments, completeness="complete"),
        source_ids=source_ids,
        missing={
            "planner_id": planner_missing,
            "raw_result": MissingInfo("pending", "Waiting for execution."),
            "feedback": MissingInfo(
                "pending", "Waiting for the Claude SDK tool result."
            ),
        },
    )
    capture = ToolCallCapture(state, tool_id)
    try:
        with capture.bind():
            result = await execute_tool(toolkit, name, arguments)
        if on_tool_result is not None:
            on_tool_result(name, result)
        if not capture.finished:
            capture.finish("failed", str(result.data.get("error", "")))
        feedback = _tool_result_to_mcp(result)
    except BaseException as exc:
        if not capture.finished:
            capture.finish(
                "cancelled"
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                else "failed",
                f"{type(exc).__name__}: {exc}",
            )
        state.update_tool_call(
            tool_id,
            missing={
                "feedback": MissingInfo(
                    "not_recorded", "Claude SDK tool handler did not return feedback."
                )
            },
        )
        raise
    state.update_tool_call(
        tool_id,
        feedback=Payload(
            "claude.sdk_tool_result",
            feedback,
            completeness="complete",
            base64_paths={
                f"/content/{i}/data": ""
                for i, block in enumerate(feedback["content"])
                if block["type"] == "image"
            },
        ),
        missing={"feedback": None},
    )
    return feedback


def _tool_result_to_mcp(result: ToolResult) -> dict[str, Any]:
    """Render native tool data and images using the Claude SDK result shape."""
    response: dict[str, Any] = {"content": mcp_result(result)["content"]}
    if result.is_error:
        response["is_error"] = True
    return response


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _kind(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("type") or value.get("kind") or "")
    return value.__class__.__name__


def _budget_result(subtype: str, errors: list[str]) -> bool:
    # The CLI also uses error_max_budget_usd for a pricing failure. Only its
    # normal limit notice can accompany a budget result without an error.
    notices = {
        "error_max_turns": r"Reached maximum number of turns \(\d+\)",
        "error_max_budget_usd": r"Reached maximum budget \(\$\d+(?:\.\d+)?(?:e[+-]?\d+)?\)",
    }
    notice = notices.get(subtype)
    return notice is not None and (
        not errors or (len(errors) == 1 and re.fullmatch(notice, errors[0]) is not None)
    )


def _message_to_json(message: Any) -> dict[str, Any]:
    if isinstance(message, dict) or dataclasses.is_dataclass(message):
        data = message
    elif hasattr(message, "__dict__"):
        data = vars(message)
    else:
        data = {"value": repr(message)}
    return {"type": _kind(message), **jsonable(data)}


def _payload_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _content_image_count(value: Any) -> int:
    if isinstance(value, list):
        count = 0
        for item in value:
            if isinstance(item, dict) and item.get("type") == "image":
                count += 1
        return count
    text = str(value)
    return text.count("'type': 'image'") + text.count('"type": "image"')
