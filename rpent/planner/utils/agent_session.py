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

"""External agent sessions with optional queued terminal or Dashboard input."""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from rpent.cli.tui import next_user_line
from rpent.dashboard.events import DashboardEventSink, TranscriptEvent
from rpent.dashboard.interaction import DashboardInteractionPort, DashboardMessage
from rpent.dashboard.planner_control import PlannerInteractionControl
from rpent.planner.base import cancel_and_wait
from rpent.planner.utils.agent_runtime import AgentArtifacts, write_jsonl
from rpent.planner.utils.http_mcp_server import HttpMcpServer
from rpent.tools import ToolResult
from rpent.tools.base import finish_payload
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("agent_session")


class TerminalInteraction:
    """Adapt terminal lines to the existing queued interaction controller.

    All mutations run on the session event loop. The condition only bridges
    the controller's blocking change wait; the input reader owns its queue.
    """

    def __init__(self, input_queue: queue.Queue[str | None]) -> None:
        self._input_queue = input_queue
        self._condition = threading.Condition()
        self._pending: deque[DashboardMessage] = deque()
        self._messages: dict[str, DashboardMessage] = {}
        self.planner_activity = "starting"
        self.interaction_version = 0
        self.task_replacement_requested = False
        self._interrupt_requested = False

    def _changed(self) -> None:
        with self._condition:
            self.interaction_version += 1
            self._condition.notify_all()

    async def read_input(self) -> None:
        """Queue ordinary input; reserve /interrupt for explicit cancellation."""
        while self.planner_activity != "ended":
            line = await asyncio.to_thread(next_user_line, self._input_queue)
            if self.planner_activity == "ended":
                return
            if line is None:
                self.task_replacement_requested = True
                self._changed()
                return
            command, _, remainder = line.partition(" ")
            force = command.lower() == "/interrupt"
            text = remainder.strip() if force else line
            if text:
                message = DashboardMessage(str(len(self._messages)), text, "pending")
                self._messages[message.message_id] = message
                if force:
                    self._pending.appendleft(message)
                else:
                    self._pending.append(message)
                logger.info("[queued] %s", text)
            if force:
                self._interrupt_requested = True
            self._changed()

    def wait_for_interaction_change(
        self, since: int, timeout: float | None = None
    ) -> int:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self.interaction_version != since
                    or self.planner_activity == "ended"
                ),
                timeout=timeout,
            )
            return self.interaction_version

    def set_planner_activity(
        self, activity: str, *, accepting_input: bool | None = None
    ) -> None:
        self.planner_activity = activity
        self._changed()

    def claim_next_pending_message(self) -> DashboardMessage | None:
        if (
            not self._pending
            or self.task_replacement_requested
            or self._interrupt_requested
        ):
            return None
        message = self._pending.popleft()
        message.status = "sending"
        return message

    def mark_message_sent(self, message_id: str) -> DashboardMessage:
        message = self._messages[message_id]
        message.status = "sent"
        return message

    def mark_message_failed(self, message_id: str, error: str) -> DashboardMessage:
        message = self._messages[message_id]
        message.status, message.error = "failed", error
        logger.error("Message was not sent: %s", error)
        return message

    def mark_message_unsent(self, message_id: str) -> DashboardMessage:
        message = self._messages[message_id]
        message.status = "unsent"
        return message

    def claim_interrupt_request(self) -> bool:
        requested = self._interrupt_requested
        self._interrupt_requested = False
        return requested

    def complete_interrupt(self, error: str | None = None) -> None:
        if error:
            logger.error("Interrupt failed; messages remain queued: %s", error)
        self._changed()

    def complete_task_replacement(self, error: str | None = None) -> None:
        if error:
            logger.error("Session stop failed: %s", error)
        self.seal_interaction()

    def seal_interaction(self) -> None:
        if self.planner_activity == "ended":
            return
        self.planner_activity = "ended"
        for message in self._messages.values():
            if message.status in {"pending", "sending"}:
                message.status = "unsent"
        self._input_queue.put(None)
        self._changed()


async def run_agent(
    *,
    prompt: str,
    toolkit: Toolkit,
    max_turns: int,
    artifacts: AgentArtifacts,
    recorder: Any,
    events: DashboardEventSink,
    create_session: Callable[..., Any],
    timeout_s: float,
    label: str,
    input_queue: queue.Queue[str | None] | None,
    interaction: DashboardInteractionPort | None,
    async_tools: bool = False,
    redact: Callable[[str], str] = str,
    tool_event: Callable[[str, dict[str, Any], ToolResult], dict[str, Any]]
    | None = None,
) -> tuple[str | None, str | None, bool | None]:
    """Own one agent session, optional input, artifacts, and MCP server.

    The factory receives the MCP URL, shared controller, and event callback.
    Without input, the controller is None and the session runs one turn.
    Sessions expose their terminal reason, diagnostics, and cleanup evidence.
    Toolkit cancellation always precedes backend interruption and shutdown.
    Returns the diagnostic, termination reason, and cleanup evidence. A failed
    cleanup is False. Provider errors alone leave that evidence unknown.
    """
    toolkit.set_tool_budget(max_turns)
    conditional_session = None
    if async_tools:
        from rpent.tools.conditional_session import ConditionalToolSession

        try:
            capture_state = toolkit.state
        except RuntimeError:
            capture_state = None
        conditional_session = ConditionalToolSession(
            toolkit, events, capture_state=capture_state
        )
    terminal = TerminalInteraction(input_queue) if input_queue is not None else None
    port = terminal if terminal is not None else interaction
    error: str | None = None
    stop_reason: str | None = None
    cleanup_complete: bool | None = None
    session = None
    reader = None
    session_task = None
    finish_waiter = None
    drain = None
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    with (
        artifacts.output_path.open("w") as output,
        artifacts.raw_stream_path.open("w") as raw,
    ):

        def emit_user(text: str | None = None) -> None:
            display = "[initial task instructions submitted]" if text is None else text
            output.write(f"\n[user] {display}\n")
            output.flush()
            events.emit(
                TranscriptEvent(
                    {"type": "initial_prompt"}
                    if text is None
                    else {"type": "user", "text": text}
                )
            )

        control = (
            PlannerInteractionControl(
                interaction=port,
                cancel_active_and_wait=(
                    conditional_session.cancel_active_and_wait
                    if conditional_session is not None
                    else toolkit.cancel_active_and_wait
                ),
                resume_calls=(
                    conditional_session.resume_calls
                    if conditional_session is not None
                    else toolkit.resume_calls
                ),
                emit_user=emit_user,
                emit_initial_user=emit_user,
                queue_until_complete=True,
            )
            if port is not None
            else None
        )

        def emit_event(event: dict[str, Any]) -> None:
            serialized = json.dumps(event, ensure_ascii=False, default=str)
            sanitized = redact(serialized)
            safe = json.loads(sanitized) if sanitized != serialized else event
            raw.write(sanitized + "\n")
            raw.flush()
            if rendered := recorder.observe(safe):
                output.write(rendered)
                output.flush()
                logger.info(rendered.rstrip())
            if recorder.finish_result is not None:
                finished.set()
                if control is not None:
                    control.end()

        def record_tool(name, args, result):
            if tool_event is not None:
                emit_event(tool_event(name, args, result))
            if verdict := finish_payload(name, result.data, is_error=result.is_error):
                recorder.finish_result = recorder.finish_result or verdict
            if recorder.finish_result is not None or (
                toolkit.tool_limit_reached
                and not (
                    conditional_session is not None
                    and conditional_session.awaiting_action_result
                )
            ):
                finished.set()
                if control is not None:
                    control.end()

        def observe_tool(name, args, result):
            loop.call_soon_threadsafe(record_tool, name, args, result)

        server_options = {"on_tool_result": observe_tool}
        if conditional_session is not None:
            server_options["conditional_session"] = conditional_session
        server = HttpMcpServer(toolkit, **server_options)
        try:
            url = await asyncio.to_thread(server.start)
            session = create_session(url, control, emit_event)
            if terminal is not None:
                reader = asyncio.create_task(terminal.read_input())
            if conditional_session is not None:
                from rpent.tools.conditional_session import BACKGROUND_INSTRUCTIONS

                prompt = f"{prompt}\n\n{BACKGROUND_INSTRUCTIONS}"
            session_task = asyncio.create_task(session.run(prompt))
            finish_waiter = asyncio.create_task(finished.wait())
            done, _ = await asyncio.wait(
                (session_task, finish_waiter),
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if session_task in done:
                await session_task
            if done and toolkit.tool_limit_reached:
                # An admitted parallel call can still be running at the limit.
                drain = asyncio.create_task(asyncio.to_thread(toolkit.wait_for_calls))
                done, _ = await asyncio.wait(
                    (drain,), timeout=max(0, deadline - loop.time())
                )
                if done:
                    await drain
            if not done:
                stop_reason = "timeout"
                error = f"{label} timed out after {timeout_s}s"
            elif recorder.finish_result is not None:
                stop_reason = "finish"
            elif toolkit.tool_limit_reached:
                stop_reason = "tool_limit"
            else:
                stop_reason = session.stop_reason
        except Exception as exc:
            stop_reason = "planner_error"
            error = redact(f"{type(exc).__name__}: {exc}")
        finally:
            failures = []
            try:
                if control is not None:
                    control.end()
            except Exception as exc:
                cleanup_complete = False
                failures.append(redact(f"Interaction cleanup failed: {exc}"))
            try:
                await cancel_and_wait(
                    conditional_session.cancel_active_and_wait
                    if conditional_session is not None
                    else toolkit.cancel_active_and_wait
                )
            except Exception as exc:
                cleanup_complete = False
                failures.append(redact(f"Toolkit cleanup failed: {exc}"))
            if conditional_session is not None:
                try:
                    await asyncio.to_thread(conditional_session.close)
                except Exception as exc:
                    cleanup_complete = False
                    failures.append(
                        redact(f"Conditional session cleanup failed: {exc}")
                    )
            close_error = None
            try:
                if session is not None:
                    await session.close()
            except Exception as exc:
                cleanup_complete = False
                close_error = redact(f"Session cleanup failed: {exc}")
            finally:
                tasks = [
                    task
                    for task in (session_task, finish_waiter, drain)
                    if task is not None
                ]
                cancel_requested = [task.cancel() for task in tasks]
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                if session is not None:
                    failures.extend(redact(entry) for entry in session.diagnostics)
                    if session.cleanup_complete is False:
                        cleanup_complete = False
                if close_error:
                    failures.append(close_error)
                for requested, outcome in zip(cancel_requested, outcomes, strict=True):
                    if isinstance(outcome, Exception):
                        if requested:
                            cleanup_complete = False
                        failures.append(redact(f"{type(outcome).__name__}: {outcome}"))
                try:
                    if (await asyncio.to_thread(server.stop)) is False:
                        cleanup_complete = False
                        failures.append("MCP server thread did not exit")
                except Exception as exc:
                    cleanup_complete = False
                    failures.append(redact(f"MCP cleanup failed: {exc}"))
                if reader is not None:
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader
                if failures:
                    stop_reason = "planner_error"
                    error = "; ".join(
                        dict.fromkeys(item for item in [error, *failures] if item)
                    )
        if error:
            output.write(f"\n[{artifacts.backend}] {error}\n")
            write_jsonl(raw, {"type": "error", "message": error})
    return error, stop_reason, cleanup_complete
