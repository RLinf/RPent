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

"""Codex SDK configuration, sessions, and event conversion.

RPent tools are exposed through the shared HTTP MCP server. The agent runtime
owns session cleanup, artifact bookkeeping, and queued interaction; this
adapter owns Codex SDK sessions and event conversion.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import openai_codex
from openai_codex.generated.v2_all import ReasoningEffort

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
    strip_mcp_prefix,
)
from rpent.planner.utils.agent_runtime import (
    AgentArtifacts,
    agent_environment,
    short_json,
)
from rpent.planner.utils.agent_session import run_agent
from rpent.planner.utils.http_mcp_server import HttpMcpServer
from rpent.planner.utils.sdk import get_field, int_field, json_object, jsonable, unwrap
from rpent.session.codex_capture import finalize_codex_capture
from rpent.tools.toolkit import SubagentToolkit, Toolkit
from rpent.utils.config import get_repo_root

PROVIDER_ID = "rpent_proxy"
PROVIDER_ENV_KEY = "RPENT_CODEX_PROVIDER_KEY"
_INTERRUPT_TIMEOUT_S = 15

# Sandbox applied to model-generated shell commands. ``full-access`` lets the
# planner reach the same services as its tools; ``read-only`` blocks shell
# network access, so an evaluation observes only tool-driven robot actions.
_SANDBOX_MODES = {
    "read-only": openai_codex.Sandbox.read_only,
    "workspace-write": openai_codex.Sandbox.workspace_write,
    "full-access": openai_codex.Sandbox.full_access,
}


# ---------------------------------------------------------------------------
# Public backend
# ---------------------------------------------------------------------------


class CodexPlanner(Planner):
    """Planner backed by the OpenAI Codex Python SDK."""

    def __init__(
        self,
        *,
        output_dir: str,
        dashboard_events: DashboardEventSink,
        repo_root: str | Path | None = None,
        timeout_s: int = 600,
        extra_dirs: list[str] | None = None,
        output_path: str | Path | None = None,
        model: str | None = None,
        reasoning_effort: str = "none",
        sandbox: str = "full-access",
        subagent_name: str | None = None,
        subagent_model: str | None = None,
    ):
        """Initialize the Codex SDK backend."""
        self._output_dir = str(output_dir)
        self._repo_root = str(repo_root) if repo_root else str(get_repo_root())
        self._timeout_s = timeout_s
        self._extra_dirs = extra_dirs or []
        self._output_path = Path(output_path) if output_path else None
        self._model = model or os.environ.get("CODEX_MODEL", None)
        self._subagent_name = subagent_name
        self._subagent_model = subagent_model or self._model
        self._base_url = os.environ.get("CODEX_BASE_URL", None)
        self._api_key = os.environ.get("CODEX_API_KEY", None)
        self._service_tier = os.environ.get("CODEX_SERVICE_TIER", None)
        self._dashboard_events = dashboard_events
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if sandbox not in _SANDBOX_MODES:
            raise ValueError(f"unsupported sandbox: {sandbox}")
        self._sandbox = sandbox
        self._thread_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": self._repo_root,
            "model": self._model,
            "sandbox": _SANDBOX_MODES[sandbox],
        }
        if self._service_tier:
            self._thread_options["service_tier"] = self._service_tier
        self._turn_options = {
            **self._thread_options,
            "effort": getattr(ReasoningEffort, reasoning_effort),
        }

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
        """Run one or more Codex SDK turns for the given prompt."""
        if input_queue is not None and dashboard_interaction is not None:
            raise ValueError(
                "input_queue and dashboard_interaction cannot be used together"
            )
        try:
            capture_state = toolkit.state
        except RuntimeError:
            capture_state = None
        trace_root = (
            capture_state.trajectory_dir / "codex" / uuid4().hex
            if capture_state is not None and capture_state.get_task() is not None
            else None
        )
        prompt = f"{system_prompt}\n\n{user_message}" if system_prompt else user_message
        result = None
        try:
            result = asyncio.run(
                self._solve(
                    prompt=prompt,
                    toolkit=toolkit,
                    max_turns=max_turns,
                    interaction=dashboard_interaction,
                    input_queue=input_queue,
                    trace_root=trace_root,
                )
            )
            return result
        finally:
            toolkit.set_tool_budget(None)
            if trace_root is not None:
                capture_stats = finalize_codex_capture(capture_state, trace_root)
                if result is not None:
                    result.stats["codex_trace"] = {
                        "sdk_version": openai_codex.__version__,
                        **capture_stats,
                    }

    async def _solve(
        self,
        *,
        prompt: str,
        toolkit: Toolkit,
        max_turns: int,
        interaction: DashboardInteractionPort | None,
        input_queue: queue.Queue[str | None] | None,
        trace_root: Path | None = None,
    ) -> PlannerResult:
        """Run one SDK session, optionally accepting queued follow-up input."""
        artifacts = AgentArtifacts("codex_sdk", self._output_path)
        recorder = _Recorder(dashboard_events=self._dashboard_events)

        subagent = None
        if self._subagent_name is not None:
            from rpent.planner.subagents import build_codex_subagent

            subagent = build_codex_subagent(
                self._subagent_name, toolkit=toolkit, model=self._subagent_model
            )

        with contextlib.ExitStack() as session_resources:
            subagent_url = None
            if subagent is not None:
                subagent_toolkit = SubagentToolkit(toolkit)
                session_resources.callback(subagent_toolkit.close)
                server = HttpMcpServer(
                    subagent_toolkit,
                    allowed_tools=subagent.tools,
                    charge_tool_budget=False,
                )

                def close_subagent_bridge() -> None:
                    try:
                        subagent_toolkit.close()
                    finally:
                        server.stop()

                session_resources.callback(close_subagent_bridge)
                startup = asyncio.create_task(asyncio.to_thread(server.start))
                await _wait_for_cleanup(startup)
                subagent_url = startup.result()

            def create_session(url, control, emit):
                overrides = (
                    session_resources.enter_context(
                        subagent.register(
                            artifacts.output_path,
                            subagent_url,
                            model_provider=PROVIDER_ID if self._base_url else None,
                        )
                    )
                    if subagent is not None
                    else ()
                )
                return _CodexSession(
                    config=self._build_config(
                        url, trace_root=trace_root, agent_overrides=overrides
                    ),
                    thread_options=self._thread_options,
                    turn_options=self._turn_options,
                    recorder=recorder,
                    emit_event=lambda event: emit(_message_to_json(event)),
                    control=control,
                )

            error, stop_reason, cleanup_complete = await run_agent(
                prompt=prompt,
                toolkit=toolkit,
                max_turns=max_turns,
                artifacts=artifacts,
                recorder=recorder,
                events=self._dashboard_events,
                create_session=create_session,
                timeout_s=self._timeout_s,
                label="Codex SDK",
                input_queue=input_queue,
                interaction=interaction,
            )
        last_message_path = artifacts.sidecar(".last")
        if recorder.final_response is not None:
            last_message_path.write_text(recorder.final_response)
        return artifacts.result(
            finish_result=recorder.finish_result,
            final_response=recorder.final_response,
            stats={**recorder.stats(), "turns_used": toolkit.tool_calls_used},
            stop_reason=stop_reason,
            error=error,
            cleanup_complete=cleanup_complete,
            last_message_path=last_message_path,
        )

    # -- config builder ----------------------------------------------------

    def _build_config(
        self,
        mcp_url: str,
        *,
        trace_root: Path | None = None,
        agent_overrides: tuple[str, ...] = (),
    ) -> Any:
        return build_codex_config(
            mcp_url=mcp_url,
            base_url=self._base_url,
            api_key=self._api_key,
            cwd=self._repo_root,
            sandbox=self._sandbox,
            trace_root=trace_root,
            agent_overrides=agent_overrides,
        )


class _CodexSession:
    """Own one Codex thread and its current interruptible turn."""

    def __init__(
        self,
        *,
        config: Any,
        thread_options: dict[str, Any],
        turn_options: dict[str, Any],
        recorder: "_Recorder",
        emit_event,
        control: PlannerInteractionControl | None,
    ) -> None:
        self._config = config
        self._thread_options = thread_options
        self._turn_options = turn_options
        self._recorder = recorder
        self._emit_event = emit_event
        self._control = control
        self._codex: Any | None = None
        self._thread: Any | None = None
        self._turn: Any | None = None
        self._turn_done: asyncio.Event | None = None
        self._turn_task: asyncio.Task[Any] | None = None
        self._closing = False
        self.diagnostics: list[str] = []
        self.cleanup_complete: bool | None = None
        self.stop_reason: str | None = None
        self._interrupt_response: asyncio.Future[Exception | None] | None = None

    @property
    def error(self) -> str | None:
        return "; ".join(self.diagnostics) or None

    def _record_error(self, message: str) -> None:
        if message and message not in self.diagnostics:
            self.diagnostics.append(message)

    async def run(self, prompt: str) -> None:
        self._codex = openai_codex.AsyncCodex(self._config)
        self._thread = await self._codex.thread_start(**self._thread_options)
        self._recorder.main_thread_id = getattr(self._thread, "id", None)
        await self._submit_text(prompt)
        if self._control is None:
            await asyncio.shield(self._turn_task)
        else:
            await self._control.start()
            await self._control.run(self)

    async def submit(self, message: DashboardMessage) -> int:
        """Start a queued turn in the same conversation."""
        return await self._submit_text(message.text)

    async def _submit_text(self, text: str) -> int:
        if self._closing or self._thread is None:
            raise RuntimeError("Codex conversation is closed")
        if self._turn is not None:
            raise RuntimeError("Cannot submit while a Codex turn is active")
        self._turn = await self._thread.turn(text, **self._turn_options)
        self._interrupt_response = None
        self.stop_reason = None
        self._turn_done = asyncio.Event()
        self._turn_task = asyncio.create_task(
            self._consume_turn(self._turn, self._turn_done)
        )
        return 1

    async def interrupt(self) -> int:
        turn = self._turn
        done = self._turn_done
        if turn is None or done is None:
            return 0
        await self._request_interrupt(turn)
        try:
            await asyncio.wait_for(done.wait(), timeout=_INTERRUPT_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise RuntimeError("Codex did not finish the interrupted turn") from None
        # ``_consume_turn`` reports the matching completed turn boundary.
        return 0

    async def _request_interrupt(self, turn: Any) -> None:
        response = self._interrupt_response
        if response is None:
            # The caller owns the RPC. Other waiters share only its outcome.
            response = self._interrupt_response = (
                asyncio.get_running_loop().create_future()
            )
            try:
                await asyncio.wait_for(turn.interrupt(), timeout=_INTERRUPT_TIMEOUT_S)
            except asyncio.CancelledError:
                response.set_result(RuntimeError("Codex interrupt request cancelled"))
                if self._interrupt_response is response:
                    self._interrupt_response = None
                raise
            except Exception as exc:
                response.set_result(exc)
            else:
                response.set_result(None)
        error = await asyncio.shield(response)
        if error is not None and not (
            isinstance(error, openai_codex.JsonRpcError)
            and error.message == "no active turn to interrupt"
        ):
            if self._interrupt_response is response:
                self._interrupt_response = None
            raise error

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        turn = self._turn
        done = self._turn_done
        if turn is not None and done is not None:
            try:
                await self._request_interrupt(turn)
            except Exception as exc:
                self.cleanup_complete = False
                self._record_error(
                    f"Codex interrupt failed: {str(exc) or type(exc).__name__}"
                )
            try:
                await asyncio.wait_for(done.wait(), timeout=_INTERRUPT_TIMEOUT_S)
            except asyncio.TimeoutError:
                if self._turn_task is not None:
                    self._turn_task.cancel()
                self.cleanup_complete = False
                self._record_error("Codex did not finish the interrupted turn")
        elif self._interrupt_response is not None:
            # A natural terminal can precede the caller's bounded RPC response.
            await asyncio.shield(self._interrupt_response)
        if self._turn_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._turn_task
        if self._codex is not None:
            await self._codex.close()

    async def _consume_turn(self, turn: Any, done: asyncio.Event) -> None:
        try:
            async for event in turn.stream():
                self._emit_event(event)
                if self._recorder.error:
                    self._record_error(self._recorder.error)
                method = str(get_field(event, "method", ""))
                payload = get_field(event, "payload")

                if method != "turn/completed":
                    continue
                terminal = get_field(payload, "turn")
                status = _status(terminal)
                detail = get_field(terminal, "error")
                expected_interrupt = False
                response = self._interrupt_response
                if status == "interrupted" and response is not None:
                    # The terminal notification can arrive before the RPC response.
                    # Only an acknowledged local request explains this interruption.
                    error = await asyncio.shield(response)
                    expected_interrupt = error is None
                if detail:
                    message = str(get_field(detail, "message", detail))
                    if expected_interrupt:
                        self._recorder.interruption_diagnostics.append(message)
                    else:
                        self._record_error(message)
                if status == "failed" and not self.diagnostics:
                    self._record_error("Codex turn failed")
                self.stop_reason = status or None
                self._turn = None
                self._turn_done = None
                done.set()
                if self._closing:
                    return
                if self._control is None:
                    return
                if self.error is not None or self._recorder.finish_result is not None:
                    self._control.end()
                else:
                    await self._control.complete(self)
                return
            raise RuntimeError("Codex turn stream ended without turn/completed")
        except Exception as exc:
            self._turn = None
            self._turn_done = None
            done.set()
            self._record_error(f"{type(exc).__name__}: {exc}")
            if not self._closing and self._control is not None:
                self._control.end()


# ---------------------------------------------------------------------------
# Observation layer
# ---------------------------------------------------------------------------


@dataclass
class _Recorder:
    """Pure adapter: consume Codex SDK events, emit text + accumulate stats."""

    dashboard_events: DashboardEventSink
    turns: int = 0
    _seen_usage: set[tuple[int, ...]] = field(default_factory=set)
    tool_calls: int = 0
    usage_observed: bool = False
    usage: dict[str, int] = field(
        default_factory=lambda: {
            "total_input_tokens": 0,
            "total_cached_input_tokens": 0,
            "total_output_tokens": 0,
            "total_reasoning_output_tokens": 0,
        }
    )
    final_response: str | None = None
    finish_result: dict[str, Any] | None = None
    error: str | None = None
    main_thread_id: str | None = None
    interruption_diagnostics: list[str] = field(default_factory=list)

    def stats(self) -> dict[str, object]:
        """Return counters with the zeroed ``usage`` distinguishable from None.

        ``usage_observed`` tells consumers whether the SDK reported any token
        totals. Without it, the zeroed ``usage`` values mean "unknown".
        """
        stats: dict[str, object] = {
            "tool_calls": self.tool_calls,
            "usage_observed": self.usage_observed,
            **self.usage,
        }
        if self.interruption_diagnostics:
            stats["interruption_diagnostics"] = self.interruption_diagnostics
        return stats

    def observe(self, event: Any) -> str:
        method = str(get_field(event, "method", ""))
        payload = get_field(event, "payload")

        if method in {"thread/started", "turn/started"}:
            return f"[codex-system] {method}\n"
        if method == "item/completed":
            return self._render_item(get_field(payload, "item"))
        if method == "thread/tokenUsage/updated":
            thread_id = get_field(payload, "thread_id") or get_field(
                payload, "threadId"
            )
            if self.main_thread_id and thread_id and thread_id != self.main_thread_id:
                return ""
            if self._set_usage(get_field(payload, "token_usage")):
                return f"\n[agent] === model response {self.turns} ===\n"
            return ""
        if method == "turn/completed":
            return self._render_turn_completed(get_field(payload, "turn"))
        if "requestApproval" in method:
            return f"[codex-approval] {method}\n"
        if method in {"error", "fatal"}:
            detail = short_json(jsonable(payload), limit=500)
            retrying = bool(get_field(payload, "will_retry", False))
            if not retrying:
                self.error = detail
            label = (
                "Model connection retrying" if retrying else "Model connection failed"
            )
            self.dashboard_events.emit(
                TranscriptEvent({"type": "text", "text": f"[{label}] {detail}"})
            )
            return f"[codex-error] {detail}\n"
        return ""

    # -- per-item handlers -------------------------------------------------

    def _render_item(self, item: Any) -> str:
        item = unwrap(item)
        item_type = str(get_field(item, "type", ""))

        if item_type == "userMessage":
            text = _extract_text(get_field(item, "content"))
            return f"\n[codex][user] {text}\n" if text else ""

        if item_type in {"hookPrompt", "plan"}:
            return ""

        if item_type == "agentMessage":
            text = str(get_field(item, "text", "")).strip()
            if not text:
                return ""
            self.final_response = text
            self.dashboard_events.emit(TranscriptEvent({"type": "text", "text": text}))
            return f"\n[codex] {text}\n"

        if item_type == "reasoning":
            text = _extract_text(
                get_field(item, "summary") or get_field(item, "content")
            )
            if text:
                self.dashboard_events.emit(
                    TranscriptEvent({"type": "thinking", "text": text})
                )
            return f"[codex-reasoning] {text}\n" if text else ""

        if item_type == "collabAgentToolCall":
            return self._render_collab_agent(item)
        if item_type == "subAgentActivity":
            return self._render_subagent_activity(item)

        if _is_tool_item(item):
            self.tool_calls += 1
            if item_type in {"mcpToolCall", "dynamicToolCall"}:
                name = strip_mcp_prefix(str(get_field(item, "tool", item_type)))
                self._maybe_capture_finish(name, item)
            elif item_type == "commandExecution":
                name = str(get_field(item, "command", item_type))
            else:
                name = "fileChange"
            payload = _summarise_item(item)
            data = jsonable(item)
            args = data.get("arguments", {}) if isinstance(data, dict) else {}
            self.dashboard_events.emit(
                TranscriptEvent({"type": "tool_call", "tool": name, "args": args})
            )
            self.dashboard_events.emit(
                TranscriptEvent(
                    {
                        "type": "tool_result",
                        "tool": name,
                        "result": payload,
                    }
                )
            )
            return f"[tool<-] {name}: {json.dumps(payload, ensure_ascii=False)}\n"

        return ""

    def _render_collab_agent(self, item: Any) -> str:
        self.tool_calls += 1
        tool = _enum_value(get_field(item, "tool", "collab"))
        name = f"agent:{tool}"
        payload = _collab_summary(item)
        args: dict[str, Any] = {"tool": tool}
        agents = get_field(item, "receiverThreadIds") or get_field(
            item, "receiver_thread_ids"
        )
        if agents:
            args["agents"] = list(agents)
        self.dashboard_events.emit(
            TranscriptEvent({"type": "tool_call", "tool": name, "args": args})
        )
        self.dashboard_events.emit(
            TranscriptEvent({"type": "tool_result", "tool": name, "result": payload})
        )
        return f"[tool<-] {name}: {json.dumps(payload, ensure_ascii=False)}\n"

    def _render_subagent_activity(self, item: Any) -> str:
        kind = _enum_value(get_field(item, "kind", ""))
        agent_path = get_field(item, "agentPath") or get_field(item, "agent_path") or ""
        text = f"[subagent] {kind}: {agent_path}"
        self.dashboard_events.emit(TranscriptEvent({"type": "text", "text": text}))
        return text + "\n"

    def _render_turn_completed(self, turn: Any) -> str:
        status = str(
            get_field(get_field(turn, "status"), "value", get_field(turn, "status", ""))
        )
        duration_ms = get_field(turn, "duration_ms")

        parts = ["[codex-result]", status]
        if duration_ms is not None:
            parts.append(f"duration={float(duration_ms) / 1000:.1f}s")
        usage_line = (
            f"\n[usage] in={self.usage['total_input_tokens']} "
            f"cached={self.usage['total_cached_input_tokens']} "
            f"out={self.usage['total_output_tokens']} "
            f"reasoning={self.usage['total_reasoning_output_tokens']} "
            f"tool_calls={self.tool_calls}"
        )
        return " ".join(p for p in parts if p) + usage_line + "\n"

    # -- helpers -----------------------------------------------------------

    def _set_usage(self, usage: Any) -> bool:
        """Count completed model responses, including reasoning/tool-only ones.

        The SDK updates cumulative token usage after each model response. Text
        and tool items within that response do not consume additional turns.
        Repeated notifications (including context-window-only updates) do not
        count again or overwrite newer usage totals.
        """
        if usage is None:
            return False
        total = get_field(usage, "total", usage)
        updated = {
            "total_input_tokens": int_field(total, "input_tokens"),
            "total_cached_input_tokens": int_field(total, "cached_input_tokens"),
            "total_output_tokens": int_field(total, "output_tokens"),
            "total_reasoning_output_tokens": int_field(
                total, "reasoning_output_tokens"
            ),
        }
        key = tuple(updated.values())
        if not any(key) or key in self._seen_usage:
            return False
        self._seen_usage.add(key)
        self.usage = updated
        self.usage_observed = True
        self.turns += 1
        self.dashboard_events.emit(
            UsageEvent(
                inp=self.usage["total_input_tokens"],
                out=self.usage["total_output_tokens"],
                tool_calls=self.tool_calls,
            )
        )
        return True

    def _maybe_capture_finish(self, name: str, item: Any) -> None:
        if self.finish_result is not None:
            return
        if name.lower() != "finish":
            return
        status = _status(item)
        if status and status != "completed":
            return
        if get_field(item, "error") not in (None, ""):
            return
        data = jsonable(item)
        if not isinstance(data, dict):
            return
        result = data.get("result")
        if isinstance(result, dict) and ("isError" in result or "content" in result):
            if result.get("isError") is True:
                return
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "text":
                        continue
                    payload = json_object(block.get("text"))
                    if isinstance(payload, dict) and payload.get("_finish") is True:
                        self.finish_result = dict(payload)
                        return
            return
        payload = json_object(result)
        if isinstance(result, dict) or payload is not None:
            if payload is not None and payload.get("_finish") is True:
                self.finish_result = dict(payload)
            return
        args = json_object(data.get("arguments"))
        if isinstance(args, dict):
            self.finish_result = {"_finish": True, **args}


# ---------------------------------------------------------------------------
# Codex config overrides
# ---------------------------------------------------------------------------


class CodexSubAgent(ABC):
    """Define and register a native Codex role for one session."""

    name: str
    description: str
    tools: tuple[str, ...]

    @abstractmethod
    def render_config(self, mcp_url: str, *, model_provider: str | None = None) -> str:
        """Return the role's TOML configuration for this session."""

    @contextlib.contextmanager
    def register(
        self, output_path: Path, mcp_url: str, *, model_provider: str | None = None
    ) -> Iterator[tuple[str, ...]]:
        """Keep a private role file until the enclosing SDK session has closed."""
        role_path = output_path.with_name(
            f"{output_path.stem}.{self.name}.toml"
        ).resolve()
        try:
            role_path.write_text(
                self.render_config(mcp_url, model_provider=model_provider),
                encoding="utf-8",
            )
            role_path.chmod(0o600)
            yield (
                f"agents.{self.name}.description={json.dumps(self.description)}",
                f"agents.{self.name}.config_file={json.dumps(str(role_path))}",
                "features.multi_agent=true",
            )
        finally:
            role_path.unlink(missing_ok=True)


def build_codex_config(
    *,
    mcp_url: str | None,
    base_url: str | None,
    api_key: str | None,
    cwd: str,
    sandbox: str = "full-access",
    trace_root: Path | None = None,
    agent_overrides: tuple[str, ...] = (),
) -> Any:
    """Build the Codex child config with optional native rollout tracing.

    Args:
        mcp_url: URL of the in-process RPent MCP server, or ``None`` to attach
            no MCP server at all (used by the connectivity probe).
        base_url: Custom Responses-compatible endpoint, or ``None``.
        api_key: Key exported to the child as ``RPENT_CODEX_PROVIDER_KEY``.
        cwd: Working directory handed to the Codex child process.
        sandbox: Sandbox mode name; restricted modes need the MCP approval
            override to reach RPent tools under ``deny_all``.
        trace_root: Directory where Codex writes native rollout traces. If ``None``,
            the child inherits the parent's ``CODEX_ROLLOUT_TRACE_ROOT`` setting.
        agent_overrides: Optional settings registering this session's subagent role.

    Returns:
        The ``openai_codex.CodexConfig`` to open a session with.
    """
    env = agent_environment()
    if api_key:
        env[PROVIDER_ENV_KEY] = api_key
    if trace_root is not None:
        env["CODEX_ROLLOUT_TRACE_ROOT"] = str(trace_root.resolve())
    config_overrides = _codex_mcp_config_overrides(
        mcp_url=mcp_url, base_url=base_url, sandbox=sandbox
    )
    config_overrides.extend(agent_overrides)
    # Project development instructions and skills are excluded from planner context.
    config_overrides.append("project_doc_max_bytes=0")
    disabled_skills = [
        f"{{ path = {json.dumps(str(path.resolve()), ensure_ascii=False)}, enabled = false }}"
        for path in sorted((Path(cwd) / ".agents" / "skills").glob("*/SKILL.md"))
        if path.is_file()
    ]
    if disabled_skills:
        config_overrides.append(f"skills.config=[{', '.join(disabled_skills)}]")
    kwargs: dict[str, Any] = {
        "config_overrides": tuple(config_overrides),
        "cwd": cwd,
        "env": env,
        # use True to support (namespace tools,
        # web_search, image_generation).
        "experimental_api": True,
    }
    if codex_bin := os.environ.get("CODEX_BIN"):
        kwargs["codex_bin"] = codex_bin
    return openai_codex.CodexConfig(**kwargs)


def run_probe_turn(
    config: Any,
    *,
    prompt: str,
    model: str | None,
    timeout_s: int,
    image_bytes: bytes | None = None,
    output_schema: dict[str, Any] | None = None,
) -> str:
    """Run one tool-free Codex turn and return its final assistant text.

    Connectivity checks and visual grounding use the same asynchronous SDK as
    task sessions. The synchronous boundary is retained for existing callers.
    SDK exceptions propagate unchanged so checks can classify them. The async
    session raises ``TimeoutError`` when the turn exceeds ``timeout_s``.

    Args:
        image_bytes: Optional PNG image supplied to a visual point selector.
        output_schema: Optional structured-output schema for the final response.
        config: Config from :func:`build_probe_config`.
        prompt: The probe prompt to send.
        model: Model id, or ``None`` to use the Codex-configured default.
        timeout_s: Wall-clock cap for the turn.

    Returns:
        The turn's final response text, empty if the model produced none.

    Raises:
        RuntimeError: If the turn reported ``failed`` or produced no result.
    """
    options: dict[str, Any] = {
        "approval_mode": openai_codex.ApprovalMode.deny_all,
        "sandbox": openai_codex.Sandbox.read_only,
    }
    if model:
        options["model"] = model
    if service_tier := os.environ.get("CODEX_SERVICE_TIER", None):
        options["service_tier"] = service_tier

    turn_input = prompt
    turn_options = dict(options)
    if image_bytes is not None:
        import base64

        turn_input = [
            openai_codex.TextInput(prompt),
            openai_codex.ImageInput(
                "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
            ),
        ]
    if output_schema is not None:
        turn_options["output_schema"] = output_schema

    async def run():
        codex = openai_codex.AsyncCodex(config=config)
        turn = None

        async def request():
            nonlocal turn
            thread = await codex.thread_start(**options)
            turn = await thread.turn(turn_input, **turn_options)
            return await turn.run()

        try:
            return await asyncio.wait_for(request(), timeout=timeout_s)
        except asyncio.TimeoutError:
            if turn is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(turn.interrupt(), timeout=5)
            raise TimeoutError(
                f"the Codex SDK did not finish within {timeout_s}s."
            ) from None
        finally:
            await codex.close()

    result = asyncio.run(run())
    if result is None:
        raise RuntimeError("the Codex SDK returned no turn result")

    status = str(get_field(result, "status", "") or "")
    if status == "failed":
        error = get_field(result, "error")
        raise RuntimeError(f"Codex turn failed: {get_field(error, 'message', error)}")
    return str(get_field(result, "final_response", "") or "")


def build_probe_config(base_url: str | None = None) -> Any:
    """Build a Codex config for the connectivity probe.

    Identical to the planner's config except that no MCP server is attached,
    so the probe starts no in-process HTTP server and exposes no tools.

    Args:
        base_url: Endpoint override; falls back to ``CODEX_BASE_URL``.

    Returns:
        The ``openai_codex.CodexConfig`` for a tool-free probe session.
    """
    return build_codex_config(
        mcp_url=None,
        base_url=base_url or os.environ.get("CODEX_BASE_URL", None),
        api_key=os.environ.get("CODEX_API_KEY", None),
        cwd=str(get_repo_root()),
    )


def _codex_mcp_config_overrides(
    *,
    mcp_url: str | None,
    base_url: str | None,
    sandbox: str = "full-access",
) -> list[str]:
    config: list[tuple[str, Any]] = []
    if mcp_url:
        config.append(("mcp_servers.rpent.url", mcp_url))
        # A restricted sandbox asks for approval before every MCP call, and
        # RPent's policy denies all prompts. The server is the planner's own
        # tool boundary, so approve its tools explicitly. This does not grant
        # shell permissions.
        if sandbox != "full-access":
            config.append(("mcp_servers.rpent.default_tools_approval_mode", "approve"))
    if base_url:
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = normalized + "/v1"
        config.extend(
            [
                ("model_provider", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.name", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.base_url", normalized),
                (f"model_providers.{PROVIDER_ID}.wire_api", "responses"),
                (f"model_providers.{PROVIDER_ID}.env_key", PROVIDER_ENV_KEY),
            ]
        )
    model_context_window = os.environ.get("CODEX_MODEL_CONTEXT_WINDOW", None)
    if model_context_window is not None:
        config.append(("model_context_window", int(model_context_window)))
    auto_compact_token_limit = os.environ.get("CODEX_AUTO_COMPACT_TOKEN_LIMIT", None)
    if auto_compact_token_limit is not None:
        config.append(("model_auto_compact_token_limit", int(auto_compact_token_limit)))
    return [f"{key}={json.dumps(value)}" for key, value in config]


# ---------------------------------------------------------------------------
# SDK utilities
# ---------------------------------------------------------------------------


def _message_to_json(message: Any) -> dict[str, Any]:
    return {
        "method": get_field(message, "method", ""),
        "payload": jsonable(get_field(message, "payload")),
    }


def _is_tool_item(item: Any) -> bool:
    return str(get_field(unwrap(item), "type", "")) in {
        "mcpToolCall",
        "dynamicToolCall",
        "commandExecution",
        "fileChange",
    }


def _enum_value(value: Any) -> str:
    """Return the wire value of an enum-like SDK field."""
    return str(getattr(value, "value", value))


def _status(item: Any) -> str:
    return _enum_value(get_field(item, "status", ""))


def _collab_summary(item: Any) -> dict[str, Any]:
    """Summarise one subagent tool call without its full prompt."""
    summary: dict[str, Any] = {"tool": _enum_value(get_field(item, "tool", ""))}
    status = _status(item)
    if status:
        summary["status"] = status
    agents = get_field(item, "receiverThreadIds") or get_field(
        item, "receiver_thread_ids"
    )
    if agents:
        summary["agents"] = list(agents)
    if prompt := get_field(item, "prompt"):
        summary["prompt_size"] = len(str(prompt))
    if model := get_field(item, "model"):
        summary["model"] = model
    return summary


def _summarise_item(item: Any) -> dict[str, Any]:
    data = jsonable(item)
    if not isinstance(data, dict):
        return {"size": _payload_size(data)}

    summary: dict[str, Any] = {}
    for key in ("path", "file_path", "filename", "status", "state", "exit_code"):
        value = data.get(key)
        if value not in (None, ""):
            summary[key] = value
    if command := (data.get("command") or data.get("cmd")):
        command_text = str(command)
        if len(command_text) > 200:
            command_text = command_text[:200] + f"...(+{len(command_text) - 200})"
        summary["command"] = command_text
    for key in ("content", "text", "output", "stdout", "stderr", "result"):
        if key in data and data[key] not in (None, ""):
            summary[f"{key}_size"] = _payload_size(data[key])

    if not summary:
        summary["keys"] = sorted(
            key for key in data if key not in {"content", "text", "output"}
        )
    return summary


def _extract_text(value: Any) -> str:
    value = unwrap(value)
    if isinstance(value, str):
        text = value.strip()
        if "data:image" in text or (
            "base64" in text and ("image" in text or "iVBOR" in text)
        ):
            return "<image omitted>"
        return text
    if isinstance(value, list):
        parts = [_extract_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return ""


def _payload_size(value: Any) -> int:
    return len(str(value or ""))
