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
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import openai_codex
from openai_codex.generated.v2_all import ReasoningEffort

if TYPE_CHECKING:
    from rpent.planner.context.skim.config import SkimConfig
    from rpent.planner.context.skim.runtime import SkimProcess

from rpent.dashboard.events import (
    DashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort, DashboardMessage
from rpent.dashboard.planner_control import PlannerInteractionControl
from rpent.planner._codex_shared import (
    PROVIDER_ENV_KEY as PROVIDER_ENV_KEY,
)
from rpent.planner._codex_shared import (
    PROVIDER_ID as PROVIDER_ID,
)
from rpent.planner._codex_shared import (
    _codex_mcp_config_overrides as _codex_mcp_config_overrides,
)
from rpent.planner._codex_shared import (
    _resolve_sandbox,
)
from rpent.planner._codex_shared import (
    build_codex_config as build_codex_config,
)
from rpent.planner.base import (
    REASONING_EFFORTS,
    Planner,
    PlannerCancellation,
    PlannerResult,
    run_planner_loop,
    strip_mcp_prefix,
)
from rpent.planner.utils.agent_runtime import (
    AgentArtifacts,
    short_json,
)
from rpent.planner.utils.agent_session import run_agent
from rpent.planner.utils.sdk import (
    get_field,
    int_field,
    json_object,
    jsonable,
    status_field,
    unwrap,
)
from rpent.prompt.evaluate import CODEX_MCP_OUTPUT
from rpent.session.codex_capture import finalize_codex_capture
from rpent.tools.base import FINISH_TOOLS, finish_payload
from rpent.tools.toolkit import Toolkit
from rpent.utils.config import get_repo_root

_INTERRUPT_TIMEOUT_S = 15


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
        skim: SkimConfig | None = None,
        skim_robot: str | None = None,
    ):
        """Initialize the Codex SDK backend."""
        self._output_dir = str(output_dir)
        self._repo_root = str(repo_root) if repo_root else str(get_repo_root())
        self._timeout_s = timeout_s
        self._extra_dirs = extra_dirs or []
        self._output_path = Path(output_path) if output_path else None
        self._model = model or os.environ.get("CODEX_MODEL", None)
        self._base_url = os.environ.get("CODEX_BASE_URL", None)
        self._api_key = os.environ.get("CODEX_API_KEY", None)
        if skim is not None and not skim.selects_history:
            skim = skim_robot = None
        if (skim is None) != (skim_robot is None):
            raise ValueError(
                "Skim requires both settings and a robot observation adapter"
            )
        if skim is not None and (self._base_url or self._api_key):
            raise ValueError(
                "Skim requires Codex account login; unset CODEX_BASE_URL and CODEX_API_KEY"
            )
        self._skim = skim
        self._skim_robot = skim_robot
        self._service_tier = os.environ.get("CODEX_SERVICE_TIER", None)
        self._dashboard_events = dashboard_events
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        resolved_sandbox = _resolve_sandbox(sandbox)
        self._sandbox = sandbox
        self._thread_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": self._repo_root,
            "model": self._model,
            "sandbox": resolved_sandbox,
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
        cancellation: PlannerCancellation | None = None,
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
        if self._skim is not None and CODEX_MCP_OUTPUT not in (system_prompt or ""):
            prompt = f"{CODEX_MCP_OUTPUT}\n\n{prompt}"
        result = None
        try:
            result = run_planner_loop(
                self._solve(
                    prompt=prompt,
                    toolkit=toolkit,
                    max_turns=max_turns,
                    interaction=dashboard_interaction,
                    input_queue=input_queue,
                    trace_root=trace_root,
                ),
                cancellation,
            )
            return result
        finally:
            toolkit.set_tool_budget(None)
            if trace_root is not None:
                resolver = None
                if self._skim is not None:
                    from rpent.planner.context.skim.capture import ForwardedRequests

                    resolver = ForwardedRequests(trace_root / "skim").resolve
                capture_stats = finalize_codex_capture(
                    capture_state, trace_root, request_resolver=resolver
                )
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

        skim_process = None

        def create_session(url, control, emit):
            nonlocal skim_process
            options = {
                "thread_options": self._thread_options,
                "turn_options": self._turn_options,
                "recorder": recorder,
                "emit_event": lambda event: emit(_message_to_json(event)),
                "control": control,
            }
            if self._skim is None:
                return _CodexSession(
                    config=self._build_config(url, trace_root=trace_root), **options
                )
            from rpent.planner.context.skim.runtime import SkimProcess

            assert self._skim_robot is not None
            skim_process = SkimProcess(
                self._skim,
                self._skim_robot,
                toolkit=toolkit,
                log_path=artifacts.sidecar(".skim.log"),
                capture_dir=trace_root / "skim" if trace_root is not None else None,
            )
            return _SkimCodexSession(
                proxy=skim_process,
                config_factory=lambda endpoint: self._build_config(
                    url, trace_root=trace_root, account_proxy_url=endpoint
                ),
                **options,
            )

        def observe_result(result):
            if skim_process is not None:
                skim_process.observe_result(result)

        error, stop_reason, cleanup_complete = await run_agent(
            on_result=observe_result if self._skim is not None else None,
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
            stats={
                **recorder.stats(),
                "turns_used": toolkit.tool_calls_used,
                **({"skim": skim_process.stats} if skim_process is not None else {}),
            },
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
        account_proxy_url: str | None = None,
    ) -> Any:
        return build_codex_config(
            mcp_url=mcp_url,
            base_url=self._base_url,
            api_key=self._api_key,
            cwd=self._repo_root,
            sandbox=self._sandbox,
            trace_root=trace_root,
            account_proxy_url=account_proxy_url,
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

    _cancel_on_replacement = False

    async def run(self, prompt: str) -> None:
        self._codex = openai_codex.AsyncCodex(self._config)
        self._thread = await self._codex.thread_start(**self._thread_options)
        if (
            self._cancel_on_replacement
            and self._control is not None
            and self._control.replacement_requested
        ):
            await self._control.run(self)
            return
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
                status = status_field(terminal)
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


class _SkimCodexSession(_CodexSession):
    """Keep the owned proxy available until the Codex SDK has closed."""

    _cancel_on_replacement = True

    def __init__(
        self,
        *,
        proxy: SkimProcess,
        config_factory: Callable[[str], Any],
        **options: Any,
    ) -> None:
        super().__init__(config=None, **options)
        self._proxy = proxy
        self._config_factory = config_factory

    async def run(self, prompt: str) -> None:
        control = self._control
        endpoint = await self._proxy.start(
            cancelled=(lambda: control.replacement_requested)
            if control is not None
            else None
        )
        if control is not None and control.replacement_requested:
            await control.run(self)
            return
        if self._closing or endpoint is None:
            return
        self._config = self._config_factory(endpoint)
        await super().run(prompt)

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            await self._proxy.stop()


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
        name = name.lower()
        if name not in FINISH_TOOLS:
            return
        status = status_field(item)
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
                    if isinstance(payload, dict) and (
                        verdict := finish_payload(name, payload)
                    ):
                        self.finish_result = verdict
                        return
            return
        payload = json_object(result)
        if isinstance(result, dict) or payload is not None:
            if payload is not None:
                self.finish_result = finish_payload(name, payload)
            return
        args = json_object(data.get("arguments"))
        if name == "finish" and isinstance(args, dict):
            self.finish_result = {"_finish": True, **args}


# ---------------------------------------------------------------------------
# Connectivity probe
# ---------------------------------------------------------------------------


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
