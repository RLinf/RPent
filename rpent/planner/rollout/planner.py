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

"""Programmatic and online RL rollout planner over OpenAI Chat Completions.

Runs a streaming multi-turn tool-calling loop directly against any
OpenAI-compatible client (such as ``AsyncOpenAI`` pointed at vLLM, SGLang,
OpenAI, or an RL trainer's ``SessionServer``) without depending on
``pydantic-ai``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from rpent.planner.base import PlannerResult, execute_tool, run_blocking_with_cancel
from rpent.planner.context.adapters import request_to_openai_messages
from rpent.planner.context.history import (
    DEFAULT_TOOL_IMAGE_ENVELOPE as DEFAULT_TOOL_IMAGE_ENVELOPE,
)
from rpent.planner.context.history import (
    TAGGED_TOOL_IMAGE_ENVELOPE as TAGGED_TOOL_IMAGE_ENVELOPE,
)
from rpent.planner.context.history import ConversationHistory
from rpent.planner.context.prefix_compaction import (
    DEFAULT_PREFIX_COMPACTION,
    PrefixCompactionConfig,
    placeholder_image_url,
)
from rpent.planner.context.strategy import BaseContextStrategy, Request
from rpent.planner.context.types import ImagePart, infer_image_media_type
from rpent.planner.engine import (
    ContextPlanner,
    TurnOutcome,
    _close_backend,
    _EngineState,
    _require_positive_int,
    _resolve_strategy_and_counters,
)
from rpent.planner.rollout.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    ToolGuard,
)
from rpent.planner.stop import build_stop_info
from rpent.utils.templates import substitute

if TYPE_CHECKING:
    from rpent.tools.base import Tool, ToolResult
    from rpent.tools.observation import CameraMetadata
    from rpent.tools.toolkit import Toolkit

_NORMAL_FINISH_REASONS = frozenset({"stop", "tool_calls", "function_call"})


class RolloutModelError(RuntimeError):
    """A failed Chat Completions request, separate from sampled protocol retries.

    Sets ``discard_scene = False`` so transport/server outages never force a
    healthy :class:`~rpent.components.env.scene.SceneCache` to rebuild.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.discard_scene = False


def _rejected_response(finish_reason: str | None) -> str | None:
    """Map a truncated, filtered, or errored OpenAI finish reason to a stop reason."""
    if finish_reason == "length":
        return "response_truncated"
    if finish_reason in ("content_filter", "error"):
        return finish_reason
    return None


def _function_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _tool_schemas(declarations: Sequence[Tool]) -> list[dict[str, Any]]:
    """Serialize RPent tool declarations as OpenAI function-calling schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": declaration.name,
                "description": declaration.description,
                "parameters": substitute(declaration.input_schema),
            },
        }
        for declaration in declarations
    ]


def _normalize_tool_calls(raw: Sequence[Any], turn: int) -> list[dict[str, Any]]:
    """Preserve model call IDs and synthesize unique fallback IDs when omitted."""
    calls: list[dict[str, Any]] = []
    supplied = {
        c["id"] for c in raw if isinstance(c, dict) and isinstance(c.get("id"), str)
    }
    for index, call in enumerate(raw):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            fn = {}
        cid = call.get("id") if isinstance(call, dict) else None
        if not isinstance(cid, str) or not cid:
            cid = f"call_{turn}_{index}"
            while cid in supplied:
                cid += "_"
        supplied.add(cid)
        calls.append(
            _function_call(cid, str(fn.get("name") or ""), fn.get("arguments", ""))
        )
    return calls


async def _run_blocking(toolkit: Toolkit, fn: Callable[[], Any]) -> Any:
    """Run a blocking toolkit call off the event loop and drain on cancellation."""
    return await run_blocking_with_cancel(fn, cancel=toolkit.cancel_active_and_wait)


async def _run_toolkit_calls(
    toolkit: Toolkit, calls: Sequence[tuple[str, dict[str, Any]]]
) -> list[ToolResult]:
    if len(calls) == 1:
        name, arguments = calls[0]
        return [await execute_tool(toolkit, name, arguments)]
    return await _run_blocking(
        toolkit, lambda: toolkit.execute_readonly_batch(list(calls))
    )


def _inspect_status(
    status: Mapping[str, Any] | None,
    results: Sequence[ToolResult],
    *,
    init: bool,
) -> tuple[str | None, dict[str, Any] | None, tuple[str, str, bool] | None]:
    """Inspect toolkit status & results for faults or native completion.

    Returns ``(stop_reason, finish_result, fault)``, where ``fault`` is
    ``(reason, detail, discard_scene)``.
    """
    infra = status.get("infrastructure_error") if status else None
    if infra or any(r.execution_uncertain for r in results):
        uncertain = any(r.execution_uncertain for r in results) or bool(
            (infra or {}).get("execution_uncertain", True)
        )
        reason = "execution_state_unknown" if uncertain else "tool_infrastructure"
        if init:
            detail = "Simulator initialization failed."
        elif uncertain:
            detail = "Native action outcome unknown. Discard this episode."
        else:
            detail = "Simulator or perception failed. Discard this episode."
        return None, None, (reason, detail, True)

    if status and status.get("service_errors"):
        return None, None, ("service_error", "External service failed.", False)

    if not status or not status.get("done"):
        return None, None, None

    completion = status.get("completion") or {}
    if completion.get("status") == "error":
        return (
            None,
            None,
            (
                "tool_infrastructure",
                str(completion.get("error") or "Simulator returned error status."),
                True,
            ),
        )
    if "reward" in completion:
        value = completion["reward"]
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
        ):
            return (
                None,
                None,
                ("tool_infrastructure", "Non-finite terminal reward.", True),
            )

    solved = bool(status.get("success", False))
    truncated = bool(status.get("truncated", False))
    reason = (
        "success"
        if solved
        else ("environment_step_limit" if truncated else "terminated")
    )
    verdict = {
        **completion,
        "success": solved,
        "truncated": truncated,
        "progress_score": status.get("progress"),
    }
    return reason, verdict, None


@dataclass(frozen=True)
class _StreamedReply:
    content: str | None
    reasoning_content: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured outcome of a single OpenAI Chat Completions turn."""

    status: str = "completed"
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    requests: int = 0
    error: str | None = None


class ChatToolBackend(Protocol):
    """Async protocol for OpenAI-style Chat Completions tool-calling backends."""

    model_name: str

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: Sequence[Mapping[str, Any]],
        parallel_tool_calls: bool = False,
        timeout_s: float | None = None,
    ) -> ChatTurnResult:
        """Run one tool-calling turn and return a ``ChatTurnResult``."""
        ...

    async def aclose(self) -> None:
        """Release any backend resources."""
        ...


def _context_overflow(body: object) -> bool:
    """Only retry a rejected context budget, never arbitrary bad requests."""
    text = str(body).lower()
    return any(
        marker in text
        for marker in (
            "context_length_exceeded",
            "minimum_output_tokens",
            "maximum context length",
        )
    )


def _transport_error_types() -> tuple[
    type[BaseException] | None, tuple[type[BaseException], ...]
]:
    """Lazily resolve OpenAI and httpx transport error classes."""
    status_cls: type[BaseException] | None = None
    errors: list[type[BaseException]] = []
    try:
        import openai

        status_cls = openai.APIStatusError
        errors.append(openai.APIError)
    except ImportError:
        pass
    for mod_name in ("httpx2", "httpx"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        for attr in ("HTTPError", "StreamError"):
            cls = getattr(mod, attr, None)
            if cls is not None:
                errors.append(cls)
    return status_cls, tuple(errors)


async def _stream_completion(
    client: Any,
    *,
    model: str,
    payload: dict[str, Any],
    max_tokens: int,
    parallel_tool_calls: bool,
    reasoning_effort: str | None,
    preserve_finish_reason: bool,
) -> _StreamedReply:
    """Stream one Chat Completions turn and assemble text, reasoning, and tool calls."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": payload["messages"],
        "tools": payload["tools"],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "parallel_tool_calls": parallel_tool_calls,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if preserve_finish_reason:
        kwargs["extra_body"] = {"preserve_finish_reason": True}

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    input_tokens = output_tokens = total_tokens = cached_input_tokens = 0

    async with await client.chat.completions.create(**kwargs) as stream:
        async for chunk in stream:
            if chunk.usage is not None:
                input_tokens = int(chunk.usage.prompt_tokens or 0)
                output_tokens = int(chunk.usage.completion_tokens or 0)
                total_tokens = int(chunk.usage.total_tokens or 0)
                details = chunk.usage.prompt_tokens_details
                if details is not None:
                    cached_input_tokens = int(
                        getattr(details, "cached_tokens", None) or 0
                    )
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue
            if isinstance(delta.content, str) and delta.content:
                content_parts.append(delta.content)
            reasoning = getattr(delta, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                reasoning_parts.append(reasoning)
            for pos, tc in enumerate(delta.tool_calls or ()):
                idx = tc.index if tc.index is not None else pos
                entry = tool_calls_by_index.setdefault(
                    idx, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    entry["id"] = tc.id
                if tc.function is not None:
                    if tc.function.name:
                        entry["name"] += tc.function.name
                    if tc.function.arguments:
                        entry["arguments"] += tc.function.arguments

    tool_calls = [
        _function_call(entry["id"], entry["name"], entry["arguments"])
        for _, entry in sorted(tool_calls_by_index.items())
    ]
    return _StreamedReply(
        content="".join(content_parts) or None,
        reasoning_content="".join(reasoning_parts) or None,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_input_tokens=cached_input_tokens,
    )


class OpenAIChatBackend:
    """Async streaming OpenAI Chat Completions backend implementing ``ChatToolBackend``."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        max_tokens: int = 8192,
        reasoning_effort: str | None = None,
        preserve_finish_reason: bool = False,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._client = client
        self._no_retry_client: Any = (
            client.with_options(max_retries=0)
            if callable(getattr(client, "with_options", None))
            else None
        )
        self.model_name = model
        self._max_tokens = _require_positive_int("max_tokens", max_tokens)
        self._reasoning_effort = reasoning_effort
        self._preserve_finish_reason = bool(preserve_finish_reason)
        self._image_data_urls: dict[str, str] = {}

    def _image_url(self, part: ImagePart, *, inline_base64: bool) -> str:
        if not inline_base64:
            return placeholder_image_url(part)
        media_type = part.media_type or infer_image_media_type(part.data)
        key = f"{media_type}:{hashlib.sha256(part.data).hexdigest()}"
        cached = self._image_data_urls.get(key)
        if cached is None:
            b64 = base64.b64encode(part.data).decode("ascii")
            cached = f"data:{media_type};base64,{b64}"
            self._image_data_urls[key] = cached
        return cached

    def wire_messages(
        self, request: Request, *, inline_base64: bool = False
    ) -> list[dict[str, Any]]:
        """Serialize ``request`` into OpenAI Chat Completions message dicts."""
        return request_to_openai_messages(
            request,
            include_tool_name=False,
            prefix_tool_error=False,
            image_url_fn=lambda part: self._image_url(
                part, inline_base64=inline_base64
            ),
        )

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: Sequence[Mapping[str, Any]],
        parallel_tool_calls: bool = False,
        timeout_s: float | None = None,
    ) -> ChatTurnResult:
        """Stream one Chat Completions turn and return a ``ChatTurnResult``."""
        client = (
            self._no_retry_client if self._no_retry_client is not None else self._client
        )
        status_err_cls, transport_errors = _transport_error_types()
        payload = {
            "messages": self.wire_messages(request, inline_base64=True),
            "tools": list(tools),
        }
        try:
            coro = _stream_completion(
                client,
                model=self.model_name,
                payload=payload,
                max_tokens=self._max_tokens,
                parallel_tool_calls=parallel_tool_calls,
                reasoning_effort=self._reasoning_effort,
                preserve_finish_reason=self._preserve_finish_reason,
            )
            reply = await (
                asyncio.wait_for(coro, timeout=timeout_s)
                if timeout_s is not None
                else coro
            )
        except Exception as exc:
            if (
                status_err_cls is not None
                and isinstance(exc, status_err_cls)
                and getattr(exc, "status_code", None) == 400
                and _context_overflow(getattr(exc, "body", None) or str(exc))
            ):
                return ChatTurnResult(status="context_length_exceeded", error=str(exc))
            if transport_errors and isinstance(exc, transport_errors):
                raise RolloutModelError(
                    str(exc), getattr(exc, "status_code", None)
                ) from exc
            raise

        return ChatTurnResult(
            status="completed",
            content=reply.content,
            reasoning_content=reply.reasoning_content,
            tool_calls=reply.tool_calls,
            finish_reason=reply.finish_reason,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            total_tokens=reply.total_tokens,
            cached_input_tokens=reply.cached_input_tokens,
            requests=1,
        )

    async def aclose(self) -> None:
        """No-op close hook; client lifetime is owned by the caller."""


@dataclass
class _RolloutState:
    stats: dict[str, Any]
    history_ready: bool = False
    tools: list[dict[str, Any]] = field(default_factory=list)
    readonly_tools: tuple[str, ...] = ()
    argument_hints: Mapping[str, Any] = field(default_factory=dict)
    validators: dict[str, Any] = field(default_factory=dict)
    strict_validators: dict[str, Any] = field(default_factory=dict)
    active_guard: ToolGuard | None = None
    parallel_tool_calls: bool = False
    output_retries: int = 0
    stop_info: dict[str, Any] | None = None


def _new_rollout_stats() -> dict[str, Any]:
    return {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cached_input_tokens": 0,
        "turns_used": 0,
        "tool_calls": 0,
        "compactions": 0,
        "response_lengths": [],
        "invalid_turn_indices": [],
        "protocol_error_kinds": [],
        "protocol_error_tools": [],
        "parallel_read_turns": 0,
        "parallel_read_calls_total": 0,
    }


class ToolkitTurnProtocol:
    """``TurnProtocol`` driving general OpenAI tool-calling rollouts."""

    def __init__(
        self,
        backend: ChatToolBackend,
        *,
        strategy: BaseContextStrategy | None,
        context_window: int | None,
        max_output_retries: int = 1,
        max_parallel_read_calls: int = DEFAULT_MAX_PARALLEL_READ_CALLS,
        tool_guard_factory: Callable[[], ToolGuard] | None = None,
        tool_image_envelope: tuple[str, str] = DEFAULT_TOOL_IMAGE_ENVELOPE,
        count_text: Callable[[str], int] | None = None,
        count_image_tokens: Callable[[bytes], int] | None = None,
        close_backend_on_exit: bool = False,
    ) -> None:
        if (
            isinstance(max_output_retries, bool)
            or not isinstance(max_output_retries, int)
            or max_output_retries < 0
        ):
            raise ValueError("max_output_retries must be a non-negative integer")
        self.backend = backend
        self.strategy = strategy
        self.context_window = context_window
        self.max_output_retries = max_output_retries
        self.max_parallel_read_calls = _require_positive_int(
            "max_parallel_read_calls", max_parallel_read_calls
        )
        self.tool_guard_factory = tool_guard_factory
        self.tool_image_envelope = tool_image_envelope
        self._count_text = count_text
        self._count_image_tokens = count_image_tokens
        self.close_backend_on_exit = bool(close_backend_on_exit)

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Adapt ``system_prompt`` via backend hook if provided."""
        adapt_fn = getattr(self.backend, "adapt_system_prompt", None)
        return adapt_fn(system_prompt) if callable(adapt_fn) else system_prompt

    def cancel(self) -> None:
        """Cancel any in-flight backend call if supported."""
        cancel_fn = getattr(self.backend, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()

    def new_history(
        self, *, system_prompt: str, task_prompt: str
    ) -> ConversationHistory:
        """Construct the single ``ConversationHistory`` for a rollout run."""
        return ConversationHistory(
            system_prompt=system_prompt,
            task_prompt=task_prompt,
            strategy=self.strategy,
            context_window=self.context_window,
            tool_image_envelope=self.tool_image_envelope,
            count_text=self._count_text,
            count_image_tokens=self._count_image_tokens,
        )

    async def on_start(
        self,
        state: _EngineState,
        *,
        input_queue: Any,
        dashboard_interaction: Any,
        tool_guard: Any,
    ) -> ConversationHistory:
        """Collect initial observation, build tool schemas/validators, and open history."""
        del input_queue, dashboard_interaction
        from jsonschema import Draft202012Validator

        _require_positive_int("max_turns", state.max_turns)
        ps = _RolloutState(stats=_new_rollout_stats())
        state.protocol_state = ps

        toolkit = state.toolkit
        initial = await _run_blocking(toolkit, toolkit.initial_observation)
        init_reason, init_verdict, init_fault = _inspect_status(
            toolkit.episode_status(),
            () if initial is None else (initial,),
            init=True,
        )
        if init_fault is not None:
            reason, detail, discard = init_fault
            ps.stop_info = build_stop_info(
                reason=reason,
                detail=detail,
                execution_certain=reason != "execution_state_unknown",
                discard_scene=discard,
                retryable=True,
            )
            state.halt(
                reason,
                detail=detail,
                execution_certain=reason != "execution_state_unknown",
                discard_scene=discard,
            )
            return state.history

        initial_text = ""
        initial_images: list[bytes] = []
        initial_image_metadata: list[CameraMetadata] = []
        initial_cameras: list[str] = []
        if initial is not None:
            initial.data.pop("traceback", None)
            initial_text = initial.to_text()
            initial_pairs = list(initial.iter_images())
            initial_images = [raw for raw, _ in initial_pairs]
            initial_image_metadata = [meta for _, meta in initial_pairs]
            if initial_pairs and any(meta.camera for _, meta in initial_pairs):
                initial_cameras = [
                    meta.camera or f"cam_{index}"
                    for index, (_, meta) in enumerate(initial_pairs)
                ]

        declarations = toolkit.list_tools()
        tools = _tool_schemas(declarations)
        readonly_tools = tuple(toolkit.parallel_readonly_tools)
        validators = {
            t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
            for t in tools
            if t.get("type") == "function"
        }
        strict_validators = {tool.name: tool.validated_kwargs for tool in declarations}
        active_guard = (
            tool_guard
            if tool_guard is not None
            else (
                self.tool_guard_factory()
                if self.tool_guard_factory is not None
                else None
            )
        )
        if active_guard is not None:
            active_guard.on_opening(
                initial_text,
                initial_cameras,
                validators,
                readonly_tools,
                max_parallel_read_calls=self.max_parallel_read_calls,
            )

        ps.tools = tools
        ps.readonly_tools = readonly_tools
        ps.argument_hints = toolkit.argument_hints
        ps.validators = validators
        ps.strict_validators = strict_validators
        ps.active_guard = active_guard
        ps.parallel_tool_calls = self.max_parallel_read_calls > 1 and bool(
            readonly_tools
        )

        state.history.tools = tuple(tools)
        state.history.append_opening(
            state.history.task_prompt,
            initial_text,
            initial_images,
            initial_cameras,
            initial_image_metadata=initial_image_metadata,
            turn=1,
        )
        ps.history_ready = True
        if init_reason is not None:
            state.halt(init_reason, finish_result=init_verdict)
        return state.history

    async def before_turn(self, state: _EngineState) -> Request | None:
        """Check tool/budget limits and build the turn ``Request``."""
        ps: _RolloutState = state.protocol_state
        if state.toolkit.tool_limit_reached:
            state.halt("tool_limit")
            return None
        if state.budget_exhausted is not None and state.budget_exhausted():
            state.halt("episode_timeout")
            return None
        req, _ = state.history.build_turn_request(turn=state.turn, tools=ps.tools)
        return req

    def rebuild_forced_request(self, state: _EngineState) -> tuple[Request, bool]:
        """Force-compact history for the current rollout turn."""
        ps: _RolloutState = state.protocol_state
        return state.history.build_turn_request(
            turn=state.turn, tools=ps.tools, force=True
        )

    async def submit_turn(
        self,
        state: _EngineState,
        request: Request,
        *,
        overflow_retried: bool,
    ) -> TurnOutcome:
        """Submit ``request`` to the ``ChatToolBackend`` with optional wall timeout."""
        del overflow_retried
        ps: _RolloutState = state.protocol_state
        remaining = state.remaining_wall_s()
        if remaining is not None and remaining <= 0:
            state.halt("episode_timeout")
            return TurnOutcome(status="error", error="episode_timeout")
        try:
            reply = await self.backend.submit_turn(
                request=request,
                tools=ps.tools,
                parallel_tool_calls=ps.parallel_tool_calls,
                timeout_s=remaining,
            )
        except (asyncio.TimeoutError, TimeoutError):
            if remaining is not None:
                state.halt("episode_timeout")
                return TurnOutcome(status="error", error="episode_timeout")
            raise
        if reply.status == "context_length_exceeded":
            return TurnOutcome(
                status="context_length_exceeded",
                error=reply.error,
                raw_result=reply,
            )
        last_req_tokens = reply.input_tokens if reply.input_tokens > 0 else 0
        return TurnOutcome(
            status=reply.status,
            input_tokens=reply.input_tokens,
            cached_input_tokens=reply.cached_input_tokens,
            output_tokens=reply.output_tokens,
            last_request_tokens=last_req_tokens,
            requests=reply.requests,
            error=reply.error,
            raw_result=reply,
        )

    async def execute_turn(self, state: _EngineState, outcome: TurnOutcome) -> None:
        """Validate/execute model tool calls, record history items, and check stop conditions."""
        from rpent.planner.rollout.validation import validate_tool_calls_batch
        from rpent.tools.base import finish_payload

        ps: _RolloutState = state.protocol_state
        reply: ChatTurnResult = outcome.raw_result
        turn = state.turn

        if reply.status == "cancelled":
            state.halt("cancelled", detail=reply.error or "cancelled")
            return
        if reply.status == "error":
            state.halt("planner_error", detail=reply.error or "model backend error")
            return

        ps.stats["turns_used"] = turn
        ps.stats["total_input_tokens"] += reply.input_tokens
        ps.stats["total_output_tokens"] += reply.output_tokens
        ps.stats["total_cached_input_tokens"] += reply.cached_input_tokens
        ps.stats["response_lengths"].append(reply.output_tokens)

        rejected = _rejected_response(reply.finish_reason)
        if rejected in ("content_filter", "error"):
            state.halt(rejected)
            return
        if rejected is None and reply.finish_reason not in _NORMAL_FINISH_REASONS:
            raise RolloutModelError(
                "Model stream ended without a valid finish_reason: "
                f"{reply.finish_reason!r}"
            )

        normalized_calls = _normalize_tool_calls(reply.tool_calls, turn)
        duplicate_ids = len({c["id"] for c in normalized_calls}) != len(
            normalized_calls
        )
        empty_names = any(not c["function"]["name"] for c in normalized_calls)
        malformed = duplicate_ids or empty_names
        if rejected is not None:
            state.history.append_assistant(
                content=reply.content,
                reasoning_content=reply.reasoning_content,
                tool_calls=None,
                turn=turn,
            )
            state.halt(rejected)
            return
        if not normalized_calls:
            state.history.append_assistant(
                content=reply.content,
                reasoning_content=reply.reasoning_content,
                tool_calls=None,
                turn=turn,
            )
            state.halt("planner_completed")
            return
        if state.budget_exhausted is not None and state.budget_exhausted():
            state.halt("episode_timeout")
            return
        state.history.append_assistant(
            content=reply.content,
            reasoning_content=reply.reasoning_content,
            tool_calls=None if malformed else normalized_calls,
            turn=turn,
        )

        if malformed:
            err_kind: str | None = (
                "tool_parallel_violation" if duplicate_ids else "tool_name"
            )
            err_msg: str | None = (
                "Use a distinct ID for each tool call."
                if duplicate_ids
                else "Tool name must be non-empty. No tool executed."
            )
            args_list: list[dict[str, Any]] | None = None
        else:
            err_kind, err_msg, args_list = validate_tool_calls_batch(
                [c["function"] for c in normalized_calls],
                ps.validators,
                readonly_tools=ps.readonly_tools,
                argument_hints=ps.argument_hints,
                max_parallel_read_calls=self.max_parallel_read_calls,
                tool_guard=ps.active_guard,
                strict_validators=ps.strict_validators,
            )

        if err_kind is not None:
            ps.stats["protocol_error_kinds"].append(err_kind)
            ps.stats["invalid_turn_indices"].append(turn - 1)
            ps.stats["protocol_error_tools"].extend(
                c["function"]["name"] or "__empty__" for c in normalized_calls
            )
            ps.output_retries += 1
            if ps.output_retries > self.max_output_retries:
                state.halt(err_kind)
                return
            state.history.append_retry(err_msg or "", turn=turn)
        else:
            assert args_list is not None
            ps.output_retries = 0
            batch = [
                (c["id"], c["function"]["name"], args)
                for c, args in zip(normalized_calls, args_list, strict=True)
            ]
            if len(batch) > 1:
                ps.stats["parallel_read_turns"] += 1
                ps.stats["parallel_read_calls_total"] += len(batch)
            results = await _run_toolkit_calls(
                state.toolkit, [(name, args) for _, name, args in batch]
            )
            ps.stats["tool_calls"] += sum(
                1
                for result in results
                if result.data.get("code") not in ("tool_limit", "tool_cancelled")
            )

            native_reason, native_verdict, fault = _inspect_status(
                state.toolkit.episode_status(),
                results,
                init=False,
            )
            if fault is not None:
                reason, detail, discard = fault
                ps.stop_info = build_stop_info(
                    reason=reason,
                    detail=detail,
                    execution_certain=reason != "execution_state_unknown",
                    discard_scene=discard,
                    retryable=False,
                )
                state.halt(
                    reason,
                    detail=detail,
                    execution_certain=reason != "execution_state_unknown",
                    discard_scene=discard,
                )
                return

            finish_verdict: dict[str, Any] | None = None
            hit_tool_limit = False
            hit_tool_cancelled = False
            for (cid, name, _), result in zip(batch, results, strict=True):
                result.data.pop("traceback", None)
                text = result.to_text()
                if ps.active_guard is not None:
                    ps.active_guard.on_tool_result(
                        name, text, is_readonly=name in ps.readonly_tools
                    )
                tool_images: list[bytes] = []
                tool_image_metadata: list[CameraMetadata] = []
                for raw, meta in result.iter_images():
                    tool_images.append(raw)
                    tool_image_metadata.append(meta)
                state.history.append_tool_result(
                    tool_name=name,
                    tool_call_id=cid,
                    text=text,
                    images=tool_images,
                    image_metadata=tool_image_metadata,
                    turn=turn,
                )
                code = result.data.get("code")
                if code == "tool_limit":
                    hit_tool_limit = True
                elif code == "tool_cancelled":
                    hit_tool_cancelled = True
                verdict = finish_payload(name, result.data, is_error=result.is_error)
                if verdict is not None:
                    finish_verdict = verdict

            if native_reason is not None:
                state.halt(native_reason, finish_result=native_verdict)
                return
            if finish_verdict is not None:
                state.halt("finish", finish_result=finish_verdict)
                return
            if hit_tool_cancelled:
                ps.stop_info = build_stop_info(
                    reason="cancelled",
                    process_interrupted=True,
                    discard_scene=True,
                )
                state.halt("cancelled", discard_scene=True)
                return
            if hit_tool_limit or state.toolkit.tool_limit_reached:
                state.halt("tool_limit")
                return

        if turn >= state.max_turns:
            state.halt("request_limit")

    async def on_cleanup(
        self,
        state: _EngineState,
        *,
        dashboard_interaction: Any,
    ) -> bool:
        """Close backend if owned, logging warnings and recording incomplete cleanup."""
        del dashboard_interaction
        if not self.close_backend_on_exit:
            return False
        ext_cancel, _ = await _close_backend(self.backend, state)
        return ext_cancel

    def _serialize_history(self, history: ConversationHistory) -> list[dict[str, Any]]:
        req = Request(system=history.rendered_system, items=tuple(history.items))
        if isinstance(self.backend, OpenAIChatBackend):
            return self.backend.wire_messages(req, inline_base64=False)
        return request_to_openai_messages(
            req,
            include_tool_name=False,
            prefix_tool_error=False,
            image_url_fn=placeholder_image_url,
        )

    def finalize_result(self, state: _EngineState) -> PlannerResult:
        """Build the terminal rollout ``PlannerResult``."""
        ps: _RolloutState | None = state.protocol_state
        stats = ps.stats if ps is not None else _new_rollout_stats()
        history_ready = ps is not None and ps.history_ready
        stats["compactions"] = state.history.compaction_count if history_ready else 0
        stop_info = (
            ps.stop_info
            if ps is not None and ps.stop_info is not None
            else build_stop_info(
                reason=state.stop_reason,
                detail=state.stop_detail,
                execution_certain=(
                    False if state.process_interrupted else state.execution_certain
                ),
                cleanup_complete=state.cleanup_complete,
                process_interrupted=state.process_interrupted,
                discard_scene=state.process_interrupted,
            )
        )
        return PlannerResult(
            finish_result=state.finish_result,
            messages=self._serialize_history(state.history) if history_ready else [],
            stop_reason=state.stop_reason,
            stop_info=stop_info,
            error=state.error_msg,
            stats=stats,
        )


class RolloutPlanner(ContextPlanner):
    """Streaming programmatic/RL rollout planner with KV-cache-friendly compaction.

    Targets any OpenAI-compatible ``AsyncOpenAI`` client (vLLM, SGLang, OpenAI,
    or an RL trainer's ``SessionServer``) without depending on ``pydantic-ai``.
    Interactive CLI steering (``input_queue`` / ``dashboard_interaction``) is
    not used by this lightweight backend.
    """

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        max_tokens: int = 8192,
        context_strategy: BaseContextStrategy
        | PrefixCompactionConfig
        | None = DEFAULT_PREFIX_COMPACTION,
        context_window: int | None = None,
        reasoning_effort: str | None = None,
        preserve_finish_reason: bool = False,
        max_output_retries: int = 1,
        max_parallel_read_calls: int = DEFAULT_MAX_PARALLEL_READ_CALLS,
        tool_guard_factory: Callable[[], ToolGuard] | None = None,
        tool_image_envelope: tuple[str, str] = DEFAULT_TOOL_IMAGE_ENVELOPE,
        count_text: Callable[[str], int] | None = None,
        count_image_tokens: Callable[[bytes], int] | None = None,
    ) -> None:
        resolved_window = (
            _require_positive_int("context_window", context_window)
            if context_window is not None
            else None
        )
        resolved_strategy, eff_text, eff_img = _resolve_strategy_and_counters(
            context_strategy,
            count_text=count_text,
            count_image_tokens=count_image_tokens,
        )
        backend = OpenAIChatBackend(
            client=client,
            model=model,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            preserve_finish_reason=preserve_finish_reason,
        )
        protocol = ToolkitTurnProtocol(
            backend,
            strategy=resolved_strategy,
            context_window=resolved_window,
            max_output_retries=max_output_retries,
            max_parallel_read_calls=max_parallel_read_calls,
            tool_guard_factory=tool_guard_factory,
            tool_image_envelope=tool_image_envelope,
            count_text=eff_text,
            count_image_tokens=eff_img,
            close_backend_on_exit=False,
        )
        self.backend = backend
        super().__init__(
            protocol=protocol,
            strategy=resolved_strategy,
            context_window=resolved_window,
            count_text=eff_text,
            count_image_tokens=eff_img,
        )


__all__ = [
    "ChatToolBackend",
    "ChatTurnResult",
    "DEFAULT_TOOL_IMAGE_ENVELOPE",
    "OpenAIChatBackend",
    "RolloutModelError",
    "RolloutPlanner",
    "TAGGED_TOOL_IMAGE_ENVELOPE",
    "ToolkitTurnProtocol",
]
