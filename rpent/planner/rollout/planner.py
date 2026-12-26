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
import json
import math
import numbers
import queue
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from rpent.planner.base import (
    Planner,
    PlannerCancellation,
    PlannerResult,
    _wait_for_cleanup,
    cancel_and_wait,
    execute_tool,
    run_planner_loop,
)
from rpent.planner.context import (
    BaseContextStrategy,
    MessageContext,
    Request,
    TokenBudget,
)
from rpent.planner.context.adapters import request_to_openai_messages
from rpent.planner.context.prefix_compaction import (
    DEFAULT_PREFIX_COMPACTION,
    RETRY_FEEDBACK_PREFIX,
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    estimate_openai_request_tokens,
    file_id_for,
    next_prompt_tokens,
    placeholder_image_url,
)
from rpent.planner.context.strategy import require_strategy_context
from rpent.planner.context.types import (
    ImagePart,
    Item,
    Part,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    infer_image_media_type,
)
from rpent.planner.rollout.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    ToolGuard,
    validate_tool_calls_batch,
)
from rpent.planner.stop import build_stop_info
from rpent.utils.templates import substitute

if TYPE_CHECKING:
    from rpent.components.env.scene import SceneCache
    from rpent.dashboard.interaction import DashboardInteractionPort
    from rpent.tools.base import Tool, ToolResult
    from rpent.tools.toolkit import Toolkit

# Optional framing envelope for image-bearing tool results (empty by default;
# pass ``TAGGED_TOOL_IMAGE_ENVELOPE`` when matching checkpoints trained with
# ``<tool_response>`` tags around multimodal replies).
DEFAULT_TOOL_IMAGE_ENVELOPE: tuple[str, str] = ("", "")
TAGGED_TOOL_IMAGE_ENVELOPE: tuple[str, str] = (
    "<tool_response>\n",
    "\n</tool_response>",
)


class RolloutModelError(RuntimeError):
    """A failed Chat Completions request, separate from sampled protocol retries.

    Sets ``discard_scene = False`` so transport/server outages never force a
    healthy :class:`~rpent.components.env.scene.SceneCache` to rebuild.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.discard_scene = False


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


_NORMAL_FINISH_REASONS = frozenset({"stop", "tool_calls", "function_call"})


def _rejected_response(finish_reason: str | None) -> str | None:
    """Map a truncated, filtered, or errored OpenAI finish reason to a stop reason."""
    if finish_reason == "length":
        return "response_truncated"
    if finish_reason in ("content_filter", "error"):
        return finish_reason
    return None


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _function_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_raw": raw}
    return {} if raw is None else {"_raw": raw}


def _frame_parts(tag: str, attributes: str, image: bytes) -> list[Part]:
    fid = file_id_for(image)
    return [
        TextPart(f'<{tag} {attributes} file_id="{fid}">'),
        ImagePart(data=image, media_type=infer_image_media_type(image)),
        TextPart(f"</{tag}>"),
    ]


def _opening_item(
    user_message: str,
    initial_observation_text: str,
    initial_images: Sequence[bytes],
    initial_image_cameras: Sequence[str],
) -> Item | None:
    text = "\n\n".join(
        chunk for chunk in (user_message, initial_observation_text) if chunk
    )
    raw_images = tuple(map(bytes, initial_images))
    if len(initial_image_cameras) == len(raw_images):
        cameras = [str(c) for c in initial_image_cameras]
    else:
        obs_images = (_json_object(initial_observation_text) or {}).get("images")
        if (
            isinstance(obs_images, list)
            and len(obs_images) == len(raw_images)
            and all(isinstance(i, dict) for i in obs_images)
        ):
            cameras = [
                str(entry.get("camera", f"cam_{i}"))
                for i, entry in enumerate(obs_images)
            ]
        else:
            cameras = [f"cam_{i}" for i in range(len(raw_images))]
    image_pairs = [
        (image, camera)
        for image, camera in zip(raw_images, cameras, strict=True)
        if image
    ]
    if not image_pairs:
        return Item(role="user", parts=(TextPart(text),)) if text else None
    parts: list[Part] = [TextPart(text + "\n")] if text else []
    for image, camera in image_pairs:
        parts.extend(_frame_parts("observation", f'step="0" camera="{camera}"', image))
    return Item(role="user", parts=tuple(parts))


def _assistant_item(
    *,
    content: str | None,
    reasoning_content: str | None,
    tool_calls: Sequence[dict[str, Any]] | None,
) -> Item:
    parts: list[Part] = []
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        parts.append(ThinkingPart(reasoning_content.strip()))
    if isinstance(content, str) and content.strip():
        parts.append(TextPart(content.strip()))
    for call in tool_calls or ():
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        parts.append(
            ToolCallPart(
                call_id=str(call.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments=_parse_tool_arguments(raw_args),
                raw_arguments=raw_args
                if isinstance(raw_args, str) and raw_args.strip()
                else None,
            )
        )
    return Item(role="assistant", parts=tuple(parts))


def _tool_return_item(
    *,
    tool_name: str,
    tool_call_id: str,
    text: str,
    images: Sequence[bytes],
    image_envelope: tuple[str, str],
) -> Item:
    frames = tuple(raw for raw in map(bytes, images) if raw)
    ids = [file_id_for(image) for image in frames]
    payload = json.dumps(
        [text, *(f"See file {fid}." for fid in ids)],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    parts: list[Part] = [
        ToolResultPart(
            call_id=tool_call_id, name=tool_name, content=payload, is_error=False
        )
    ]
    if frames:
        open_tag, close_tag = image_envelope
        if open_tag:
            parts.append(TextPart(open_tag))
        attrs = f'tool_name="{tool_name}" tool_call_id="{tool_call_id}"'
        for image in frames:
            parts.extend(_frame_parts("tool_result", attrs, image))
        if close_tag:
            parts.append(TextPart(close_tag))
    return Item(role="tool", parts=tuple(parts))


def _retry_item(feedback: str, pending_calls: Sequence[tuple[str, str]]) -> Item:
    text = f"{RETRY_FEEDBACK_PREFIX}{feedback}\n\nFix the errors and try again."
    if pending_calls:
        return Item(
            role="tool",
            parts=tuple(
                ToolResultPart(call_id=cid, name=name, content=text, is_error=True)
                for cid, name in pending_calls
            ),
        )
    return Item(role="user", parts=(TextPart(text),))


def _validate_context_strategy(
    context_strategy: BaseContextStrategy[MessageContext]
    | PrefixCompactionConfig
    | None,
) -> None:
    if context_strategy is None or isinstance(context_strategy, PrefixCompactionConfig):
        return
    require_strategy_context(context_strategy, MessageContext, caller="RolloutPlanner")


@dataclass
class _RolloutHistory:
    """Internal multi-turn Chat Completions history with wire image caching."""

    system_prompt: str
    user_message: str
    tools: list[dict[str, Any]]
    initial_observation_text: str = ""
    initial_images: Sequence[bytes] = ()
    initial_image_cameras: Sequence[str] = ()
    context_strategy: BaseContextStrategy | PrefixCompactionConfig | None = (
        DEFAULT_PREFIX_COMPACTION
    )
    context_window: int | None = None
    tool_image_envelope: tuple[str, str] = DEFAULT_TOOL_IMAGE_ENVELOPE
    count_text: Callable[[str], int] | None = None
    count_image_tokens: Callable[[bytes], int] | None = None
    items: list[Item] = field(default_factory=list)
    compaction_count: int = 0
    last_usage: int = 0

    def __post_init__(self) -> None:
        if self.context_window is not None:
            _require_positive_int("context_window", self.context_window)
        _validate_context_strategy(self.context_strategy)
        if self.context_strategy is None:
            self._strategy: BaseContextStrategy[MessageContext] | None = None
        elif isinstance(self.context_strategy, PrefixCompactionConfig):
            self._strategy = PrefixCompactionStrategy(
                self.context_strategy,
                tools=self.tools,
                count_text=self.count_text,
                count_image_tokens_fn=self.count_image_tokens,
            )
        else:
            self._strategy = self.context_strategy
        self._count_text = (
            self._strategy.count_text
            if isinstance(self._strategy, PrefixCompactionStrategy)
            and self._strategy.count_text is not None
            else self.count_text
        )
        self._count_image_tokens = (
            self._strategy.count_image_tokens
            if isinstance(self._strategy, PrefixCompactionStrategy)
            and self._strategy.count_image_tokens is not None
            else self.count_image_tokens
        )
        if self._strategy is not None:
            self.system_prompt = self._strategy.adapt_system_prompt(self.system_prompt)
        self._rendered_system: str = self.system_prompt
        self._image_data_urls: dict[tuple[bytes, str | None], str] = {}
        if not self.items:
            opening = _opening_item(
                self.user_message,
                self.initial_observation_text,
                self.initial_images,
                self.initial_image_cameras,
            )
            if opening is not None:
                self.items = [opening]

    def to_request(self) -> Request:
        return Request(system=self._rendered_system, items=tuple(self.items))

    def _encode_image_url(self, part: ImagePart) -> str:
        key = (part.data, part.media_type)
        url = self._image_data_urls.get(key)
        if url is None:
            media_type = part.media_type or "image/png"
            b64 = base64.b64encode(part.data).decode("ascii")
            url = f"data:{media_type};base64,{b64}"
            self._image_data_urls[key] = url
        return url

    def wire_messages(self, *, inline_base64: bool = False) -> list[dict[str, Any]]:
        req = self.to_request()
        messages = request_to_openai_messages(
            req,
            include_tool_name=False,
            prefix_tool_error=False,
            image_url_fn=self._encode_image_url
            if inline_base64
            else placeholder_image_url,
        )
        if not req.system:
            messages.insert(0, {"role": "system", "content": ""})
        return messages

    def chat_payload(self, *, turn: int = 0) -> dict[str, Any]:
        if self._strategy is not None:
            self.compact(tools=self.tools, turn=turn)
        return {"messages": self.wire_messages(inline_base64=True), "tools": self.tools}

    def _commit_compacted(self, req: Request) -> None:
        self.items = list(req.items)
        self._rendered_system = req.system
        self.compaction_count += 1
        self.last_usage = 0
        active_images = {
            (p.data, p.media_type)
            for item in self.items
            for p in item.parts
            if isinstance(p, ImagePart)
        }
        self._image_data_urls = {
            k: v for k, v in self._image_data_urls.items() if k in active_images
        }

    def compact(
        self,
        tools: Sequence[Mapping[str, Any]] | None = None,
        *,
        force: bool = False,
        turn: int = 0,
    ) -> bool:
        if self._strategy is None:
            return False
        active_tools = tuple(self.tools if tools is None else tools)
        raw_items = tuple(self.items)
        prev_wire_req = Request(system=self._rendered_system, items=raw_items)
        base_req = Request(system=self.system_prompt, items=raw_items)
        current_tokens = (
            None
            if force or not self.last_usage
            else next_prompt_tokens(
                prev_wire_req,
                active_tools,
                self.last_usage,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
        )
        ctx = MessageContext(
            request=base_req,
            turn=turn,
            tools=active_tools,
            budget=(
                TokenBudget(window=self.context_window)
                if self.context_window is not None
                else None
            ),
            current_tokens=current_tokens,
            force_compact=force,
            count_text=self._count_text,
            count_image_tokens=self._count_image_tokens,
        )
        req = self._strategy.build_request(ctx)
        items_changed = len(req.items) != len(raw_items) or (
            req.items is not raw_items
            and any(a is not b for a, b in zip(req.items, raw_items, strict=True))
        )
        system_changed = req.system != self._rendered_system
        if not items_changed and not system_changed:
            return False
        if force:
            if not (
                type(self._strategy) is PrefixCompactionStrategy
                and req.system == self._rendered_system
                and items_changed
            ):
                before_tokens = estimate_openai_request_tokens(
                    prev_wire_req,
                    active_tools,
                    count_text=self._count_text,
                    count_image_tokens_fn=self._count_image_tokens,
                )
                after_tokens = estimate_openai_request_tokens(
                    req,
                    active_tools,
                    count_text=self._count_text,
                    count_image_tokens_fn=self._count_image_tokens,
                )
                if not (after_tokens < before_tokens):
                    return False
            self._commit_compacted(req)
            return True
        if items_changed:
            self._commit_compacted(req)
            return True
        self._rendered_system = req.system
        self.last_usage = 0
        return False

    def next_prompt_tokens(self, last_usage: int = 0) -> int:
        return next_prompt_tokens(
            self.to_request(),
            self.tools,
            last_usage,
            count_text=self._count_text,
            count_image_tokens_fn=self._count_image_tokens,
        )

    def pending_tool_calls(self) -> list[tuple[str, str]]:
        answered: set[str] = set()
        for item in reversed(self.items):
            if item.role == "tool":
                for part in item.parts:
                    if isinstance(part, ToolResultPart):
                        answered.add(part.call_id)
            elif item.role == "assistant":
                return [
                    (part.call_id, part.name)
                    for part in item.parts
                    if isinstance(part, ToolCallPart) and part.call_id not in answered
                ]
            else:
                break
        return []

    def append_assistant(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        item = _assistant_item(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )
        if item.parts:
            self.items.append(item)

    def append_tool_result(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        text: str,
        images: Sequence[bytes] = (),
    ) -> None:
        self.items.append(
            _tool_return_item(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                text=text,
                images=images,
                image_envelope=self.tool_image_envelope,
            )
        )

    def append_retry(self, feedback: str) -> None:
        self.items.append(_retry_item(feedback, self.pending_tool_calls()))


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
    worker = asyncio.create_task(asyncio.to_thread(fn))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await cancel_and_wait(toolkit.cancel_active_and_wait)
        finally:
            from rpent.tools.toolkit import ToolCancelled

            try:
                await _wait_for_cleanup(worker)
            except ToolCancelled:
                pass
        raise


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


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class RolloutPlanner(Planner):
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
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if (
            isinstance(max_output_retries, bool)
            or not isinstance(max_output_retries, int)
            or max_output_retries < 0
        ):
            raise ValueError("max_output_retries must be a non-negative integer")
        if context_window is not None:
            _require_positive_int("context_window", context_window)
        _validate_context_strategy(context_strategy)
        self._client = client
        self._model = model
        self._max_tokens = _require_positive_int("max_tokens", max_tokens)
        self._context_strategy = context_strategy
        self._context_window = context_window
        self._reasoning_effort = reasoning_effort
        self._preserve_finish_reason = bool(preserve_finish_reason)
        self._max_output_retries = max_output_retries
        self._max_parallel_read_calls = _require_positive_int(
            "max_parallel_read_calls", max_parallel_read_calls
        )
        self._tool_guard_factory = tool_guard_factory
        self._tool_image_envelope = tool_image_envelope
        self._count_text = count_text
        self._count_image_tokens = count_image_tokens

    def effective_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt actually sent to the model backend."""
        if isinstance(self._context_strategy, BaseContextStrategy):
            return self._context_strategy.adapt_system_prompt(system_prompt)
        return system_prompt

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
        budget_exhausted: Callable[[], bool] | None = None,
        scene_cache: SceneCache | None = None,
        tool_guard: ToolGuard | None = None,
    ) -> PlannerResult:
        """Run the streaming rollout loop synchronously with optional cancellation."""
        del input_queue, dashboard_interaction
        try:
            return run_planner_loop(
                self.asolve(
                    system_prompt=system_prompt,
                    user_message=user_message,
                    toolkit=toolkit,
                    max_turns=max_turns,
                    budget_exhausted=budget_exhausted,
                    scene_cache=scene_cache,
                    tool_guard=tool_guard,
                ),
                cancellation,
            )
        except asyncio.CancelledError:
            if cancellation is not None and cancellation.requested:
                if scene_cache is not None:
                    scene_cache.discard()
                return PlannerResult(
                    stop_reason="cancelled",
                    stop_info=build_stop_info(
                        reason="cancelled",
                        detail="cancelled",
                        execution_certain=False,
                        process_interrupted=True,
                        discard_scene=True,
                    ),
                )
            raise

    async def _request_turn(
        self,
        client: Any,
        history: _RolloutHistory,
        *,
        turn: int,
        parallel_tool_calls: bool,
        status_err_cls: type[BaseException] | None,
        transport_errors: tuple[type[BaseException], ...],
    ) -> _StreamedReply | None:
        """Stream one reply, compacting once on HTTP 400 overflow without double-compacting."""
        overflow_retried = False
        while True:
            payload = (
                {
                    "messages": history.wire_messages(inline_base64=True),
                    "tools": history.tools,
                }
                if overflow_retried
                else history.chat_payload(turn=turn)
            )
            try:
                return await _stream_completion(
                    client,
                    model=self._model,
                    payload=payload,
                    max_tokens=self._max_tokens,
                    parallel_tool_calls=parallel_tool_calls,
                    reasoning_effort=self._reasoning_effort,
                    preserve_finish_reason=self._preserve_finish_reason,
                )
            except Exception as exc:
                if (
                    status_err_cls is not None
                    and isinstance(exc, status_err_cls)
                    and getattr(exc, "status_code", None) == 400
                    and _context_overflow(getattr(exc, "body", None) or str(exc))
                ):
                    if overflow_retried or not history.compact(
                        tools=history.tools, force=True, turn=turn
                    ):
                        return None
                    overflow_retried = True
                    continue
                if transport_errors and isinstance(exc, transport_errors):
                    raise RolloutModelError(
                        str(exc), getattr(exc, "status_code", None)
                    ) from exc
                raise

    async def asolve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        budget_exhausted: Callable[[], bool] | None = None,
        scene_cache: SceneCache | None = None,
        tool_guard: ToolGuard | None = None,
    ) -> PlannerResult:
        """Run the streaming rollout tool-calling loop asynchronously."""
        _require_positive_int("max_turns", max_turns)

        stats: dict[str, Any] = {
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

        def _finish(
            history: _RolloutHistory | None,
            *,
            reason: str,
            info: dict[str, Any] | None = None,
            err: str | None = None,
            verdict: dict[str, Any] | None = None,
        ) -> PlannerResult:
            stats["compactions"] = 0 if history is None else history.compaction_count
            return PlannerResult(
                finish_result=verdict,
                messages=history.wire_messages(inline_base64=False)
                if history is not None
                else [],
                stop_reason=reason,
                stop_info=info or build_stop_info(reason=reason, detail=err),
                error=err,
                stats=stats,
            )

        def _fault_result(
            history: _RolloutHistory | None,
            fault: tuple[str, str, bool],
            *,
            retryable: bool,
        ) -> PlannerResult:
            reason, detail, discard = fault
            if discard and scene_cache is not None:
                scene_cache.discard()
            return _finish(
                history,
                reason=reason,
                info=build_stop_info(
                    reason=reason,
                    detail=detail,
                    execution_certain=reason != "execution_state_unknown",
                    discard_scene=discard,
                    retryable=retryable,
                ),
                err=detail,
            )

        from rpent.tools.base import finish_payload

        try:
            initial = await _run_blocking(toolkit, toolkit.initial_observation)
            init_reason, init_verdict, init_fault = _inspect_status(
                toolkit.episode_status(),
                () if initial is None else (initial,),
                init=True,
            )
            if init_fault is not None:
                return _fault_result(None, init_fault, retryable=True)

            initial_text = ""
            initial_images: list[bytes] = []
            initial_cameras: list[str] = []
            if initial is not None:
                initial.data.pop("traceback", None)
                initial_text = initial.to_text()
                initial_images = list(initial.images)
                initial_cameras = [
                    str(entry["camera"])
                    for entry in initial.data.get("images", [])
                    if isinstance(entry, Mapping) and "camera" in entry
                ]

            declarations = toolkit.list_tools()
            tools = _tool_schemas(declarations)
            readonly_tools = tuple(toolkit.parallel_readonly_tools)
            argument_hints = toolkit.argument_hints
            validators = {
                t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
                for t in tools
                if t.get("type") == "function"
            }
            strict_validators = {
                tool.name: tool.validated_kwargs for tool in declarations
            }
            active_guard = (
                tool_guard
                if tool_guard is not None
                else (
                    self._tool_guard_factory()
                    if self._tool_guard_factory is not None
                    else None
                )
            )
            if active_guard is not None:
                active_guard.on_opening(
                    initial_text,
                    initial_cameras,
                    validators,
                    readonly_tools,
                    max_parallel_read_calls=self._max_parallel_read_calls,
                )

            history = _RolloutHistory(
                system_prompt=system_prompt,
                user_message=user_message,
                tools=tools,
                initial_observation_text=initial_text,
                initial_images=initial_images,
                initial_image_cameras=initial_cameras,
                context_strategy=self._context_strategy,
                context_window=self._context_window,
                tool_image_envelope=self._tool_image_envelope,
                count_text=self._count_text,
                count_image_tokens=self._count_image_tokens,
            )
            if init_reason is not None:
                return _finish(history, reason=init_reason, verdict=init_verdict)

            client = self._client.with_options(max_retries=0)
            status_err_cls, transport_errors = _transport_error_types()
            parallel_tool_calls = self._max_parallel_read_calls > 1 and bool(
                readonly_tools
            )
            output_retries = 0
            stop_reason: str | None = None
            finish_result: dict[str, Any] | None = None

            while stop_reason is None:
                if toolkit.tool_limit_reached:
                    stop_reason = "tool_limit"
                    break
                if budget_exhausted is not None and budget_exhausted():
                    stop_reason = "episode_timeout"
                    break
                reply = await self._request_turn(
                    client,
                    history,
                    turn=stats["turns_used"],
                    parallel_tool_calls=parallel_tool_calls,
                    status_err_cls=status_err_cls,
                    transport_errors=transport_errors,
                )
                if reply is None:
                    stop_reason = "context_length_exceeded"
                    break

                stats["turns_used"] += 1
                turns = stats["turns_used"]
                stats["total_input_tokens"] += reply.input_tokens
                stats["total_output_tokens"] += reply.output_tokens
                stats["total_cached_input_tokens"] += reply.cached_input_tokens
                stats["response_lengths"].append(reply.output_tokens)

                rejected = _rejected_response(reply.finish_reason)
                if rejected in ("content_filter", "error"):
                    stop_reason = rejected
                    break
                if (
                    rejected is None
                    and reply.finish_reason not in _NORMAL_FINISH_REASONS
                ):
                    raise RolloutModelError(
                        "Model stream ended without a valid finish_reason: "
                        f"{reply.finish_reason!r}"
                    )

                normalized_calls = _normalize_tool_calls(reply.tool_calls, turns)
                duplicate_ids = len({c["id"] for c in normalized_calls}) != len(
                    normalized_calls
                )
                empty_names = any(not c["function"]["name"] for c in normalized_calls)
                malformed = duplicate_ids or empty_names
                if rejected is not None:
                    history.append_assistant(
                        content=reply.content,
                        reasoning_content=reply.reasoning_content,
                        tool_calls=None,
                    )
                    stop_reason = rejected
                    break
                if not normalized_calls:
                    history.append_assistant(
                        content=reply.content,
                        reasoning_content=reply.reasoning_content,
                        tool_calls=None,
                    )
                    stop_reason = "planner_completed"
                    break
                if budget_exhausted is not None and budget_exhausted():
                    stop_reason = "episode_timeout"
                    break
                history.append_assistant(
                    content=reply.content,
                    reasoning_content=reply.reasoning_content,
                    tool_calls=None if malformed else normalized_calls,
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
                        validators,
                        readonly_tools=readonly_tools,
                        argument_hints=argument_hints,
                        max_parallel_read_calls=self._max_parallel_read_calls,
                        tool_guard=active_guard,
                        strict_validators=strict_validators,
                    )

                if err_kind is not None:
                    stats["protocol_error_kinds"].append(err_kind)
                    stats["invalid_turn_indices"].append(turns - 1)
                    stats["protocol_error_tools"].extend(
                        c["function"]["name"] or "__empty__" for c in normalized_calls
                    )
                    output_retries += 1
                    if output_retries > self._max_output_retries:
                        stop_reason = err_kind
                        break
                    history.append_retry(err_msg or "")
                else:
                    assert args_list is not None
                    output_retries = 0
                    batch = [
                        (c["id"], c["function"]["name"], args)
                        for c, args in zip(normalized_calls, args_list, strict=True)
                    ]
                    if len(batch) > 1:
                        stats["parallel_read_turns"] += 1
                        stats["parallel_read_calls_total"] += len(batch)
                    results = await _run_toolkit_calls(
                        toolkit, [(name, args) for _, name, args in batch]
                    )
                    stats["tool_calls"] += sum(
                        1
                        for result in results
                        if result.data.get("code")
                        not in ("tool_limit", "tool_cancelled")
                    )

                    native_reason, native_verdict, fault = _inspect_status(
                        toolkit.episode_status(),
                        results,
                        init=False,
                    )
                    if fault is not None:
                        return _fault_result(history, fault, retryable=False)

                    finish_verdict: dict[str, Any] | None = None
                    hit_tool_limit = False
                    hit_tool_cancelled = False
                    for (cid, name, _), result in zip(batch, results, strict=True):
                        result.data.pop("traceback", None)
                        text = result.to_text()
                        if active_guard is not None:
                            active_guard.on_tool_result(
                                name, text, is_readonly=name in readonly_tools
                            )
                        history.append_tool_result(
                            tool_name=name,
                            tool_call_id=cid,
                            text=text,
                            images=result.images,
                        )
                        code = result.data.get("code")
                        if code == "tool_limit":
                            hit_tool_limit = True
                        elif code == "tool_cancelled":
                            hit_tool_cancelled = True
                        verdict = finish_payload(
                            name, result.data, is_error=result.is_error
                        )
                        if verdict is not None:
                            finish_verdict = verdict

                    if native_reason is not None:
                        stop_reason = native_reason
                        finish_result = native_verdict
                        break
                    if finish_verdict is not None:
                        stop_reason = "finish"
                        finish_result = finish_verdict
                        break
                    if hit_tool_cancelled:
                        if scene_cache is not None:
                            scene_cache.discard()
                        return _finish(
                            history,
                            reason="cancelled",
                            info=build_stop_info(
                                reason="cancelled",
                                process_interrupted=True,
                                discard_scene=True,
                            ),
                        )
                    if hit_tool_limit or toolkit.tool_limit_reached:
                        stop_reason = "tool_limit"
                        break

                # Unlike Planner.solve(), which defines max_turns as a task-wide
                # tool-call budget, RolloutPlanner counts model responses so
                # parallel read-only calls in one response consume a single turn.
                if turns >= max_turns:
                    stop_reason = "request_limit"
                    break
                history.last_usage = reply.total_tokens if reply.input_tokens else 0

            return _finish(
                history,
                reason=stop_reason or "request_limit",
                verdict=finish_result,
            )
        except asyncio.CancelledError:
            if scene_cache is not None:
                scene_cache.discard()
            raise
