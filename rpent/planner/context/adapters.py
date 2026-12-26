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

"""Adapters converting neutral ``Request`` objects to Pydantic AI, OpenAI, and Codex Responses."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    _thaw_value,
    dump_json_strict,
    format_tool_result_content,
    infer_image_media_type,
    sanitize_json_value,
)

if TYPE_CHECKING:
    from pydantic_ai.messages import (
        ModelMessage,
        ModelRequest,
        ModelRequestPart,
        ModelResponse,
        ModelResponsePart,
        UserContent,
    )


def _tool_call_arguments_json(part: ToolCallPart) -> str:
    if part.raw_arguments is not None and part.raw_arguments.strip():
        return part.raw_arguments
    return dump_json_strict(dict(part.arguments))


def _format_tool_output(part: ToolResultPart, *, prefix_tool_error: bool) -> str:
    body = format_tool_result_content(part.content)
    if prefix_tool_error and part.is_error:
        if body == "Error" or body.startswith("Error:"):
            return body
        return f"Error: {body}" if body else "Error"
    return body


def _is_responses_provider(provider_name: str | None) -> bool:
    if not isinstance(provider_name, str):
        return False
    return provider_name.strip().lower() in {"openai", "codex", "openai-responses"}


def _non_empty_strings(value: Any) -> list[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [item for item in value if isinstance(item, str) and item]
    return []


def _append_pydantic_user_part(
    target: list[UserContent],
    part: TextPart | ImagePart,
    *,
    include_images: bool,
) -> None:
    from pydantic_ai.messages import BinaryContent, CachePoint

    if isinstance(part, TextPart):
        target.append(part.text)
        if part.cache_boundary:
            target.append(CachePoint())
    elif include_images:
        if part.label:
            target.append(f"[Image: {part.label}]")
        target.append(BinaryContent(data=part.data, media_type=part.media_type))


def _convert_user_parts(
    item: Item, *, include_images: bool = True
) -> str | list[UserContent]:
    content: list[UserContent] = []
    for part in item.parts:
        if isinstance(part, (TextPart, ImagePart)):
            _append_pydantic_user_part(content, part, include_images=include_images)
        else:
            raise TypeError(f"Unsupported part {type(part).__name__} in user item")
    if not content:
        return ""
    if len(content) == 1 and isinstance(content[0], str):
        return content[0]
    return content


def _convert_assistant_item(item: Item) -> ModelResponse:
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.messages import TextPart as PydanticTextPart
    from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart
    from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart

    parts: list[ModelResponsePart] = []
    for part in item.parts:
        if isinstance(part, TextPart):
            parts.append(PydanticTextPart(content=part.text))
        elif isinstance(part, ThinkingPart):
            parts.append(
                PydanticThinkingPart(
                    content=part.text,
                    id=part.id,
                    signature=part.signature,
                    provider_name=part.provider_name,
                    provider_details=(
                        _thaw_value(part.provider_details)
                        if part.provider_details is not None
                        else None
                    ),
                )
            )
        elif isinstance(part, ToolCallPart):
            parts.append(
                PydanticToolCallPart(
                    tool_name=part.name,
                    args=(
                        part.raw_arguments
                        if part.raw_arguments is not None and part.raw_arguments.strip()
                        else sanitize_json_value(part.arguments)
                    ),
                    tool_call_id=part.call_id,
                )
            )
        else:
            raise TypeError(f"Unsupported part {type(part).__name__} in assistant item")
    return ModelResponse(parts=parts)


def _convert_tool_items(
    items: Sequence[Item], *, include_images: bool = True
) -> ModelRequest:
    from pydantic_ai.messages import (
        ModelRequest,
        RetryPromptPart,
        ToolReturnPart,
        UserPromptPart,
    )

    parts: list[ModelRequestPart] = []
    extra_user_content: list[UserContent] = []
    for item in items:
        for part in item.parts:
            if isinstance(part, ToolResultPart):
                if part.is_error:
                    parts.append(
                        RetryPromptPart(
                            content=format_tool_result_content(part.content),
                            tool_name=part.name,
                            tool_call_id=part.call_id,
                        )
                    )
                else:
                    parts.append(
                        ToolReturnPart(
                            tool_name=part.name,
                            content=sanitize_json_value(part.content),
                            tool_call_id=part.call_id,
                        )
                    )
            elif isinstance(part, (TextPart, ImagePart)):
                _append_pydantic_user_part(
                    extra_user_content, part, include_images=include_images
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in tool item")
    if extra_user_content:
        content: str | list[UserContent] = (
            extra_user_content[0]
            if len(extra_user_content) == 1 and isinstance(extra_user_content[0], str)
            else extra_user_content
        )
        parts.append(UserPromptPart(content=content))
    return ModelRequest(parts=parts)


def request_to_pydantic_ai(
    request: Request,
    *,
    include_images: bool = True,
) -> tuple[str | list[UserContent] | None, list[ModelMessage]]:
    """Convert a neutral ``Request`` into ``(user_prompt, message_history)`` for ``Agent.iter``."""
    from pydantic_ai.messages import ModelRequest, SystemPromptPart, UserPromptPart

    message_history: list[ModelMessage] = []
    if request.system:
        message_history.append(
            ModelRequest(parts=[SystemPromptPart(content=request.system)])
        )

    items = request.items
    user_prompt: str | list[UserContent] | None = None
    has_final_user = bool(items and items[-1].role == "user")
    history_items: tuple[Item, ...] = items[:-1] if has_final_user else items

    pending_tools: list[Item] = []

    def _flush_tools() -> None:
        if pending_tools:
            message_history.append(
                _convert_tool_items(pending_tools, include_images=include_images)
            )
            pending_tools.clear()

    for item in history_items:
        if item.role == "tool":
            pending_tools.append(item)
            continue
        _flush_tools()
        if item.role == "user":
            content = _convert_user_parts(item, include_images=include_images)
            if not content and item.parts:
                content = "[images omitted]"
            if content:
                message_history.append(
                    ModelRequest(parts=[UserPromptPart(content=content)])
                )
        elif item.role == "assistant":
            message_history.append(_convert_assistant_item(item))
        else:
            raise ValueError(f"Unsupported item role {item.role!r} in Request")
    _flush_tools()

    if has_final_user:
        final_content = _convert_user_parts(items[-1], include_images=include_images)
        user_prompt = final_content if final_content else "[images omitted]"

    return user_prompt, message_history


def _append_openai_content_part(
    target: list[dict[str, Any]],
    part: TextPart | ImagePart,
    *,
    include_images: bool,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> None:
    if isinstance(part, TextPart):
        target.append({"type": "text", "text": part.text})
    elif include_images:
        if part.label:
            target.append({"type": "text", "text": f"[Image: {part.label}]"})
        if image_url_fn is not None:
            url = image_url_fn(part)
        else:
            media_type = part.media_type or infer_image_media_type(part.data)
            b64 = base64.b64encode(part.data).decode("ascii")
            url = f"data:{media_type};base64,{b64}"
        target.append({"type": "image_url", "image_url": {"url": url}})


def _collapse_openai_content(
    parts: list[dict[str, Any]], *, fallback: str | None = None
) -> str | list[dict[str, Any]] | None:
    if not parts:
        return fallback
    if len(parts) == 1 and parts[0]["type"] == "text":
        return str(parts[0]["text"])
    return parts


def item_to_openai_messages(
    item: Item,
    *,
    include_images: bool = True,
    include_tool_name: bool = True,
    prefix_tool_error: bool = True,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Convert one neutral ``Item`` into OpenAI Chat Completions wire message dicts."""
    if item.role == "user":
        content_parts: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, (TextPart, ImagePart)):
                _append_openai_content_part(
                    content_parts,
                    part,
                    include_images=include_images,
                    image_url_fn=image_url_fn,
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in user item")
        content = _collapse_openai_content(
            content_parts,
            fallback="[images omitted]" if item.parts else "",
        )
        return ({"role": "user", "content": content},)

    if item.role == "assistant":
        texts: list[str] = []
        thinkings: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, TextPart):
                texts.append(part.text)
            elif isinstance(part, ThinkingPart):
                if part.text:
                    thinkings.append(part.text)
            elif isinstance(part, ToolCallPart):
                tool_calls.append(
                    {
                        "id": part.call_id,
                        "type": "function",
                        "function": {
                            "name": part.name,
                            "arguments": _tool_call_arguments_json(part),
                        },
                    }
                )
            else:
                raise TypeError(
                    f"Unsupported part {type(part).__name__} in assistant item"
                )
        if not texts and not thinkings and not tool_calls:
            return ()
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(texts) if texts else (None if tool_calls else ""),
        }
        if thinkings:
            msg["reasoning_content"] = "\n".join(thinkings)
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return (msg,)

    if item.role == "tool":
        wire: list[dict[str, Any]] = []
        extra_parts: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, ToolResultPart):
                body = _format_tool_output(part, prefix_tool_error=prefix_tool_error)
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": part.call_id,
                    "content": body,
                }
                if include_tool_name:
                    tool_msg["name"] = part.name
                wire.append(tool_msg)
            elif isinstance(part, (TextPart, ImagePart)):
                _append_openai_content_part(
                    extra_parts,
                    part,
                    include_images=include_images,
                    image_url_fn=image_url_fn,
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in tool item")
        if extra_parts:
            wire.append({"role": "user", "content": extra_parts})
        return tuple(wire)

    raise ValueError(f"Unsupported item role {item.role!r} in Request")


def request_to_openai_messages(
    request: Request,
    *,
    include_images: bool = True,
    include_tool_name: bool = True,
    prefix_tool_error: bool = True,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> list[dict[str, Any]]:
    """Convert a neutral ``Request`` into OpenAI Chat Completions ``messages`` dicts."""
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})

    deferred_user_parts: list[dict[str, Any]] = []

    def _flush_deferred() -> None:
        content = _collapse_openai_content(list(deferred_user_parts))
        if content is not None:
            messages.append({"role": "user", "content": content})
            deferred_user_parts.clear()

    for item in request.items:
        if item.role != "tool":
            _flush_deferred()
        rendered = item_to_openai_messages(
            item,
            include_images=include_images,
            include_tool_name=include_tool_name,
            prefix_tool_error=prefix_tool_error,
            image_url_fn=image_url_fn,
        )
        if item.role == "tool":
            for msg in rendered:
                if msg["role"] == "user":
                    deferred_user_parts.extend(msg["content"])
                else:
                    messages.append(msg)
        else:
            messages.extend(rendered)
    _flush_deferred()
    return messages


@dataclass(frozen=True)
class ResponsesPayload:
    """Converted Codex Responses payload for ``thread_start`` + ``thread/inject_items``."""

    base_instructions: str
    injected_items: tuple[dict[str, Any], ...]
    final_user_item: Item | None


def _image_part_to_blocks(part: ImagePart) -> list[dict[str, Any]]:
    if not part.data:
        return []
    blocks: list[dict[str, Any]] = []
    if part.label:
        blocks.append({"type": "input_text", "text": f"[{part.label}]"})
    media_type = part.media_type or infer_image_media_type(part.data)
    b64 = base64.b64encode(part.data).decode("ascii")
    blocks.append(
        {
            "type": "input_image",
            "image_url": f"data:{media_type};base64,{b64}",
        }
    )
    return blocks


def _append_response_user_part(
    target: list[dict[str, Any]],
    part: TextPart | ImagePart,
    *,
    include_images: bool,
) -> None:
    if isinstance(part, TextPart):
        if part.text:
            target.append({"type": "input_text", "text": part.text})
    elif include_images:
        target.extend(_image_part_to_blocks(part))


def _convert_response_tool_items(
    items: Sequence[Item],
    *,
    include_images: bool = True,
    prefix_tool_error: bool = True,
) -> list[dict[str, Any]]:
    tool_outputs: list[dict[str, Any]] = []
    extra_user_content: list[dict[str, Any]] = []
    for item in items:
        for part in item.parts:
            if isinstance(part, ToolResultPart):
                output_str = _format_tool_output(
                    part, prefix_tool_error=prefix_tool_error
                )
                tool_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": part.call_id,
                        "output": output_str,
                    }
                )
            elif isinstance(part, (TextPart, ImagePart)):
                _append_response_user_part(
                    extra_user_content, part, include_images=include_images
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in tool item")
    if extra_user_content:
        tool_outputs.append(
            {
                "type": "message",
                "role": "user",
                "content": extra_user_content,
            }
        )
    return tool_outputs


def _item_to_response_items(
    item: Item,
    *,
    include_images: bool = True,
    prefix_tool_error: bool = True,
    tool_name_fn: Callable[[str], str] | None = None,
    reasoning_counter: list[int],
    used_ids: set[str],
) -> list[dict[str, Any]]:
    if item.role == "user":
        content: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, (TextPart, ImagePart)):
                _append_response_user_part(content, part, include_images=include_images)
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in user item")
        if not content:
            if any(isinstance(p, ImagePart) for p in item.parts):
                return [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "[images omitted]"}],
                    }
                ]
            return []
        return [{"type": "message", "role": "user", "content": content}]

    if item.role == "assistant":
        text_blocks: list[dict[str, Any]] = []
        out: list[dict[str, Any]] = []

        def _flush_text() -> None:
            if text_blocks:
                out.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": list(text_blocks),
                    }
                )
                text_blocks.clear()

        for part in item.parts:
            if isinstance(part, TextPart):
                if part.text:
                    text_blocks.append({"type": "output_text", "text": part.text})
            elif isinstance(part, ThinkingPart):
                allow_responses_meta = _is_responses_provider(part.provider_name)
                summary_blocks: list[dict[str, Any]] = []
                content_blocks: list[dict[str, Any]] = []
                if allow_responses_meta and isinstance(part.provider_details, Mapping):
                    summary_blocks = [
                        {"type": "summary_text", "text": s}
                        for s in _non_empty_strings(
                            part.provider_details.get("summary")
                        )
                    ]
                    content_blocks = [
                        {"type": "reasoning_text", "text": c}
                        for c in _non_empty_strings(
                            part.provider_details.get("raw_content")
                        )
                    ]
                    if not summary_blocks and not content_blocks and part.text:
                        summary_blocks = [{"type": "summary_text", "text": part.text}]
                elif part.text:
                    summary_blocks = [{"type": "summary_text", "text": part.text}]

                is_duplicate_rs = bool(
                    part.id and part.id.startswith("rs_") and part.id in used_ids
                )
                keep_encrypted = (
                    allow_responses_meta
                    and bool(part.signature)
                    and not is_duplicate_rs
                )
                if not summary_blocks and not content_blocks and not keep_encrypted:
                    continue
                _flush_text()
                if (
                    allow_responses_meta
                    and part.id
                    and part.id.startswith("rs_")
                    and not is_duplicate_rs
                ):
                    reasoning_id = part.id
                    reasoning_counter[0] += 1
                else:
                    while f"rs_{reasoning_counter[0]}" in used_ids:
                        reasoning_counter[0] += 1
                    reasoning_id = f"rs_{reasoning_counter[0]}"
                    reasoning_counter[0] += 1
                used_ids.add(reasoning_id)
                reasoning_item: dict[str, Any] = {
                    "type": "reasoning",
                    "id": reasoning_id,
                    "summary": summary_blocks,
                }
                if content_blocks:
                    reasoning_item["content"] = content_blocks
                if keep_encrypted:
                    reasoning_item["encrypted_content"] = part.signature
                out.append(reasoning_item)
            elif isinstance(part, ToolCallPart):
                _flush_text()
                name = (
                    tool_name_fn(part.name) if tool_name_fn is not None else part.name
                )
                args = _tool_call_arguments_json(part)
                out.append(
                    {
                        "type": "function_call",
                        "call_id": part.call_id,
                        "name": name,
                        "arguments": args,
                    }
                )
            else:
                raise TypeError(
                    f"Unsupported part {type(part).__name__} in assistant item"
                )
        _flush_text()
        return out

    if item.role == "tool":
        return _convert_response_tool_items(
            (item,),
            include_images=include_images,
            prefix_tool_error=prefix_tool_error,
        )

    raise ValueError(f"Unsupported item role {item.role!r} in Request")


def item_to_response_items(
    item: Item,
    *,
    include_images: bool = True,
    prefix_tool_error: bool = True,
    tool_name_fn: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Convert one neutral ``Item`` into Codex ``ResponseItem`` dicts."""
    return _item_to_response_items(
        item,
        include_images=include_images,
        prefix_tool_error=prefix_tool_error,
        tool_name_fn=tool_name_fn,
        reasoning_counter=[0],
        used_ids=set(),
    )


def request_to_responses_payload(
    request: Request,
    *,
    include_images: bool = True,
    prefix_tool_error: bool = True,
    tool_name_fn: Callable[[str], str] | None = None,
) -> ResponsesPayload:
    """Convert a neutral ``Request`` into ``ResponsesPayload``.

    If the last item in ``request.items`` has ``role == "user"``, it is split
    off as ``final_user_item`` for ``turn/start`` and preceding items are
    converted into ``injected_items``. Otherwise ``final_user_item`` is
    ``None`` and all items are converted into ``injected_items``.
    """
    items = request.items
    final_user_item: Item | None = None
    history_items: tuple[Item, ...] = items
    if items and items[-1].role == "user":
        final_user_item = items[-1]
        history_items = items[:-1]

    injected: list[dict[str, Any]] = []
    reasoning_counter = [0]
    used_ids: set[str] = set()
    idx = 0
    while idx < len(history_items):
        item = history_items[idx]
        if item.role == "tool":
            tool_batch: list[Item] = []
            while idx < len(history_items) and history_items[idx].role == "tool":
                tool_batch.append(history_items[idx])
                idx += 1
            injected.extend(
                _convert_response_tool_items(
                    tool_batch,
                    include_images=include_images,
                    prefix_tool_error=prefix_tool_error,
                )
            )
        else:
            injected.extend(
                _item_to_response_items(
                    item,
                    include_images=include_images,
                    prefix_tool_error=prefix_tool_error,
                    tool_name_fn=tool_name_fn,
                    reasoning_counter=reasoning_counter,
                    used_ids=used_ids,
                )
            )
            idx += 1

    return ResponsesPayload(
        base_instructions=request.system,
        injected_items=tuple(injected),
        final_user_item=final_user_item,
    )


__all__ = [
    "ResponsesPayload",
    "_tool_call_arguments_json",
    "item_to_openai_messages",
    "item_to_response_items",
    "request_to_openai_messages",
    "request_to_pydantic_ai",
    "request_to_responses_payload",
]
