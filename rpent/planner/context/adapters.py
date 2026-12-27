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

"""Adapters converting neutral ``Request`` objects to Pydantic AI and OpenAI messages."""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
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
            parts.append(PydanticThinkingPart(content=part.text))
        elif isinstance(part, ToolCallPart):
            parts.append(
                PydanticToolCallPart(
                    tool_name=part.name,
                    args=(
                        part.raw_arguments
                        if part.raw_arguments is not None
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
                thinkings.append(part.text)
            elif isinstance(part, ToolCallPart):
                tool_calls.append(
                    {
                        "id": part.call_id,
                        "type": "function",
                        "function": {
                            "name": part.name,
                            "arguments": (
                                part.raw_arguments
                                if part.raw_arguments is not None
                                else dump_json_strict(dict(part.arguments))
                            ),
                        },
                    }
                )
            else:
                raise TypeError(
                    f"Unsupported part {type(part).__name__} in assistant item"
                )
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
                body = format_tool_result_content(part.content)
                if prefix_tool_error and part.is_error:
                    body = f"Error: {body}" if body else "Error"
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
