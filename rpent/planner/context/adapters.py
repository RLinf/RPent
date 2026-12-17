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

"""Adapter converting neutral ``Request`` objects to Pydantic AI messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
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
    from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart

    parts: list[ModelResponsePart] = []
    for part in item.parts:
        if isinstance(part, TextPart):
            parts.append(PydanticTextPart(content=part.text))
        elif isinstance(part, ToolCallPart):
            parts.append(
                PydanticToolCallPart(
                    tool_name=part.name,
                    args=sanitize_json_value(dict(part.arguments)),
                    tool_call_id=part.call_id,
                )
            )
        else:
            raise TypeError(f"Unsupported part {type(part).__name__} in assistant item")
    return ModelResponse(parts=parts)


def _convert_tool_items(
    items: list[Item], *, include_images: bool = True
) -> ModelRequest:
    from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart

    parts: list[ModelRequestPart] = []
    extra_user_content: list[UserContent] = []
    for item in items:
        for part in item.parts:
            if isinstance(part, ToolResultPart):
                content = (
                    part.content
                    if isinstance(part.content, str)
                    else sanitize_json_value(part.content)
                )
                parts.append(
                    ToolReturnPart(
                        tool_name=part.name,
                        content=content,
                        tool_call_id=part.call_id,
                        outcome="failed" if part.is_error else "success",
                    )
                )
            elif isinstance(part, (TextPart, ImagePart)):
                _append_pydantic_user_part(
                    extra_user_content, part, include_images=include_images
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in tool item")
    if extra_user_content:
        parts.append(UserPromptPart(content=extra_user_content))
    if not parts:
        parts.append(UserPromptPart(content="[images omitted]"))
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

    idx = 0
    while idx < len(history_items):
        item = history_items[idx]
        if item.role == "user":
            content = _convert_user_parts(item, include_images=include_images)
            if not content and item.parts:
                content = "[images omitted]"
            if content:
                message_history.append(
                    ModelRequest(parts=[UserPromptPart(content=content)])
                )
            idx += 1
        elif item.role == "assistant":
            message_history.append(_convert_assistant_item(item))
            idx += 1
        elif item.role == "tool":
            tool_batch = [item]
            idx += 1
            while idx < len(history_items) and history_items[idx].role == "tool":
                tool_batch.append(history_items[idx])
                idx += 1
            message_history.append(
                _convert_tool_items(tool_batch, include_images=include_images)
            )
        else:
            raise ValueError(f"Unsupported item role {item.role!r} in Request")

    if has_final_user:
        final_content = _convert_user_parts(items[-1], include_images=include_images)
        user_prompt = final_content if final_content else "[images omitted]"

    return user_prompt, message_history
