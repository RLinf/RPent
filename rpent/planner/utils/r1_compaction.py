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


"""Apply the episode recorder's R1 history policy to native Pydantic AI messages."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pydantic_ai import BinaryContent, ModelRequestNode, RunContext, ThinkingPart
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext

from rpent.r1.compaction import (
    IMAGE_OMITTED,
    R1_CONTEXT,
    compact_history,
    context_overflow,
    estimate_logical_tokens,
    next_prompt_tokens,
)
from rpent.r1.messages import (
    LogicalMessage,
    assistant_message,
    count_image_tokens,
    tool_return_message,
)


def response_tool_calls(message: ModelResponse) -> list[dict[str, Any]]:
    """Keep the original argument string for both validation and token accounting."""
    return [
        {
            "id": call.tool_call_id,
            "type": "function",
            "function": {
                "name": call.tool_name,
                "arguments": call.args
                if isinstance(call.args, str)
                else call.args_as_json_str(),
            },
        }
        for call in message.tool_calls
    ]


def _units(message: ModelMessage, *, opening: bool) -> list[LogicalMessage]:
    """Count an opening or response once and each parallel tool result separately."""
    if isinstance(message, ModelResponse):
        return [
            assistant_message(
                content=message.text,
                reasoning_content=message.thinking,
                tool_calls=response_tool_calls(message),
            )
        ]
    units = []
    for part in message.parts:
        if isinstance(part, RetryPromptPart):
            units.append(LogicalMessage("retry", ({"content": part.model_response()},)))
            continue
        items = (
            part.content if isinstance(part.content, (list, tuple)) else [part.content]
        )
        images = tuple(
            item.data
            for item in items
            if isinstance(item, BinaryContent) and item.is_image
        )
        if isinstance(part, ToolReturnPart):
            text = "\n".join(
                str(item) for item in items if not isinstance(item, BinaryContent)
            )
            units.append(
                tool_return_message(
                    tool_name=part.tool_name,
                    tool_call_id=part.tool_call_id,
                    text=text,
                    images=images,
                )
            )
        else:
            content = [
                {"type": "image_url"}
                if isinstance(item, BinaryContent)
                else {"type": "text", "text": str(item)}
                for item in items
            ]
            units.append(
                LogicalMessage(
                    "user",
                    ({"content": content},),
                    images=images,
                    image_tokens=sum(map(count_image_tokens, images)),
                )
            )
    if opening:
        return [
            LogicalMessage(
                "opening",
                tuple(w for unit in units for w in unit.wire),
                images=tuple(im for unit in units for im in unit.images),
                image_tokens=sum(unit.image_tokens for unit in units),
            )
        ]
    return units


def _without_images(
    part: ToolReturnPart | UserPromptPart,
) -> ToolReturnPart | UserPromptPart:
    content = [
        IMAGE_OMITTED if isinstance(item, BinaryContent) and item.is_image else item
        for item in (
            part.content if isinstance(part.content, (list, tuple)) else [part.content]
        )
    ]
    return replace(part, content=content)


def _apply(
    messages: list[ModelMessage],
    groups: list[list[LogicalMessage]],
    kept: dict[int, LogicalMessage],
) -> list[ModelMessage]:
    """Edit only affected parts, preserving SDK metadata and the original transcript."""
    result = []
    index = 0
    for msg, group in zip(messages, groups, strict=True):
        start = index
        index += len(group)
        if not start or not group:
            result.append(msg)
        elif isinstance(msg, ModelResponse):
            if start in kept:
                if kept[start] is not group[0]:
                    msg = replace(
                        msg,
                        parts=[p for p in msg.parts if not isinstance(p, ThinkingPart)],
                    )
                result.append(msg)
        else:
            parts = [
                part if kept[i] is group[i - start] else _without_images(part)
                for i, part in enumerate(msg.parts, start)
                if i in kept
            ]
            if parts:
                result.append(replace(msg, parts=parts))
    return result


class R1Compaction(AbstractCapability):
    """Prune context before inference and retry a rejected prompt at most once."""

    def __init__(self, *, context_window: int | None, max_tokens: int):
        self.window = (
            context_window if context_window is not None else R1_CONTEXT.context_window
        )
        self.prompt_limit = self.window - max_tokens
        self._retry: ModelRequest | None = None
        self._forced = False

    def _compact(self, request: ModelRequestContext, *, force: bool) -> None:
        messages = request.messages
        latest = _units(messages[-1], opening=len(messages) == 1)
        last_usage = 0
        if len(messages) >= 2 and isinstance(messages[-2], ModelResponse):
            usage = messages[-2].usage
            if usage.input_tokens:
                last_usage = usage.total_tokens
                # Rounding the delta alone gives an upper bound. Avoid re-reading
                # old images on the common path below both thresholds.
                if not force and last_usage + estimate_logical_tokens(latest) <= min(
                    R1_CONTEXT.token_trigger, self.prompt_limit
                ):
                    return
        groups = [_units(m, opening=i == 0) for i, m in enumerate(messages[:-1])]
        groups.append(latest)
        units = [unit for group in groups for unit in group]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_json_schema,
                },
            }
            for t in request.model_request_parameters.tool_defs.values()
        ]
        tokens = next_prompt_tokens(units, tools, last_usage)
        if not force:
            kept = compact_history(
                units, R1_CONTEXT, current_tokens=tokens, tools=tools
            )
            if kept is not None:
                request.messages = _apply(messages, groups, kept)
                if (
                    estimate_logical_tokens(list(kept.values()), tools)
                    > self.prompt_limit
                ):
                    self._compact(request, force=True)
                return
            if tokens <= self.prompt_limit:
                return
        self._forced = True
        kept = compact_history(
            units, R1_CONTEXT, current_tokens=self.window, tools=tools, force=True
        )
        if (
            kept is None
            or estimate_logical_tokens(list(kept.values()), tools) > self.prompt_limit
        ):
            raise UnexpectedModelBehavior(
                "R1 context_length_exceeded after forced compaction"
            )
        request.messages = _apply(messages, groups, kept)

    async def before_model_request(
        self, ctx: RunContext, request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self._forced = False
        self._compact(
            request_context, force=request_context.messages[-1] is self._retry
        )
        self._retry = None
        return request_context

    async def on_node_run_error(
        self, ctx: RunContext, *, node: AgentNode, error: Exception
    ) -> NodeResult:
        # Streaming providers can reject the request as the first event is read.
        # Retry the model node only, without executing its tools a second time.
        if (
            isinstance(node, ModelRequestNode)
            and isinstance(error, ModelHTTPError)
            and error.status_code == 400
            and not self._forced
            and context_overflow(error.body)
        ):
            # The streaming SDK records an empty response even for HTTP 400.
            if isinstance(ctx.messages[-1], ModelResponse):
                if ctx.messages[-1].parts:
                    raise error
                ctx.messages.pop()
            self._retry = ctx.messages.pop()
            return ModelRequestNode(request=self._retry)
        raise error
