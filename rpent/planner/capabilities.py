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

"""Reusable Pydantic AI capabilities and model-settings helpers for API planners."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    RunContext,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ImageUrl,
    ModelMessage,
    RetryPromptPart,
    SystemPromptPart,
    TextContent,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters

OMITTED_IMAGE_PLACEHOLDER = "[Earlier image omitted.]"


class InputTokenBudgetExceeded(Exception):
    """Raised before a model request when estimated input tokens exceed budget."""

    def __init__(self, *, estimated_tokens: int, limit: int) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        super().__init__(
            f"token_window_exceeded: estimated_input_tokens={estimated_tokens} "
            f"limit={limit}"
        )


def _is_image_item(value: Any) -> bool:
    if isinstance(value, ImageUrl):
        return True
    if isinstance(value, BinaryContent):
        media_type = getattr(value, "media_type", "") or ""
        return media_type.startswith("image/")
    return False


def _contains_image(value: Any) -> bool:
    if _is_image_item(value):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_image(item) for item in value)
    return False


def _replace_images(value: Any, placeholder: str) -> Any:
    if _is_image_item(value):
        return placeholder
    if isinstance(value, list):
        return [_replace_images(item, placeholder) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_images(item, placeholder) for item in value)
    return value


def _message_has_image(message: ModelMessage) -> bool:
    if not isinstance(message, ModelRequest):
        return False
    for part in message.parts:
        if isinstance(part, (ToolReturnPart, UserPromptPart)) and _contains_image(
            part.content
        ):
            return True
    return False


def _strip_message_images(message: ModelRequest, placeholder: str) -> ModelRequest:
    new_parts = []
    changed = False
    for part in message.parts:
        if isinstance(part, (ToolReturnPart, UserPromptPart)) and _contains_image(
            part.content
        ):
            new_parts.append(
                replace(part, content=_replace_images(part.content, placeholder))
            )
            changed = True
        else:
            new_parts.append(part)
    return replace(message, parts=new_parts) if changed else message


def trim_older_images(
    messages: Sequence[ModelMessage],
    *,
    keep_recent: int,
    placeholder: str = OMITTED_IMAGE_PLACEHOLDER,
) -> list[ModelMessage]:
    """Keep images in the newest ``keep_recent`` image-bearing request messages.

    Earlier images are replaced with ``placeholder`` while preserving all code,
    tool calls, and text feedback. Input message objects are never mutated.
    """
    if type(keep_recent) is not int or keep_recent < 1:
        raise ValueError("keep_recent_images must be a positive integer")
    image_indices = [
        index for index, message in enumerate(messages) if _message_has_image(message)
    ]
    if len(image_indices) <= keep_recent:
        return list(messages)
    keep_set = set(image_indices[-keep_recent:])
    trimmed: list[ModelMessage] = []
    for index, message in enumerate(messages):
        if (
            isinstance(message, ModelRequest)
            and index not in keep_set
            and _message_has_image(message)
        ):
            trimmed.append(_strip_message_images(message, placeholder))
        else:
            trimmed.append(message)
    return trimmed


@dataclass
class KeepRecentImages(AbstractCapability[Any]):
    """Trim images from older ``ModelRequest`` messages before each model request.

    Counts actual image-bearing ``ModelRequest`` messages (covering both inline
    ``ToolReturnPart`` images and sibling ``UserPromptPart`` images from
    ``ToolReturn(content=...)``) so text-only or error cells do not evict the
    latest valid scene observation.
    """

    keep_recent: int
    placeholder: str = OMITTED_IMAGE_PLACEHOLDER

    def __post_init__(self) -> None:
        if type(self.keep_recent) is not int or self.keep_recent < 1:
            raise ValueError("keep_recent_images must be a positive integer")

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        trimmed = trim_older_images(
            request_context.messages,
            keep_recent=self.keep_recent,
            placeholder=self.placeholder,
        )
        return replace(request_context, messages=trimmed)


def _collect_content_text(value: Any, parts: list[str]) -> None:
    if value is None or _is_image_item(value) or isinstance(value, BinaryContent):
        return
    if isinstance(value, str):
        parts.append(value)
    elif isinstance(value, TextContent):
        parts.append(value.content)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_content_text(item, parts)
    else:
        parts.append(json.dumps(value, ensure_ascii=False, default=str))


def estimate_request_input_tokens(
    messages: Sequence[ModelMessage],
    *,
    model_request_parameters: ModelRequestParameters | None = None,
) -> int:
    """Estimate input tokens as total UTF-8 text/tool-call bytes ``// 3``.

    Matches XR3's pre-request text budget estimator: counts system/instruction
    text, user text, tool-return text/JSON, assistant text/thinking, and
    serialized tool-call payloads while excluding binary image payloads.
    """
    text_parts: list[str] = []
    if model_request_parameters is not None:
        instruction_parts = getattr(model_request_parameters, "instruction_parts", None)
        if instruction_parts:
            for item in instruction_parts:
                content = getattr(item, "content", None)
                if isinstance(content, str) and content:
                    text_parts.append(content)

    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    if part.content:
                        text_parts.append(part.content)
                elif isinstance(part, (UserPromptPart, ToolReturnPart)):
                    _collect_content_text(part.content, text_parts)
                elif isinstance(part, RetryPromptPart):
                    _collect_content_text(part.content, text_parts)
        elif isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, (TextPart, ThinkingPart)):
                    if part.content:
                        text_parts.append(part.content)
                elif isinstance(part, ToolCallPart):
                    args = part.args
                    if isinstance(args, str):
                        args_text = args
                    else:
                        args_text = json.dumps(args, ensure_ascii=False, default=str)
                    text_parts.append(
                        json.dumps(
                            {"name": part.tool_name, "arguments": args_text},
                            ensure_ascii=False,
                        )
                    )

    return sum(len(part.encode("utf-8")) for part in text_parts) // 3


@dataclass
class InputTokenBudget(AbstractCapability[Any]):
    """Fail closed before a model request when estimated input tokens exceed budget."""

    max_input_tokens: int

    def __post_init__(self) -> None:
        if type(self.max_input_tokens) is not int or self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        estimated = estimate_request_input_tokens(
            request_context.messages,
            model_request_parameters=request_context.model_request_parameters,
        )
        if estimated > self.max_input_tokens:
            raise InputTokenBudgetExceeded(
                estimated_tokens=estimated, limit=self.max_input_tokens
            )
        return request_context


@dataclass(frozen=True)
class ModelRequestOverrides:
    """Provider-agnostic request overrides for API and OpenAI-compatible servers."""

    parallel_tool_calls: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    extra_body: dict[str, Any] | None = None
    omit_reasoning_effort: bool = False

    def __post_init__(self) -> None:
        if self.parallel_tool_calls is not None and not isinstance(
            self.parallel_tool_calls, bool
        ):
            raise ValueError("parallel_tool_calls must be a boolean or None")
        for field_name in ("temperature", "top_p", "presence_penalty"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{field_name} must be a finite number")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.extra_body is not None and not isinstance(self.extra_body, dict):
            raise ValueError("extra_body must be a JSON object (dict)")
        if not isinstance(self.omit_reasoning_effort, bool):
            raise ValueError("omit_reasoning_effort must be a boolean")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ModelRequestOverrides | None:
        """Build validated overrides from a JSON-compatible mapping.

        Rejects unknown keys fail-closed. Returns ``None`` when ``data`` is
        empty or leaves every field at its default.
        """
        if not isinstance(data, Mapping):
            raise ValueError("model settings must be a JSON object")
        allowed = frozenset(
            {
                "parallel_tool_calls",
                "temperature",
                "top_p",
                "presence_penalty",
                "seed",
                "extra_body",
                "omit_reasoning_effort",
            }
        )
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(
                f"unknown model settings key(s): {', '.join(unknown)}; "
                f"allowed keys: {', '.join(sorted(allowed))}"
            )
        if not data:
            return None
        overrides = cls(
            parallel_tool_calls=data.get("parallel_tool_calls"),
            temperature=data.get("temperature"),
            top_p=data.get("top_p"),
            presence_penalty=data.get("presence_penalty"),
            seed=data.get("seed"),
            extra_body=deepcopy(data["extra_body"])
            if data.get("extra_body") is not None
            else None,
            omit_reasoning_effort=data.get("omit_reasoning_effort", False),
        )
        if (
            overrides.parallel_tool_calls is None
            and overrides.temperature is None
            and overrides.top_p is None
            and overrides.presence_penalty is None
            and overrides.seed is None
            and overrides.extra_body is None
            and not overrides.omit_reasoning_effort
        ):
            return None
        return overrides

    def to_settings_kwargs(self) -> dict[str, Any]:
        """Return non-None ``ModelSettings`` fields copied safely for one request."""
        kwargs: dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = float(self.temperature)
        if self.top_p is not None:
            kwargs["top_p"] = float(self.top_p)
        if self.presence_penalty is not None:
            kwargs["presence_penalty"] = float(self.presence_penalty)
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.extra_body is not None:
            kwargs["extra_body"] = deepcopy(self.extra_body)
        return kwargs


def parse_model_settings(
    raw: str | Mapping[str, Any] | None,
) -> ModelRequestOverrides | None:
    """Parse ``--model-settings`` from a mapping, JSON string, or ``@file.json``."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return ModelRequestOverrides.from_mapping(raw)
    if not isinstance(raw, str):
        raise ValueError("model settings must be a JSON string, @path, or mapping")
    text = raw.strip()
    if not text:
        raise ValueError("--model-settings must not be empty")
    if text.startswith("@"):
        path = Path(text[1:]).expanduser()
        if not path.is_file():
            raise ValueError(f"--model-settings file not found: {path}")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(
                f"failed to read --model-settings file {path}: {exc}"
            ) from None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--model-settings must be valid JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise ValueError("--model-settings must decode to a JSON object")
    return ModelRequestOverrides.from_mapping(parsed)


def should_omit_reasoning_effort(
    reasoning_effort: str | None, overrides: ModelRequestOverrides | None
) -> bool:
    """Whether ``reasoning_effort`` / ``Thinking`` should be omitted from requests.

    Preserves existing behavior when ``overrides`` is absent or default, while
    allowing explicit omission (``omit_reasoning_effort=True`` or
    ``reasoning_effort=None``) and preventing conflicting ``reasoning_effort``
    alongside ``extra_body["chat_template_kwargs"]`` when effort is ``"none"``.
    """
    if reasoning_effort is None:
        return True
    if overrides is None:
        return False
    if overrides.omit_reasoning_effort:
        return True
    if isinstance(overrides.extra_body, dict):
        ctk = overrides.extra_body.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
            return True
        if (
            reasoning_effort == "none"
            and "chat_template_kwargs" in overrides.extra_body
        ):
            return True
    return False


def build_model_settings(
    model: Model,
    max_tokens: int,
    reasoning_effort: str | None = None,
    *,
    parallel_tool_calls: bool = True,
    overrides: ModelRequestOverrides | None = None,
) -> ModelSettings:
    """Build provider-aware ``ModelSettings`` with optional generic overrides."""
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP

    effective_parallel_tool_calls = (
        parallel_tool_calls
        if overrides is None or overrides.parallel_tool_calls is None
        else overrides.parallel_tool_calls
    )
    extra_kwargs = overrides.to_settings_kwargs() if overrides is not None else {}

    if isinstance(model, AnthropicModel):
        return AnthropicModelSettings(
            max_tokens=max_tokens,
            parallel_tool_calls=effective_parallel_tool_calls,
            anthropic_cache_instructions=True,
            anthropic_cache_tool_definitions=True,
            anthropic_cache_messages=True,
            **extra_kwargs,
        )
    if isinstance(model, OpenAIChatModel):
        openai_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "parallel_tool_calls": effective_parallel_tool_calls,
            **extra_kwargs,
        }
        if not should_omit_reasoning_effort(reasoning_effort, overrides):
            assert reasoning_effort is not None
            openai_kwargs["openai_reasoning_effort"] = OPENAI_REASONING_EFFORT_MAP.get(
                reasoning_effort, reasoning_effort
            )
        return OpenAIChatModelSettings(**openai_kwargs)
    return ModelSettings(
        max_tokens=max_tokens,
        parallel_tool_calls=effective_parallel_tool_calls,
        **extra_kwargs,
    )
