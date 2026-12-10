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

"""Request-parameter overrides for the API planner."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pydantic_ai import ModelSettings
    from pydantic_ai.models import Model


@dataclass(frozen=True)
class ModelRequestOverrides:
    """Validated request-parameter overrides for API planner requests."""

    parallel_tool_calls: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    extra_body: dict[str, Any] | None = None
    omit_reasoning_effort: bool = False
    tool_choice: Literal["auto"] | None = None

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
        if self.extra_body is not None and "tool_choice" in self.extra_body:
            raise ValueError(
                "extra_body must not set 'tool_choice'; use top-level 'tool_choice' instead"
            )
        if not isinstance(self.omit_reasoning_effort, bool):
            raise ValueError("omit_reasoning_effort must be a boolean")
        if self.tool_choice is not None and self.tool_choice != "auto":
            raise ValueError(
                f"tool_choice must be 'auto' when set, got {self.tool_choice!r}"
            )


def parse_model_settings(
    raw: str | Mapping[str, Any] | None,
) -> ModelRequestOverrides | None:
    """Parse ``--model-settings`` from a JSON string, ``@file.json``, or mapping.

    Rejects unknown keys fail-closed and returns ``None`` when the input is
    absent, empty, or leaves every field at its default.
    """
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        data: Mapping[str, Any] = raw
    elif isinstance(raw, str):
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
                ) from exc
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--model-settings must be valid JSON: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("--model-settings must decode to a JSON object")
        data = parsed
    else:
        raise ValueError("model settings must be a JSON string, @path, or mapping")

    allowed = frozenset(item.name for item in fields(ModelRequestOverrides))
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(
            f"unknown model settings key(s): {', '.join(unknown)}; "
            f"allowed keys: {', '.join(sorted(allowed))}"
        )
    if not data:
        return None
    overrides = ModelRequestOverrides(**deepcopy(dict(data)))
    return None if overrides == ModelRequestOverrides() else overrides


def should_omit_reasoning_effort(
    reasoning_effort: str | None, overrides: ModelRequestOverrides | None
) -> bool:
    """Return whether ``reasoning_effort`` and ``Thinking`` should be omitted.

    Omits reasoning parameters when ``reasoning_effort`` is ``None``, when
    ``omit_reasoning_effort`` is set, when
    ``extra_body["chat_template_kwargs"]["enable_thinking"]`` is ``False``, or
    when ``reasoning_effort == "none"`` alongside ``chat_template_kwargs``.
    """
    if reasoning_effort is None:
        return True
    if overrides is None:
        return False
    if overrides.omit_reasoning_effort:
        return True
    if overrides.extra_body is not None:
        ctk = overrides.extra_body.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
            return True
        if (
            reasoning_effort == "none"
            and "chat_template_kwargs" in overrides.extra_body
        ):
            return True
    return False


def _settings_kwargs(overrides: ModelRequestOverrides | None) -> dict[str, Any]:
    if overrides is None:
        return {}
    kwargs: dict[str, Any] = {}
    for field_name in ("temperature", "top_p", "presence_penalty"):
        value = getattr(overrides, field_name)
        if value is not None:
            kwargs[field_name] = float(value)
    if overrides.seed is not None:
        kwargs["seed"] = overrides.seed
    if overrides.extra_body is not None:
        kwargs["extra_body"] = deepcopy(overrides.extra_body)
    return kwargs


def build_model_settings(
    model: Model,
    max_tokens: int,
    reasoning_effort: str | None = None,
    *,
    overrides: ModelRequestOverrides | None = None,
) -> ModelSettings:
    """Build provider-aware ``ModelSettings`` with optional request overrides."""
    from pydantic_ai import ModelSettings
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP

    effective_parallel_tool_calls = (
        True
        if overrides is None or overrides.parallel_tool_calls is None
        else overrides.parallel_tool_calls
    )
    extra_kwargs = _settings_kwargs(overrides)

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
