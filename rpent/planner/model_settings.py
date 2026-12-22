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
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

if TYPE_CHECKING:
    from pydantic_ai import ModelSettings
    from pydantic_ai.models import Model


#: ``extra_body`` keys that would shadow a request parameter RPent owns.
_RESERVED_EXTRA_BODY_KEYS = (
    "tool_choice",
    "tools",
    "functions",
    "parallel_tool_calls",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "presence_penalty",
    "seed",
)


class ModelRequestOverrides(BaseModel):
    """Validated request-parameter overrides for API planner requests."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    parallel_tool_calls: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    extra_body: dict[str, Any] | None = None
    omit_reasoning_effort: bool = False

    @field_validator("temperature", "top_p", "presence_penalty", mode="before")
    @classmethod
    def _coerce_numeric(cls, v: Any) -> Any:
        # JSON writes ``1`` rather than ``1.0``; accept it while still rejecting
        # booleans and strings under ``strict=True``.
        if isinstance(v, int) and not isinstance(v, bool):
            return float(v)
        return v

    @field_validator("temperature", "top_p", "presence_penalty")
    @classmethod
    def _check_finite(cls, v: float | None, info: ValidationInfo) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"{info.field_name} must be a finite number")
        return v

    @field_validator("top_p")
    @classmethod
    def _check_top_p(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 < v <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        return v

    @field_validator("extra_body")
    @classmethod
    def _check_extra_body(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is None:
            return v
        reserved = [key for key in _RESERVED_EXTRA_BODY_KEYS if key in v]
        if reserved:
            raise ValueError(
                "extra_body must not set "
                + ", ".join(repr(key) for key in reserved)
                + "; the API planner owns tool selection, sampling, and request limits"
            )
        return v


def model_settings_planner_error(planner: str) -> str:
    """Return the rejection message shared by every non-``api`` planner gate."""
    return (
        "--model-settings applies to the 'api' planner only; "
        f"{planner} does not accept API request overrides"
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
            except (OSError, UnicodeDecodeError) as exc:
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

    if not data:
        return None
    overrides = ModelRequestOverrides.model_validate(deepcopy(dict(data)))
    return None if overrides == ModelRequestOverrides() else overrides


def _extra_body_thinking_type(extra_body: Mapping[str, Any] | None) -> str | None:
    if not isinstance(extra_body, Mapping):
        return None
    thinking = extra_body.get("thinking")
    if not isinstance(thinking, Mapping):
        return None
    thinking_type = thinking.get("type")
    if not isinstance(thinking_type, str):
        return None
    return thinking_type.strip().lower()


def _validate_anthropic_thinking_budget(
    overrides: ModelRequestOverrides | None, max_tokens: int
) -> None:
    """Reject an Anthropic thinking budget that does not fit in ``max_tokens``."""
    if overrides is None or overrides.extra_body is None:
        return
    if _extra_body_thinking_type(overrides.extra_body) == "disabled":
        return
    thinking = overrides.extra_body.get("thinking")
    if not isinstance(thinking, Mapping) or "budget_tokens" not in thinking:
        return
    budget_tokens = thinking["budget_tokens"]
    if (
        isinstance(budget_tokens, bool)
        or not isinstance(budget_tokens, (int, float))
        or not math.isfinite(budget_tokens)
    ):
        raise ValueError(
            "extra_body.thinking.budget_tokens must be a finite number "
            "for Anthropic models"
        )
    if budget_tokens >= max_tokens:
        raise ValueError(
            "extra_body.thinking.budget_tokens must be less than max_tokens "
            f"for Anthropic models ({budget_tokens} >= {max_tokens})"
        )


def should_omit_reasoning_effort(
    reasoning_effort: str | None, overrides: ModelRequestOverrides | None
) -> bool:
    """Return whether ``reasoning_effort`` and ``Thinking`` should be omitted.

    Omits reasoning parameters when ``reasoning_effort`` is ``None``, when
    ``omit_reasoning_effort`` is set, when
    ``extra_body["chat_template_kwargs"]["enable_thinking"]`` is ``False``,
    when ``extra_body["thinking"]["type"]`` is ``"disabled"``, or when
    ``--reasoning-effort none`` runs alongside either ``chat_template_kwargs``
    or ``thinking``.
    """
    if reasoning_effort is None:
        return True
    if overrides is None:
        return False
    if overrides.omit_reasoning_effort:
        return True
    if overrides.extra_body is not None:
        ctk = overrides.extra_body.get("chat_template_kwargs")
        if isinstance(ctk, Mapping) and ctk.get("enable_thinking") is False:
            return True
        if _extra_body_thinking_type(overrides.extra_body) == "disabled":
            return True
        if reasoning_effort == "none" and (
            "chat_template_kwargs" in overrides.extra_body
            or "thinking" in overrides.extra_body
        ):
            return True
    return False


def should_omit_thinking(
    reasoning_effort: str | None, overrides: ModelRequestOverrides | None
) -> bool:
    """Return whether RPent should write its own ``Thinking`` / ``thinking``.

    True whenever ``extra_body`` carries a ``thinking`` object, whatever its
    type: RPent never writes a second ``thinking`` value on top of the
    caller's. Use :func:`extra_body_thinking_enabled` to ask whether extended
    thinking is actually on.
    """
    if should_omit_reasoning_effort(reasoning_effort, overrides):
        return True
    return (
        overrides is not None
        and overrides.extra_body is not None
        and "thinking" in overrides.extra_body
    )


def extra_body_thinking_enabled(overrides: ModelRequestOverrides | None) -> bool:
    """Return whether the caller's ``extra_body`` turns extended thinking on.

    A caller-supplied ``extra_body["thinking"]`` object reaches the provider
    unchanged, so the value drives ``tool_choice`` independently of whether
    RPent writes its own ``thinking`` parameter. Only a ``type`` of
    ``"disabled"`` counts as thinking being off.
    """
    if overrides is None or overrides.extra_body is None:
        return False
    thinking_type = _extra_body_thinking_type(overrides.extra_body)
    return thinking_type is not None and thinking_type != "disabled"


def validate_reasoning_overrides(
    reasoning_effort: str | None,
    overrides: ModelRequestOverrides | None,
) -> None:
    """Reject conflicting ``extra_body.reasoning_effort`` and ``--reasoning-effort``."""
    if overrides is None or overrides.extra_body is None:
        return
    if "reasoning_effort" not in overrides.extra_body:
        return
    if should_omit_reasoning_effort(reasoning_effort, overrides):
        raise ValueError(
            "extra_body.reasoning_effort conflicts with omitted reasoning_effort"
        )
    extra_effort = overrides.extra_body.get("reasoning_effort")
    if extra_effort != reasoning_effort:
        raise ValueError(
            "extra_body.reasoning_effort conflicts with --reasoning-effort "
            f"({extra_effort!r} != {reasoning_effort!r})"
        )


def validate_stateless_overrides(
    overrides: ModelRequestOverrides | None,
) -> None:
    """Reject overrides incompatible with the stateless single-cell protocol."""
    if overrides is not None and overrides.parallel_tool_calls:
        raise ValueError(
            "parallel_tool_calls=True is not supported by the stateless API "
            "planner: each decision accepts at most one python submission, "
            "so parallel tool calls drop submissions and consume repair attempts"
        )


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

    validate_reasoning_overrides(reasoning_effort, overrides)
    effective_parallel_tool_calls = (
        True
        if overrides is None or overrides.parallel_tool_calls is None
        else overrides.parallel_tool_calls
    )
    extra_kwargs = _settings_kwargs(overrides)
    omit_reasoning = should_omit_reasoning_effort(reasoning_effort, overrides)

    if isinstance(model, AnthropicModel):
        if overrides is not None and (
            overrides.presence_penalty is not None or overrides.seed is not None
        ):
            raise ValueError("Anthropic models do not support presence_penalty or seed")
        _validate_anthropic_thinking_budget(overrides, max_tokens)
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
        if (
            not omit_reasoning
            and reasoning_effort is not None
            and not (
                overrides is not None
                and overrides.extra_body is not None
                and "reasoning_effort" in overrides.extra_body
            )
        ):
            # ``should_omit_reasoning_effort`` omits a ``None`` effort, and a
            # matching ``extra_body.reasoning_effort`` is already sent once
            # through ``extra_body``.
            openai_kwargs["openai_reasoning_effort"] = OPENAI_REASONING_EFFORT_MAP.get(
                reasoning_effort, reasoning_effort
            )
        return OpenAIChatModelSettings(**openai_kwargs)
    return ModelSettings(
        max_tokens=max_tokens,
        parallel_tool_calls=effective_parallel_tool_calls,
        **extra_kwargs,
    )
