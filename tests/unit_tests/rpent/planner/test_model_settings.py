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

"""Unit tests for ModelRequestOverrides and provider-aware model settings."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from rpent.planner.model_settings import (
    ModelRequestOverrides,
    build_model_settings,
    extra_body_thinking_enabled,
    parse_model_settings,
    should_omit_reasoning_effort,
    should_omit_thinking,
    validate_reasoning_overrides,
)


def test_model_request_overrides_valid_values_and_validation_errors() -> None:
    valid = ModelRequestOverrides(
        parallel_tool_calls=False,
        temperature=0.2,
        top_p=0.95,
        presence_penalty=-0.5,
        seed=42,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        omit_reasoning_effort=True,
    )
    assert valid.parallel_tool_calls is False
    assert valid.temperature == 0.2
    assert valid.top_p == 0.95
    assert valid.presence_penalty == -0.5
    assert valid.seed == 42
    assert valid.omit_reasoning_effort is True

    with pytest.raises(ValueError, match="parallel_tool_calls"):
        ModelRequestOverrides(parallel_tool_calls="yes")  # type: ignore[arg-type]

    for field_name in ("temperature", "top_p", "presence_penalty"):
        with pytest.raises(ValueError, match=field_name):
            ModelRequestOverrides(**{field_name: True})  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=field_name):
            ModelRequestOverrides(**{field_name: math.nan})
        with pytest.raises(ValueError, match=field_name):
            ModelRequestOverrides(**{field_name: math.inf})
        with pytest.raises(ValueError, match=field_name):
            ModelRequestOverrides(**{field_name: "0.5"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="top_p"):
        ModelRequestOverrides(top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        ModelRequestOverrides(top_p=1.1)

    with pytest.raises(ValueError, match="seed"):
        ModelRequestOverrides(seed=True)
    with pytest.raises(ValueError, match="seed"):
        ModelRequestOverrides(seed=1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="extra_body"):
        ModelRequestOverrides(extra_body=["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="extra_body must not set 'tool_choice'"):
        ModelRequestOverrides(extra_body={"tool_choice": "none"})
    for reserved in (
        "tools",
        "functions",
        "parallel_tool_calls",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "presence_penalty",
        "seed",
    ):
        with pytest.raises(ValueError, match=f"extra_body must not set '{reserved}'"):
            ModelRequestOverrides(extra_body={reserved: 1})

    # Provider passthrough keys stay legal, including the ones the
    # reasoning heuristics read.
    passthrough = {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "reasoning_effort": "high",
    }
    assert ModelRequestOverrides(extra_body=passthrough).extra_body == passthrough

    with pytest.raises(ValueError, match="omit_reasoning_effort"):
        ModelRequestOverrides(omit_reasoning_effort=1)  # type: ignore[arg-type]


def test_parse_model_settings_json_file_mapping_and_fail_closed(
    tmp_path: Path,
) -> None:
    assert parse_model_settings(None) is None
    assert parse_model_settings({}) is None
    assert parse_model_settings("{}") is None
    assert parse_model_settings({"omit_reasoning_effort": False}) is None

    parsed_str = parse_model_settings(
        '{"temperature": 0.3, "seed": 7, "parallel_tool_calls": false}'
    )
    assert parsed_str == ModelRequestOverrides(
        temperature=0.3, seed=7, parallel_tool_calls=False
    )
    assert parse_model_settings(
        '{"temperature": 1, "top_p": 1, "presence_penalty": 0}'
    ) == ModelRequestOverrides(temperature=1.0, top_p=1.0, presence_penalty=0.0)

    settings_file = tmp_path / "model_settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "top_p": 0.8,
                "presence_penalty": 0.1,
                "extra_body": {"k": "v"},
            }
        ),
        encoding="utf-8",
    )
    parsed_file = parse_model_settings(f"@{settings_file}")
    assert parsed_file == ModelRequestOverrides(
        top_p=0.8,
        presence_penalty=0.1,
        extra_body={"k": "v"},
    )

    source_mapping: dict[str, Any] = {"extra_body": {"nested": {"a": 1}}}
    parsed_map = parse_model_settings(source_mapping)
    assert parsed_map is not None
    source_mapping["extra_body"]["nested"]["a"] = 999
    assert parsed_map.extra_body == {"nested": {"a": 1}}

    with pytest.raises(ValueError, match="must not be empty"):
        parse_model_settings("   ")
    with pytest.raises(ValueError, match="file not found"):
        parse_model_settings(f"@{tmp_path / 'missing.json'}")
    with pytest.raises(ValueError, match="must not be empty"):
        parse_model_settings("")
    bad_utf8 = tmp_path / "bad.json"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="failed to read"):
        parse_model_settings(f"@{bad_utf8}")
    with pytest.raises(ValueError, match="valid JSON"):
        parse_model_settings("{not valid json")
    with pytest.raises(ValueError, match="JSON object"):
        parse_model_settings("[1, 2, 3]")
    with pytest.raises(ValueError, match="unknown_key"):
        parse_model_settings({"unknown_key": 1})
    with pytest.raises(ValueError, match="extra_body must not set 'tool_choice'"):
        parse_model_settings({"extra_body": {"tool_choice": "none"}})
    with pytest.raises(ValueError, match="extra_body must not set 'tools'"):
        parse_model_settings({"extra_body": {"tools": []}})


def test_extra_body_thinking_enabled_reads_the_caller_object() -> None:
    """Omitting RPent's ``thinking`` is not the same as turning thinking off."""
    assert extra_body_thinking_enabled(None) is False
    assert extra_body_thinking_enabled(ModelRequestOverrides()) is False
    assert (
        extra_body_thinking_enabled(
            ModelRequestOverrides(extra_body={"chat_template_kwargs": {}})
        )
        is False
    )
    assert (
        extra_body_thinking_enabled(
            ModelRequestOverrides(
                extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}}
            )
        )
        is True
    )
    assert (
        extra_body_thinking_enabled(
            ModelRequestOverrides(extra_body={"thinking": {"type": "disabled"}})
        )
        is False
    )
    assert (
        extra_body_thinking_enabled(
            ModelRequestOverrides(extra_body={"thinking": {"budget_tokens": 1024}})
        )
        is False
    )
    # RPent still omits its own thinking parameter for a caller-supplied object.
    assert (
        should_omit_thinking(
            "high",
            ModelRequestOverrides(
                extra_body={"thinking": {"type": "disabled", "budget_tokens": 0}}
            ),
        )
        is True
    )


def test_reasoning_omission_and_conflict_validation() -> None:
    assert should_omit_reasoning_effort(None, None) is True
    assert should_omit_reasoning_effort("high", None) is False
    assert (
        should_omit_reasoning_effort(
            "high", ModelRequestOverrides(omit_reasoning_effort=True)
        )
        is True
    )
    assert (
        should_omit_reasoning_effort(
            "high",
            ModelRequestOverrides(
                extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            ),
        )
        is True
    )
    assert (
        should_omit_reasoning_effort(
            "high",
            ModelRequestOverrides(extra_body={"thinking": {"type": "disabled"}}),
        )
        is True
    )
    assert (
        should_omit_reasoning_effort(
            "none",
            ModelRequestOverrides(
                extra_body={"chat_template_kwargs": {"enable_thinking": True}}
            ),
        )
        is True
    )
    assert (
        should_omit_thinking(
            "high",
            ModelRequestOverrides(
                extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}}
            ),
        )
        is True
    )

    # Matching extra_body.reasoning_effort is allowed.
    validate_reasoning_overrides(
        "medium", ModelRequestOverrides(extra_body={"reasoning_effort": "medium"})
    )

    with pytest.raises(ValueError, match="conflicts with --reasoning-effort"):
        validate_reasoning_overrides(
            "high", ModelRequestOverrides(extra_body={"reasoning_effort": "low"})
        )
    with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
        validate_reasoning_overrides(
            "high",
            ModelRequestOverrides(
                omit_reasoning_effort=True,
                extra_body={"reasoning_effort": "high"},
            ),
        )


def test_build_model_settings_applies_overrides_across_providers() -> None:
    openai_model = OpenAIChatModel(
        "qwen3",
        provider=OpenAIProvider(
            api_key="test-key", base_url="http://127.0.0.1:8000/v1"
        ),
    )
    overrides = ModelRequestOverrides(
        parallel_tool_calls=False,
        temperature=0.6,
        top_p=0.95,
        presence_penalty=0.5,
        seed=123,
        omit_reasoning_effort=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    openai_settings = build_model_settings(
        openai_model,
        4096,
        "high",
        overrides=overrides,
    )
    assert openai_settings["max_tokens"] == 4096
    assert openai_settings["parallel_tool_calls"] is False
    assert openai_settings["temperature"] == 0.6
    assert openai_settings["top_p"] == 0.95
    assert openai_settings["presence_penalty"] == 0.5
    assert openai_settings["seed"] == 123
    assert openai_settings["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": True}
    }
    assert "openai_reasoning_effort" not in openai_settings

    # Without omit_reasoning_effort, openai_reasoning_effort is preserved.
    openai_default = build_model_settings(openai_model, 2048, "medium")
    assert openai_default["parallel_tool_calls"] is True
    assert openai_default["openai_reasoning_effort"] == "medium"

    parallel_enabled = build_model_settings(
        openai_model,
        2048,
        "medium",
        overrides=ModelRequestOverrides(parallel_tool_calls=True),
    )
    assert parallel_enabled["parallel_tool_calls"] is True

    # A matching extra_body.reasoning_effort is sent once, not injected again.
    openai_extra = build_model_settings(
        openai_model,
        2048,
        "medium",
        overrides=ModelRequestOverrides(extra_body={"reasoning_effort": "medium"}),
    )
    assert "openai_reasoning_effort" not in openai_extra
    assert openai_extra["extra_body"] == {"reasoning_effort": "medium"}

    anthropic_model = AnthropicModel(
        "claude-sonnet-4-5",
        provider=AnthropicProvider(api_key="test-key"),
    )
    anthropic_settings = build_model_settings(
        anthropic_model,
        4096,
        "high",
        overrides=ModelRequestOverrides(temperature=0.4, parallel_tool_calls=False),
    )
    assert anthropic_settings["max_tokens"] == 4096
    assert anthropic_settings["parallel_tool_calls"] is False
    assert anthropic_settings["temperature"] == 0.4
    assert anthropic_settings["anthropic_cache_instructions"] is True
    assert anthropic_settings["anthropic_cache_tool_definitions"] is True
    assert anthropic_settings["anthropic_cache_messages"] is True


def test_build_model_settings_generic_model_fallback() -> None:
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    model = FunctionModel(
        lambda _messages, _info: ModelResponse(parts=[TextPart("ok")])
    )
    settings = build_model_settings(
        model,
        1024,
        "high",
        overrides=ModelRequestOverrides(
            temperature=0.3,
            parallel_tool_calls=False,
            extra_body={"top_k": 5},
        ),
    )
    assert settings["max_tokens"] == 1024
    assert settings["parallel_tool_calls"] is False
    assert settings["temperature"] == 0.3
    assert settings["extra_body"] == {"top_k": 5}
    assert "openai_reasoning_effort" not in settings

    default_settings = build_model_settings(model, 2048)
    assert default_settings["parallel_tool_calls"] is True


def test_anthropic_extra_body_thinking_budget_must_be_below_max_tokens() -> None:
    model = AnthropicModel(
        "claude-sonnet-4-5",
        provider=AnthropicProvider(api_key="test-key"),
    )
    too_large = ModelRequestOverrides(
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2048}}
    )
    with pytest.raises(
        ValueError,
        match=r"budget_tokens must be less than max_tokens.*2048 >= 1024",
    ):
        build_model_settings(model, 1024, "high", overrides=too_large)
    equal = ModelRequestOverrides(
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}}
    )
    with pytest.raises(ValueError, match="budget_tokens must be less than max_tokens"):
        build_model_settings(model, 1024, "high", overrides=equal)

    fits = ModelRequestOverrides(
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}}
    )
    settings = build_model_settings(model, 2048, "high", overrides=fits)
    assert settings["max_tokens"] == 2048
    assert settings["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 1024}
    }

    disabled = ModelRequestOverrides(
        extra_body={"thinking": {"type": "disabled", "budget_tokens": 4096}}
    )
    assert build_model_settings(model, 1024, "high", overrides=disabled)[
        "extra_body"
    ] == {"thinking": {"type": "disabled", "budget_tokens": 4096}}

    for invalid_budget in ("1024", True, float("nan")):
        malformed = ModelRequestOverrides(
            extra_body={
                "thinking": {"type": "enabled", "budget_tokens": invalid_budget}
            }
        )
        with pytest.raises(ValueError, match="budget_tokens must be a finite number"):
            build_model_settings(model, 1024, "high", overrides=malformed)


def test_anthropic_rejects_unsupported_overrides_and_keeps_extra_body() -> None:
    """Anthropic has no presence_penalty or seed; reject instead of dropping."""
    import httpx2
    from pydantic_ai.messages import ModelRequest, UserPromptPart
    from pydantic_ai.models import ModelRequestParameters

    bodies: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    model = AnthropicModel(
        "claude-sonnet-4-5",
        provider=AnthropicProvider(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ),
    )
    with pytest.raises(ValueError, match="presence_penalty or seed"):
        build_model_settings(
            model,
            1024,
            "high",
            overrides=ModelRequestOverrides(presence_penalty=0.5),
        )
    with pytest.raises(ValueError, match="presence_penalty or seed"):
        build_model_settings(
            model,
            1024,
            "high",
            overrides=ModelRequestOverrides(seed=7),
        )

    settings = build_model_settings(
        model,
        1024,
        "high",
        overrides=ModelRequestOverrides(extra_body={"top_k": 20}),
    )
    asyncio.run(
        model.request(
            [ModelRequest(parts=[UserPromptPart(content="hello")])],
            settings,
            ModelRequestParameters(),
        )
    )

    (body,) = bodies
    assert body["max_tokens"] == 1024
    assert body["top_k"] == 20
    assert "presence_penalty" not in body
    assert "seed" not in body
