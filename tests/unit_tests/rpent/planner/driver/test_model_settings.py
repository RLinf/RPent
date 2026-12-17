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

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from rpent.planner.model_settings import (
    ModelRequestOverrides,
    build_model_settings,
    parse_model_settings,
    should_omit_reasoning_effort,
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
        tool_choice="auto",
    )
    assert valid.parallel_tool_calls is False
    assert valid.temperature == 0.2
    assert valid.top_p == 0.95
    assert valid.presence_penalty == -0.5
    assert valid.seed == 42
    assert valid.omit_reasoning_effort is True
    assert valid.tool_choice == "auto"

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

    with pytest.raises(ValueError, match="tool_choice"):
        ModelRequestOverrides(extra_body={"tool_choice": "auto"})

    with pytest.raises(ValueError, match="omit_reasoning_effort"):
        ModelRequestOverrides(omit_reasoning_effort=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tool_choice"):
        ModelRequestOverrides(tool_choice="required")  # type: ignore[arg-type]


def test_parse_model_settings_json_file_mapping_and_fail_closed(
    tmp_path: Path,
) -> None:
    assert parse_model_settings(None) is None
    assert parse_model_settings({}) is None
    assert parse_model_settings("{}") is None
    assert parse_model_settings({"omit_reasoning_effort": False}) is None

    # JSON string parsing.
    parsed_str = parse_model_settings(
        '{"temperature": 0.3, "seed": 7, "parallel_tool_calls": false}'
    )
    assert parsed_str == ModelRequestOverrides(
        temperature=0.3, seed=7, parallel_tool_calls=False
    )

    # @file.json parsing.
    settings_file = tmp_path / "model_settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "top_p": 0.8,
                "presence_penalty": 0.1,
                "tool_choice": "auto",
                "extra_body": {"k": "v"},
            }
        ),
        encoding="utf-8",
    )
    parsed_file = parse_model_settings(f"@{settings_file}")
    assert parsed_file == ModelRequestOverrides(
        top_p=0.8,
        presence_penalty=0.1,
        tool_choice="auto",
        extra_body={"k": "v"},
    )

    # Mapping input is deep-copied.
    raw_map: dict[str, Any] = {"extra_body": {"nested": [1, 2]}}
    parsed_map = parse_model_settings(raw_map)
    raw_map["extra_body"]["nested"].append(3)
    assert parsed_map is not None
    assert parsed_map.extra_body == {"nested": [1, 2]}

    # Error cases (fail-closed).
    with pytest.raises(ValueError, match="must not be empty"):
        parse_model_settings("   ")

    with pytest.raises(ValueError, match="file not found"):
        parse_model_settings(f"@{tmp_path / 'missing.json'}")

    with pytest.raises(ValueError, match="valid JSON"):
        parse_model_settings("{not json")

    with pytest.raises(ValueError, match="JSON object"):
        parse_model_settings("[1, 2, 3]")

    with pytest.raises(ValueError, match="JSON string, @path, or mapping"):
        parse_model_settings(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bogus_key"):
        parse_model_settings('{"temperature": 0.5, "bogus_key": true}')


def test_should_omit_reasoning_effort_and_validate_reasoning_overrides() -> None:
    assert should_omit_reasoning_effort(None, None) is True
    assert should_omit_reasoning_effort("high", None) is False
    assert should_omit_reasoning_effort("none", None) is False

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
            ModelRequestOverrides(
                extra_body={"chat_template_kwargs": {"enable_thinking": True}}
            ),
        )
        is False
    )
    assert (
        should_omit_reasoning_effort(
            "none",
            ModelRequestOverrides(extra_body={"chat_template_kwargs": {}}),
        )
        is True
    )

    # validate_reasoning_overrides: passes when no conflict.
    validate_reasoning_overrides("high", None)
    validate_reasoning_overrides("high", ModelRequestOverrides(temperature=0.1))
    validate_reasoning_overrides(
        "high",
        ModelRequestOverrides(extra_body={"reasoning_effort": "high"}),
    )
    # Rejects contradictory enable_thinking=False + extra_body.reasoning_effort.
    with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
        validate_reasoning_overrides(
            "high",
            ModelRequestOverrides(
                extra_body={
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ),
        )
    with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
        validate_reasoning_overrides(
            None,
            ModelRequestOverrides(
                omit_reasoning_effort=True,
                extra_body={
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ),
        )

    # Rejects extra_body.reasoning_effort when reasoning effort is omitted.
    with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
        validate_reasoning_overrides(
            "high",
            ModelRequestOverrides(
                omit_reasoning_effort=True,
                extra_body={"reasoning_effort": "high"},
            ),
        )
    with pytest.raises(ValueError, match="omitted reasoning_effort"):
        validate_reasoning_overrides(
            None,
            ModelRequestOverrides(extra_body={"reasoning_effort": "low"}),
        )
    with pytest.raises(ValueError, match="omitted reasoning_effort"):
        validate_reasoning_overrides(
            "none",
            ModelRequestOverrides(
                extra_body={
                    "reasoning_effort": "none",
                    "chat_template_kwargs": {},
                }
            ),
        )

    # Rejects conflict when extra_body.reasoning_effort differs from --reasoning-effort.
    with pytest.raises(ValueError, match="extra_body.reasoning_effort conflicts"):
        validate_reasoning_overrides(
            "high",
            ModelRequestOverrides(extra_body={"reasoning_effort": "low"}),
        )


def test_build_model_settings_for_generic_anthropic_and_openai_models() -> None:
    # Generic model fallback.
    generic = build_model_settings(
        object(),  # type: ignore[arg-type]
        max_tokens=2048,
        reasoning_effort="high",
        overrides=ModelRequestOverrides(temperature=0.25, seed=11),
        default_parallel_tool_calls=False,
    )
    assert generic["max_tokens"] == 2048
    assert generic["parallel_tool_calls"] is False
    assert generic["temperature"] == 0.25
    assert generic["seed"] == 11

    # AnthropicModel enables caching flags and respects parallel_tool_calls override.
    anthropic_model = AnthropicModel(
        "claude-sonnet-4-5",
        provider=AnthropicProvider(api_key="test-key"),
    )
    anth_settings = build_model_settings(
        anthropic_model,
        max_tokens=8192,
        reasoning_effort="high",
        overrides=ModelRequestOverrides(
            parallel_tool_calls=True,
            temperature=0.1,
            extra_body={"custom": 1},
        ),
        default_parallel_tool_calls=False,
    )
    assert isinstance(anth_settings, dict)
    assert anth_settings["max_tokens"] == 8192
    assert anth_settings["parallel_tool_calls"] is True
    assert anth_settings["anthropic_cache_instructions"] is True
    assert anth_settings["anthropic_cache_tool_definitions"] is True
    assert anth_settings["anthropic_cache_messages"] is True
    assert anth_settings["temperature"] == 0.1
    assert anth_settings["extra_body"] == {"custom": 1}

    # OpenAIChatModel sets openai_reasoning_effort when not omitted.
    openai_model = OpenAIChatModel(
        "gpt-5",
        provider=OpenAIProvider(api_key="test-key"),
    )
    oai_with_effort = build_model_settings(
        openai_model,
        max_tokens=4096,
        reasoning_effort="high",
        overrides=ModelRequestOverrides(top_p=0.9),
        default_parallel_tool_calls=False,
    )
    assert oai_with_effort["max_tokens"] == 4096
    assert oai_with_effort["parallel_tool_calls"] is False
    assert oai_with_effort["top_p"] == 0.9
    assert oai_with_effort["openai_reasoning_effort"] == "high"

    # OpenAIChatModel omits openai_reasoning_effort when omit_reasoning_effort=True.
    oai_omitted = build_model_settings(
        openai_model,
        max_tokens=4096,
        reasoning_effort="high",
        overrides=ModelRequestOverrides(
            omit_reasoning_effort=True,
            extra_body={"custom": "value"},
        ),
    )
    assert "openai_reasoning_effort" not in oai_omitted
    assert oai_omitted["extra_body"] == {"custom": "value"}

    # Matching extra_body.reasoning_effort is allowed.
    oai_matching = build_model_settings(
        openai_model,
        max_tokens=4096,
        reasoning_effort="high",
        overrides=ModelRequestOverrides(extra_body={"reasoning_effort": "high"}),
    )
    assert oai_matching["openai_reasoning_effort"] == "high"
    assert oai_matching["extra_body"] == {"reasoning_effort": "high"}

    # Mismatched extra_body.reasoning_effort raises ValueError.
    with pytest.raises(ValueError, match="extra_body.reasoning_effort conflicts"):
        build_model_settings(
            openai_model,
            max_tokens=4096,
            reasoning_effort="high",
            overrides=ModelRequestOverrides(extra_body={"reasoning_effort": "low"}),
        )

    # omit_reasoning_effort=True with extra_body.reasoning_effort raises ValueError.
    with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
        build_model_settings(
            openai_model,
            max_tokens=4096,
            reasoning_effort="high",
            overrides=ModelRequestOverrides(
                omit_reasoning_effort=True,
                extra_body={"reasoning_effort": "high"},
            ),
        )

    # Confirm type imports are referenced cleanly.
    assert AnthropicModelSettings is not None
    assert OpenAIChatModelSettings is not None


def test_parse_model_settings_file_invalid_utf8_raises_value_error_with_path(
    tmp_path: Path,
) -> None:
    """Invalid UTF-8 @file raises ValueError with path context instead of UnicodeDecodeError."""
    bad_file = tmp_path / "bad_settings.json"
    bad_file.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match="failed to read --model-settings file") as exc:
        parse_model_settings(f"@{bad_file}")
    assert str(bad_file) in str(exc.value)


def test_build_model_settings_skips_top_level_thinking_when_extra_body_sets_thinking() -> (
    None
):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    model = OpenAIChatModel("gpt-4o", provider=OpenAIProvider(api_key="test"))
    settings = build_model_settings(
        model,
        max_tokens=1024,
        reasoning_effort="high",
        include_thinking=True,
        overrides=ModelRequestOverrides(extra_body={"thinking": {"type": "enabled"}}),
    )
    assert "thinking" not in settings
    assert settings["extra_body"] == {"thinking": {"type": "enabled"}}
