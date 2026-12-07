# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for reusable API planner capabilities and model settings."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest
from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import InstructionPart, SystemPromptPart
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel

from rpent.planner.capabilities import (
    OMITTED_IMAGE_PLACEHOLDER,
    InputTokenBudget,
    InputTokenBudgetExceeded,
    KeepRecentImages,
    ModelRequestOverrides,
    build_model_settings,
    estimate_request_input_tokens,
    parse_model_settings,
    should_omit_reasoning_effort,
    trim_older_images,
)


def _png(tag: bytes) -> BinaryContent:
    return BinaryContent(data=b"\x89PNG" + tag, media_type="image/png")


def test_trim_older_images_keeps_recent_image_bearing_messages_and_text_cells():
    messages = [
        ModelRequest(parts=[UserPromptPart("Solve the task.")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="python", args={"code": "step1()"})]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="python",
                    content=['{"cell": 1}', _png(b"1a"), _png(b"1b")],
                    tool_call_id="c1",
                )
            ]
        ),
        ModelResponse(
            parts=[ToolCallPart(tool_name="python", args={"code": "step2()"})]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="python",
                    content=['{"cell": 2, "exception": "ValueError"}'],
                    tool_call_id="c2",
                )
            ]
        ),
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_image", args={"name": "cam.png"})]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="read_image",
                    content={"artifact": "cam.png", "step": 2},
                    tool_call_id="c3",
                ),
                UserPromptPart([_png(b"2")]),
            ]
        ),
    ]
    original = copy.deepcopy(messages)
    trimmed = trim_older_images(messages, keep_recent=1)
    assert messages == original
    assert trimmed[2].parts[0].content == [
        '{"cell": 1}',
        OMITTED_IMAGE_PLACEHOLDER,
        OMITTED_IMAGE_PLACEHOLDER,
    ]
    assert trimmed[6].parts[1].content == [_png(b"2")]


def test_keep_recent_images_validation():
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            KeepRecentImages(invalid)  # type: ignore[arg-type]


def test_estimate_request_input_tokens_and_budget_capability():
    large_image = BinaryContent(data=b"\xff" * 100_000, media_type="image/png")
    messages = [
        ModelRequest(
            parts=[
                SystemPromptPart("A" * 30),
                UserPromptPart(["B" * 30, large_image]),
            ]
        ),
        ModelResponse(
            parts=[
                ThinkingPart("C" * 15),
                TextPart("D" * 15),
                ToolCallPart(tool_name="python", args={"code": "x = 1"}),
            ]
        ),
    ]
    params = ModelRequestParameters(instruction_parts=[InstructionPart("F" * 30)])
    estimated = estimate_request_input_tokens(messages, model_request_parameters=params)
    assert 30 <= estimated < 200

    cap = InputTokenBudget(max_input_tokens=estimated - 1)
    req_ctx = ModelRequestContext(
        model=TestModel(),
        messages=messages,
        model_settings=None,
        model_request_parameters=params,
    )
    with pytest.raises(InputTokenBudgetExceeded) as exc_info:
        asyncio.run(cap.before_model_request(None, req_ctx))  # type: ignore[arg-type]
    assert exc_info.value.estimated_tokens == estimated
    assert exc_info.value.limit == estimated - 1
    assert "token_window_exceeded" in str(exc_info.value)


def test_build_model_settings_parallel_tool_calls_and_overrides(tmp_path):
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    openai_model = OpenAIChatModel(
        "test-vllm-model", provider=OpenAIProvider(api_key="offline-test")
    )
    # Default parallel_tool_calls=True.
    default_settings = build_model_settings(openai_model, 1024, "none")
    assert default_settings["parallel_tool_calls"] is True
    assert default_settings["openai_reasoning_effort"] == "none"

    # Explicit parallel_tool_calls=False (e.g. #384 scene_narrator or stateless).
    seq_settings = build_model_settings(
        openai_model, 1024, "none", parallel_tool_calls=False
    )
    assert seq_settings["parallel_tool_calls"] is False

    # Override wins over caller default when explicitly provided.
    override_true = ModelRequestOverrides(parallel_tool_calls=True)
    assert (
        build_model_settings(
            openai_model,
            1024,
            "none",
            parallel_tool_calls=False,
            overrides=override_true,
        )["parallel_tool_calls"]
        is True
    )

    overrides = ModelRequestOverrides(
        parallel_tool_calls=False,
        temperature=0.7,
        top_p=0.8,
        presence_penalty=1.5,
        seed=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20},
    )
    assert should_omit_reasoning_effort("none", overrides) is True
    vllm_settings = build_model_settings(
        openai_model, 2048, "none", overrides=overrides
    )
    assert vllm_settings["parallel_tool_calls"] is False
    assert vllm_settings["temperature"] == 0.7
    assert vllm_settings["extra_body"] == overrides.extra_body
    assert "openai_reasoning_effort" not in vllm_settings

    # Anthropic retains prompt caching while honoring parallel_tool_calls.
    anthropic_model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="offline-test")
    )
    anth_settings = build_model_settings(
        anthropic_model, 512, "none", parallel_tool_calls=False
    )
    assert anth_settings["parallel_tool_calls"] is False
    assert anth_settings["anthropic_cache_instructions"] is True

    # parse_model_settings supports inline JSON, @file.json, and fail-closed errors.
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps({"temperature": 0.5, "omit_reasoning_effort": True}),
        encoding="utf-8",
    )
    parsed = parse_model_settings(f"@{settings_file}")
    assert parsed == ModelRequestOverrides(temperature=0.5, omit_reasoning_effort=True)
    assert parse_model_settings("{}") is None
    with pytest.raises(ValueError, match="unknown model settings key"):
        parse_model_settings('{"bad": 1}')
