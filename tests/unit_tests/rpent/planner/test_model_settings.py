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

"""Offline unit tests for API planner ``--model-settings`` overrides."""

from __future__ import annotations

import json
import shlex
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from rpent.cli import main as cli_main
from rpent.cli.policy import validate_model_settings
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from rpent.planner.base import build_planner
from rpent.planner.model_settings import (
    ModelRequestOverrides,
    build_model_settings,
    parse_model_settings,
    should_omit_reasoning_effort,
)
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig


def test_parse_model_settings_defaults_and_json() -> None:
    assert parse_model_settings(None) is None
    assert parse_model_settings("{}") is None
    assert parse_model_settings('{"omit_reasoning_effort": false}') is None
    assert parse_model_settings('{"temperature": 0, "seed": 0, "extra_body": {}}') == (
        ModelRequestOverrides(temperature=0, seed=0, extra_body={})
    )


def test_validate_model_settings_snapshots_file_once(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps({"temperature": 0.25, "omit_reasoning_effort": True}),
        encoding="utf-8",
    )
    snapshot = validate_model_settings(
        Namespace(planner="api", model_settings=f"@{settings_file}")
    )
    settings_file.write_text(json.dumps({"temperature": 0.9}), encoding="utf-8")
    assert snapshot == ModelRequestOverrides(
        temperature=0.25, omit_reasoning_effort=True
    )
    assert (
        validate_model_settings(Namespace(planner="api", model_settings=None)) is None
    )


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("   ", "must not be empty"),
        ("{not-json", "must be valid JSON"),
        ("[]", "must decode to a JSON object"),
        ('{"unknown_key": 1}', "unknown model settings key"),
        ('{"tool_choice": "required"}', "tool_choice must be 'auto'"),
        (
            '{"extra_body": {"tool_choice": "none"}}',
            "extra_body must not set 'tool_choice'; use top-level 'tool_choice' instead",
        ),
        ('{"parallel_tool_calls": 1}', "parallel_tool_calls must be a boolean"),
        ('{"temperature": true}', "temperature must be a finite number"),
        ('{"top_p": 0}', r"top_p must be in \(0, 1\]"),
        ('{"seed": true}', "seed must be an integer"),
        ('{"extra_body": []}', "extra_body must be a JSON object"),
        ("@/nonexistent/rpent-model-settings.json", "file not found"),
    ],
)
def test_parse_model_settings_rejects_invalid_inputs(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_model_settings(raw)


def test_build_model_settings_applies_overrides_and_preserves_provider_defaults() -> (
    None
):
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    openai_model = OpenAIChatModel(
        "test-model", provider=OpenAIProvider(api_key="offline-test")
    )
    default_openai = build_model_settings(openai_model, 1024, "high")
    assert default_openai["parallel_tool_calls"] is True
    assert default_openai["openai_reasoning_effort"] == "high"

    overrides = ModelRequestOverrides(
        parallel_tool_calls=False,
        temperature=0.7,
        top_p=0.8,
        presence_penalty=1.5,
        seed=0,
        extra_body={"top_k": 20},
    )
    overridden = build_model_settings(openai_model, 2048, "high", overrides=overrides)
    assert overridden["parallel_tool_calls"] is False
    assert overridden["temperature"] == 0.7
    assert overridden["top_p"] == 0.8
    assert overridden["presence_penalty"] == 1.5
    assert overridden["seed"] == 0
    assert overridden["extra_body"] == {"top_k": 20}
    overridden["extra_body"]["top_k"] = 99
    assert overrides.extra_body == {"top_k": 20}

    anthropic_model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="offline-test")
    )
    anthropic_settings = build_model_settings(
        anthropic_model,
        512,
        "none",
        overrides=ModelRequestOverrides(parallel_tool_calls=False),
    )
    assert anthropic_settings["parallel_tool_calls"] is False
    assert anthropic_settings["anthropic_cache_instructions"] is True


def test_should_omit_reasoning_effort_rules() -> None:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    assert should_omit_reasoning_effort("high", None) is False
    assert should_omit_reasoning_effort(None, None) is True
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
            "none",
            ModelRequestOverrides(
                extra_body={"chat_template_kwargs": {"enable_thinking": True}}
            ),
        )
        is True
    )

    openai_model = OpenAIChatModel(
        "test-model", provider=OpenAIProvider(api_key="offline-test")
    )
    settings = build_model_settings(
        openai_model,
        1024,
        "high",
        overrides=ModelRequestOverrides(omit_reasoning_effort=True),
    )
    assert "openai_reasoning_effort" not in settings


def test_build_planner_forwards_model_overrides_to_api_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.models.test import TestModel

    overrides = ModelRequestOverrides(temperature=0.3, omit_reasoning_effort=True)
    monkeypatch.setattr(
        "rpent.planner.base.build_api_model", lambda *a, **kw: TestModel()
    )
    planner = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="libero",
        model="openai-chat:demo",
        dashboard_events=NullDashboardEventSink(),
        model_overrides=overrides,
    )
    assert isinstance(planner, ApiAgentLoop)
    assert planner.model_overrides == overrides


def test_api_agent_loop_sends_overrides_and_omits_reasoning_effort_on_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx2
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from rpent.tools import Toolkit

    finish_call = {
        "index": 0,
        "id": "t1",
        "type": "function",
        "function": {
            "name": "finish",
            "arguments": '{"status": "success", "summary": "done"}',
        },
    }
    chunk1 = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "tool_calls": [finish_call]},
                "finish_reason": None,
            }
        ],
    }
    chunk2 = {
        **chunk1,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
    }
    sse_body = (
        f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n"
    ).encode("utf-8")

    monkeypatch.setattr("rpent.tools.toolkit.substitute", lambda value: value)
    monkeypatch.setattr("rpent.planner.api_loop.substitute", lambda value: value)
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")

    def capture_payload(overrides: ModelRequestOverrides | None) -> dict[str, Any]:
        payloads: list[dict[str, Any]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            payloads.append(json.loads(request.content))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body,
            )

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        model = OpenAIChatModel(
            "m", provider=OpenAIProvider(api_key="offline-test", http_client=client)
        )
        planner = ApiAgentLoop(
            model=model,
            reasoning_effort="high",
            dashboard_events=NullDashboardEventSink(),
            model_overrides=overrides,
        )
        result = planner.solve(
            system_prompt="sys",
            user_message="go",
            toolkit=Toolkit(dashboard_events=NullDashboardEventSink(), memory=None),
            max_turns=2,
        )
        assert result.finish_result is not None
        return payloads[0]

    default_payload = capture_payload(None)
    assert default_payload["reasoning_effort"] == "high"
    assert "temperature" not in default_payload

    overridden_payload = capture_payload(
        ModelRequestOverrides(
            temperature=0.4,
            extra_body={"top_k": 15},
            omit_reasoning_effort=True,
        )
    )
    assert overridden_payload["temperature"] == 0.4
    assert overridden_payload["top_k"] == 15
    assert "reasoning_effort" not in overridden_payload


def _demo_spec(tmp_path: Path) -> RobotSpec:
    return RobotSpec(
        name="demo",
        prompts=PromptBundle(
            system=lambda _: "sys", user=lambda _: "usr", code_system=lambda _: "code"
        ),
        add_cli_args=lambda parser, use_dashboard: None,
        parse_config=lambda args: RunConfig("demo", tmp_path, {}, {}),
        init_runtime=lambda *a: ([], {}),
    )


def test_cli_rejects_model_settings_for_non_api_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _demo_spec(tmp_path)
    monkeypatch.setattr(cli_main, "enumerate_robots", lambda: ("demo",))
    monkeypatch.setattr(cli_main, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *shlex.split("rpent --robot demo --planner codex"),
            "--model-settings",
            '{"temperature": 0.2}',
        ],
    )
    with pytest.raises(SystemExit) as cli_exc:
        cli_main.main()
    assert cli_exc.value.code == 2
    assert "--model-settings applies to --planner api only" in capsys.readouterr().err


def test_parse_model_settings_accepts_auto_tool_choice_and_rejects_other_values() -> (
    None
):
    parsed = parse_model_settings('{"tool_choice": "auto"}')
    assert parsed == ModelRequestOverrides(tool_choice="auto")
    for bad in ('{"tool_choice": "required"}', '{"tool_choice": "none"}'):
        with pytest.raises(ValueError, match="tool_choice must be 'auto' when set"):
            parse_model_settings(bad)
