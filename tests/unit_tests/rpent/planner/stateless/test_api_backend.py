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

"""Unit tests for ``ApiBackend`` over Pydantic AI ``FunctionModel``."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from rpent.planner.context.strategy import Request
from rpent.planner.context.types import Item
from rpent.planner.context.types import TextPart as CtxTextPart
from rpent.planner.stateless.gate import _ToolGate
from rpent.planner.stateless.model_backends.api import ApiBackend
from rpent.prompt.stateless_code import PYTHON_TOOL_FORMAT_GUIDANCE

from .conftest import make_policy_tools


def _simple_request() -> Request:
    return Request(
        system="System rules.",
        items=(Item(role="user", parts=(CtxTextPart("Do task."),)),),
    )


def test_api_backend_accepts_python_and_retries_invalid_syntax(
    unsandboxed_worker: Path,
) -> None:
    calls = 0

    def _model_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        code = "def broken(:" if calls == 1 else "robo.move(dx=0.1)"
        return ModelResponse(
            parts=[
                TextPart(content=f"attempt {calls}"),
                PydanticToolCallPart(
                    tool_name="python", args={"code": code}, tool_call_id=f"c{calls}"
                ),
            ],
            usage=RequestUsage(input_tokens=50, output_tokens=10),
        )

    tools = make_policy_tools(unsandboxed_worker / "api_ok")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        backend = ApiBackend(model=FunctionModel(_model_fn), reasoning_effort="none")
        res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    finally:
        tools.close()

    assert res.status == "completed"
    assert res.code == "robo.move(dx=0.1)"
    assert res.requests == 2
    assert res.input_tokens == 100 and res.output_tokens == 20
    assert calls == 2


def test_api_backend_handles_no_code_truncation_overflow_and_errors(
    unsandboxed_worker: Path,
) -> None:
    tools = make_policy_tools(unsandboxed_worker / "api_err")
    try:
        # 1. Plain text response without calling python -> no_code.
        gate1 = _ToolGate(tools)
        gate1.begin_turn(turn=1, next_cell_index=1)
        res1 = asyncio.run(
            ApiBackend(
                model=FunctionModel(
                    lambda m, i: ModelResponse(parts=[TextPart("no code here")])
                )
            ).submit_turn(request=_simple_request(), tools=gate1)
        )
        assert res1.status == "no_code" and res1.assistant_text == "no code here"

        # 2. Truncation via finish_reason='length' -> no_code with response_truncated.
        gate2 = _ToolGate(tools)
        gate2.begin_turn(turn=1, next_cell_index=1)
        res2 = asyncio.run(
            ApiBackend(
                model=FunctionModel(
                    lambda m, i: ModelResponse(
                        parts=[TextPart("cut")], finish_reason="length"
                    )
                )
            ).submit_turn(request=_simple_request(), tools=gate2)
        )
        assert res2.status == "no_code"
        assert res2.metadata["no_code_reason"] == "response_truncated"

        # 3. UnexpectedModelBehavior token limit truncation.
        def _trunc_fn(m: Any, i: Any) -> ModelResponse:
            raise UnexpectedModelBehavior(
                "Hit token limit before any response was generated"
            )

        gate3 = _ToolGate(tools)
        gate3.begin_turn(turn=1, next_cell_index=1)
        res3 = asyncio.run(
            ApiBackend(model=FunctionModel(_trunc_fn)).submit_turn(
                request=_simple_request(), tools=gate3
            )
        )
        assert res3.status == "no_code"
        assert res3.metadata["no_code_reason"] == "response_truncated"

        # 4. Provider context window error -> token_window_exceeded.
        def _overflow_fn(m: Any, i: Any) -> ModelResponse:
            raise RuntimeError("maximum context length exceeded")

        gate4 = _ToolGate(tools)
        gate4.begin_turn(turn=1, next_cell_index=1)
        res4 = asyncio.run(
            ApiBackend(model=FunctionModel(_overflow_fn)).submit_turn(
                request=_simple_request(), tools=gate4
            )
        )
        assert res4.status == "token_window_exceeded"

        # 5. Transient 503 error -> retryable=True.
        def _transient_fn(m: Any, i: Any) -> ModelResponse:
            raise RuntimeError("HTTP 503 Service Unavailable")

        gate5 = _ToolGate(tools)
        gate5.begin_turn(turn=1, next_cell_index=1)
        res5 = asyncio.run(
            ApiBackend(model=FunctionModel(_transient_fn)).submit_turn(
                request=_simple_request(), tools=gate5
            )
        )
        assert res5.status == "error" and res5.retryable is True
    finally:
        tools.close()


def test_api_backend_timeout_cancel_and_anthropic_thinking_tool_choice(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    async def _slow_fn(m: Any, i: Any) -> ModelResponse:
        await asyncio.sleep(5.0)
        return ModelResponse(parts=[TextPart("late")])

    tools = make_policy_tools(unsandboxed_worker / "api_time")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        res = asyncio.run(
            ApiBackend(model=FunctionModel(_slow_fn)).submit_turn(
                request=_simple_request(), tools=gate, timeout_s=0.05
            )
        )
        assert res.status == "error" and res.retryable is True
        assert "timed out" in (res.error or "")

        # Cancelled backend returns cancelled immediately.
        backend_c = ApiBackend(model=FunctionModel(_slow_fn))
        backend_c.cancel()
        gate_c = _ToolGate(tools)
        gate_c.begin_turn(turn=1, next_cell_index=1)
        res_c = asyncio.run(
            backend_c.submit_turn(request=_simple_request(), tools=gate_c)
        )
        assert res_c.status == "cancelled"
    finally:
        tools.close()

    # Anthropic with thinking enabled downgrades tool_choice to 'auto' and appends guidance.
    anth_model = AnthropicModel("claude-sonnet-4-5")
    anth_high = ApiBackend(model=anth_model, reasoning_effort="high")
    assert anth_high._tool_choice == "auto"
    assert PYTHON_TOOL_FORMAT_GUIDANCE in anth_high.adapt_system_prompt("Base rules.")

    anth_none = ApiBackend(model=anth_model, reasoning_effort="none")
    assert anth_none._tool_choice == "python"
    assert PYTHON_TOOL_FORMAT_GUIDANCE not in anth_none.adapt_system_prompt(
        "Base rules."
    )


def test_api_backend_applies_model_overrides_and_omits_thinking() -> None:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from rpent.planner.model_settings import ModelRequestOverrides

    model = OpenAIChatModel(
        "qwen3",
        provider=OpenAIProvider(
            api_key="test-key", base_url="http://127.0.0.1:8000/v1"
        ),
    )
    overrides = ModelRequestOverrides(
        temperature=0.6,
        top_p=0.9,
        presence_penalty=0.2,
        seed=7,
        omit_reasoning_effort=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    backend = ApiBackend(
        model=model,
        max_tokens=2048,
        reasoning_effort="high",
        model_overrides=overrides,
    )
    assert backend.model_overrides == overrides
    settings = backend._settings
    assert settings["max_tokens"] == 2048
    assert settings["parallel_tool_calls"] is False
    assert settings["temperature"] == 0.6
    assert settings["top_p"] == 0.9
    assert settings["presence_penalty"] == 0.2
    assert settings["seed"] == 7
    assert settings["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert "openai_reasoning_effort" not in settings
    assert "thinking" not in settings
    assert backend._tool_choice == "python"

    default = ApiBackend(model=model, max_tokens=2048, reasoning_effort="none")
    assert default.model_overrides is None
    assert default._settings["parallel_tool_calls"] is False
    assert default._settings["thinking"] is False


def test_api_backend_anthropic_extra_body_thinking_controls_tool_choice() -> None:
    """A caller-supplied ``extra_body.thinking`` decides Anthropic ``tool_choice``."""
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from rpent.planner.model_settings import ModelRequestOverrides

    model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="test-key")
    )
    enabled = ModelRequestOverrides(
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2048}}
    )
    backend = ApiBackend(model=model, reasoning_effort="high", model_overrides=enabled)
    # RPent writes no thinking of its own, and forcing tool_choice would be
    # rejected by Anthropic while extended thinking is on.
    assert backend._settings["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 2048}
    }
    assert "thinking" not in backend._settings
    assert backend._tool_choice == "auto"
    assert PYTHON_TOOL_FORMAT_GUIDANCE in backend.adapt_system_prompt("Base rules.")

    disabled = ModelRequestOverrides(extra_body={"thinking": {"type": "disabled"}})
    assert (
        ApiBackend(
            model=model, reasoning_effort="high", model_overrides=disabled
        )._tool_choice
        == "python"
    )
    # ``reasoning_effort='none'`` omits RPent thinking, but the caller still
    # turns extended thinking on through extra_body.
    assert (
        ApiBackend(
            model=model, reasoning_effort="none", model_overrides=enabled
        )._tool_choice
        == "auto"
    )


def test_api_backend_rejects_parallel_tool_calls() -> None:
    """Parallel tool calls break the one-submission-per-decision protocol."""
    from pydantic_ai.models.function import FunctionModel

    from rpent.planner.model_settings import ModelRequestOverrides

    dummy_model = FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("ok")]))
    with pytest.raises(ValueError, match="parallel_tool_calls=True is not supported"):
        ApiBackend(
            model=dummy_model,
            model_overrides=ModelRequestOverrides(parallel_tool_calls=True),
        )
    # Explicit False stays valid and keeps the stateless default.
    backend = ApiBackend(
        model=dummy_model,
        model_overrides=ModelRequestOverrides(parallel_tool_calls=False),
    )
    assert backend._settings["parallel_tool_calls"] is False


def test_api_backend_validation_capture_and_finish_reason_errors(
    unsandboxed_worker: Path,
) -> None:
    from rpent.session import EnvState
    from rpent.session.planner_capture import start_planner_task

    dummy_model = FunctionModel(
        lambda m, i: ModelResponse(parts=[TextPart(content="ok")])
    )
    with pytest.raises(ValueError, match="unsupported reasoning effort"):
        ApiBackend(model=dummy_model, reasoning_effort="invalid")
    with pytest.raises(ValueError, match="max_tokens must be positive"):
        ApiBackend(model=dummy_model, max_tokens=0)
    with pytest.raises(ValueError, match="timeout_s must be finite and positive"):
        ApiBackend(model=dummy_model, timeout_s=0.0)

    # finish_reason="error" -> retryable error; "content_filter" -> non-retryable error.
    tools = make_policy_tools(unsandboxed_worker / "api_err_reasons")
    try:
        for reason, expected_retryable in (("error", True), ("content_filter", False)):
            gate = _ToolGate(tools)
            gate.begin_turn(turn=1, next_cell_index=1)
            backend = ApiBackend(
                model=FunctionModel(
                    lambda m, i, r=reason: ModelResponse(
                        parts=[TextPart(content="blocked")], finish_reason=r
                    )
                ),
                reasoning_effort="none",
            )
            res = asyncio.run(
                backend.submit_turn(request=_simple_request(), tools=gate)
            )
            assert res.status == "error" and res.retryable is expected_retryable

        # attach_capture records planner + deferred tool capture via AbstractCapability.
        env_state = EnvState(unsandboxed_worker / "capture_env")
        start_planner_task(
            env_state,
            instruction="test",
            system_prompt="sys",
            config={},
            tools=(),
        )
        cap_backend = ApiBackend(
            model=FunctionModel(
                lambda m, i: ModelResponse(
                    parts=[
                        PydanticToolCallPart(
                            tool_name="python",
                            args={"code": "x = 1"},
                            tool_call_id="cap_call_1",
                        )
                    ]
                )
            ),
            reasoning_effort="none",
        )
        cap_backend.attach_capture(env_state, "conv-1")
        cap_gate = _ToolGate(tools)
        cap_gate.begin_turn(turn=1, next_cell_index=1)
        cap_res = asyncio.run(
            cap_backend.submit_turn(request=_simple_request(), tools=cap_gate)
        )
        assert (
            cap_res.status == "completed" and cap_gate.accepted_tool_capture is not None
        )
        with cap_gate.accepted_tool_capture.bind():
            tools.execute_tool("python", {"code": "x = 1"})
            if not cap_gate.accepted_tool_capture.finished:
                cap_gate.accepted_tool_capture.finish("completed")
        records = env_state.planner_records()
        assert len(records) == 1 and len(records[0].tool_calls) == 1
        assert records[0].tool_calls[0].status == "completed"
    finally:
        tools.close()


def test_external_cancel_propagates_on_python_310(
    unsandboxed_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.stateless._types import external_cancel_requested

    monkeypatch.setattr("rpent.planner.stateless._types.sys.version_info", (3, 10, 12))
    assert external_cancel_requested(cancel_requested=False) is True
    assert external_cancel_requested(cancel_requested=True) is False

    entered = asyncio.Event()

    async def _slow_model(messages: Any, info: Any) -> ModelResponse:
        entered.set()
        await asyncio.sleep(10.0)
        return ModelResponse(parts=[TextPart(content="late")])

    tools = make_policy_tools(unsandboxed_worker / "api_cancel_310")
    try:
        backend = ApiBackend(model=FunctionModel(_slow_model), reasoning_effort="none")
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)

        async def _run() -> None:
            task = asyncio.create_task(
                backend.submit_turn(request=_simple_request(), tools=gate)
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())

        # Exhausting _MAX_REPAIR_ATTEMPTS returns status='invalid_submission'.
        always_bad = ApiBackend(
            model=FunctionModel(
                lambda m, i: ModelResponse(
                    parts=[
                        PydanticToolCallPart(
                            tool_name="python",
                            args={"code": "def broken(:"},
                            tool_call_id="bad_loop",
                        )
                    ]
                )
            ),
            reasoning_effort="none",
        )
        bad_gate = _ToolGate(tools)
        bad_gate.begin_turn(turn=2, next_cell_index=1)
        bad_res = asyncio.run(
            always_bad.submit_turn(request=_simple_request(), tools=bad_gate)
        )
        assert bad_res.status == "invalid_submission"

        # Repeated non-dict tool args failing before call_tool -> invalid_submission;
        # repeated empty responses -> no_code.
        bad_args_backend = ApiBackend(
            model=FunctionModel(
                lambda m, i: ModelResponse(
                    parts=[
                        PydanticToolCallPart(
                            tool_name="python",
                            args="not-a-json-object",
                            tool_call_id="bad_args",
                        )
                    ]
                )
            ),
            reasoning_effort="none",
        )
        bad_args_gate = _ToolGate(tools)
        bad_args_gate.begin_turn(turn=3, next_cell_index=1)
        bad_args_res = asyncio.run(
            bad_args_backend.submit_turn(request=_simple_request(), tools=bad_args_gate)
        )
        assert bad_args_res.status == "invalid_submission"

        empty_backend = ApiBackend(
            model=FunctionModel(lambda m, i: ModelResponse(parts=[])),
            reasoning_effort="none",
        )
        empty_gate = _ToolGate(tools)
        empty_gate.begin_turn(turn=4, next_cell_index=1)
        empty_res = asyncio.run(
            empty_backend.submit_turn(request=_simple_request(), tools=empty_gate)
        )
        assert empty_res.status == "no_code"

        # Extended thinking lifts max_tokens above Anthropic's thinking budget.
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        anthropic_backend = ApiBackend(
            model=AnthropicModel(
                "claude-sonnet-4-5",
                provider=AnthropicProvider(api_key="test-key"),
            ),
            max_tokens=8192,
            reasoning_effort="high",
        )
        assert anthropic_backend._settings["max_tokens"] > 16384
    finally:
        tools.close()
