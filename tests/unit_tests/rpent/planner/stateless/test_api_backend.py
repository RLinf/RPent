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


def test_api_backend_captures_thinking_parts_and_skips_empty(
    unsandboxed_worker: Path,
) -> None:
    from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart

    from rpent.planner.context.types import FrozenMapping

    raw_details = {"budget": 1024, "nested": {"k": "v"}}

    def _model_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                PydanticThinkingPart(
                    content="analyze pose",
                    id="rs_api_1",
                    signature="sig_abc",
                    provider_name="anthropic",
                    provider_details=raw_details,
                ),
                PydanticThinkingPart(
                    content="",
                    id="rs_empty",
                    signature=None,
                    provider_name="anthropic",
                    provider_details=None,
                ),
                PydanticThinkingPart(
                    content="",
                    id="rs_sig_only",
                    signature="sig_only_1",
                    provider_name="openai",
                ),
                PydanticToolCallPart(
                    tool_name="python",
                    args={"code": "x = 1"},
                    tool_call_id="c_think",
                ),
            ]
        )

    tools = make_policy_tools(unsandboxed_worker / "api_thinking")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        backend = ApiBackend(model=FunctionModel(_model_fn), reasoning_effort="none")
        res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    finally:
        tools.close()

    assert res.status == "completed"
    assert len(res.thinking_parts) == 2
    first, second = res.thinking_parts
    assert first.text == "analyze pose"
    assert first.id == "rs_api_1"
    assert first.signature == "sig_abc"
    assert first.provider_name == "anthropic"
    assert isinstance(first.provider_details, FrozenMapping)
    assert first.provider_details == FrozenMapping(
        {"budget": 1024, "nested": {"k": "v"}}
    )
    assert second.text == ""
    assert second.id == "rs_sig_only"
    assert second.signature == "sig_only_1"
    assert second.provider_name == "openai"


def test_api_backend_repair_retry_isolates_thinking_parts_and_clears_on_error(
    unsandboxed_worker: Path,
) -> None:
    from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart

    # 1. Across repair retries, token usage is cumulative while thinking_parts
    #    reflect only the final accepted response.
    calls = 0

    def _repair_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        code = "def broken(:" if calls == 1 else "x = 2"
        return ModelResponse(
            parts=[
                PydanticThinkingPart(
                    content=f"thought attempt {calls}",
                    id=f"rs_attempt_{calls}",
                    signature=f"sig_{calls}",
                    provider_name="openai",
                ),
                PydanticToolCallPart(
                    tool_name="python",
                    args={"code": code},
                    tool_call_id=f"c_rep_{calls}",
                ),
            ],
            usage=RequestUsage(input_tokens=40, output_tokens=15),
        )

    tools = make_policy_tools(unsandboxed_worker / "api_think_repair")
    try:
        gate = _ToolGate(tools)
        gate.begin_turn(turn=1, next_cell_index=1)
        res = asyncio.run(
            ApiBackend(
                model=FunctionModel(_repair_fn), reasoning_effort="none"
            ).submit_turn(request=_simple_request(), tools=gate)
        )
        assert res.status == "completed"
        assert res.requests == 2
        assert res.input_tokens == 80 and res.output_tokens == 30
        assert [p.id for p in res.thinking_parts] == ["rs_attempt_2"]
        assert [p.text for p in res.thinking_parts] == ["thought attempt 2"]

        # 2. finish_reason='error' and 'content_filter' clear thinking_parts.
        for reason in ("error", "content_filter"):
            err_gate = _ToolGate(tools)
            err_gate.begin_turn(turn=2, next_cell_index=1)
            err_res = asyncio.run(
                ApiBackend(
                    model=FunctionModel(
                        lambda m, i, r=reason: ModelResponse(
                            parts=[
                                PydanticThinkingPart(
                                    content="partial thought",
                                    id="rs_err",
                                    signature="sig_err",
                                    provider_name="openai",
                                ),
                                TextPart(content="blocked"),
                            ],
                            finish_reason=r,
                        )
                    ),
                    reasoning_effort="none",
                ).submit_turn(request=_simple_request(), tools=err_gate)
            )
            assert err_res.status == "error"
            assert err_res.thinking_parts == ()
    finally:
        tools.close()
