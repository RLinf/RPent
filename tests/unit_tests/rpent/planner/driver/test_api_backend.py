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

"""Behavioral tests for ``ApiBackend`` (Request + ToolGate + Agent.iter)."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolDefinition,
    ToolReturnPart,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import CachePoint, SystemPromptPart, UserPromptPart
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage, RunUsage

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Capability,
    Decision,
    ExecutionLimits,
    Request,
    TokenBudget,
    TurnContext,
)
from rpent.planner.context.types import (
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    Item,
)
from rpent.planner.context.types import TextPart as ContextTextPart
from rpent.planner.context.types import ToolCallPart as ContextToolCallPart
from rpent.planner.context.types import ToolResultPart as ContextToolResultPart
from rpent.planner.driver.backends.api import (
    ApiBackend,
    _build_tool_definitions,
    _ToolGateToolset,
)
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.planner.model_settings import ModelRequestOverrides
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils import logging as logging_module

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _DummyToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path, *, with_operator_tools: bool = False) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self._terminal_verdict = False
        if with_operator_tools:
            self.add_tools((self.request_operator_verdict,))

    def _register_common_tools(self) -> None:
        return None

    @tool(name="request_operator_verdict")
    def request_operator_verdict(self, note: str = "") -> ToolResult:
        if self._terminal_verdict:
            return ToolResult(data={"_finish": True, "success": True, "summary": note})
        return ToolResult(data={"approved": True, "echo": note})


_CREATED_POLICY_TOOLS: list[CodePolicyTools] = []


@pytest.fixture(autouse=True)
def _isolate_logging_and_policy_tools() -> Any:
    pkg_logger = logging.getLogger(logging_module._PKG_LOGGER_NAME)
    prev_initialized = logging_module._log_initialized
    prev_output_dir = logging_module._output_dir
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate
    prev_handlers = list(pkg_logger.handlers)
    try:
        yield
    finally:
        for policy_tools in reversed(_CREATED_POLICY_TOOLS):
            policy_tools.close()
        _CREATED_POLICY_TOOLS.clear()
        for handler in list(pkg_logger.handlers):
            if handler not in prev_handlers:
                pkg_logger.removeHandler(handler)
                handler.close()
        pkg_logger.handlers[:] = prev_handlers
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate
        logging_module._log_initialized = prev_initialized
        logging_module._output_dir = prev_output_dir


def _make_gate(
    tmp_path: Path,
    *,
    with_operator_tools: bool = False,
    strategy: BaseContextStrategy | None = None,
    turn: int = 1,
    next_cell_index: int = 1,
) -> _ToolGate:
    out_dir = tmp_path / "out"
    logging_module.init_output_dir(out_dir)
    toolkit = _DummyToolkit(tmp_path, with_operator_tools=with_operator_tools)
    policy_tools = CodePolicyTools(toolkit, output_dir=out_dir)
    _CREATED_POLICY_TOOLS.append(policy_tools)
    gate = _ToolGate(policy_tools, strategy=strategy)
    ctx = TurnContext(
        turn=turn,
        task_prompt="task",
        system_prompt="SYS",
        events=HistoryStore(),
        observation=None,
        namespace_epoch=0,
        namespace_vars=(),
        limits=ExecutionLimits(max_turns=10, code_timeout_s=60.0, code_max_calls=8),
        budget=TokenBudget(window=100_000),
        extra_instruction=None,
    )
    gate.begin_turn(turn=turn, next_cell_index=next_cell_index, ctx=ctx)
    return gate


def _simple_request(
    *,
    system: str = "SYS",
    static_text: str = "STATIC_HISTORY",
    dynamic_text: str = "DYNAMIC_OBS",
    images: tuple[ImagePart, ...] = (),
) -> Request:
    parts: list[Any] = []
    if static_text:
        parts.append(ContextTextPart(static_text, cache_boundary=True))
    if dynamic_text:
        parts.append(ContextTextPart(dynamic_text))
    parts.extend(images)
    return Request(
        system=system,
        items=(Item(role="user", parts=tuple(parts)),),
    )


def test_api_backend_exports_and_capability() -> None:
    import rpent.planner.driver.backends as backends_pkg

    assert not hasattr(backends_pkg, "ApiBackend")
    assert not hasattr(backends_pkg, "CodexTextBackend")
    assert not hasattr(backends_pkg, "CodexItemsBackend")
    assert ApiBackend.capability == Capability.FULL


def test_api_backend_inserts_cache_point_between_static_and_dynamic_parts(
    tmp_path: Path,
) -> None:
    seen_messages: list[list[Any]] = []

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen_messages.append(list(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "x = 1\n"},
                    tool_call_id="call_1",
                )
            ],
            usage=RequestUsage(input_tokens=50, cache_read_tokens=40, output_tokens=10),
        )

    backend = ApiBackend(
        model=FunctionModel(_fn),
        reasoning_effort="high",
    )
    gate = _make_gate(tmp_path)
    req = _simple_request(
        images=(ImagePart(data=_TINY_PNG, label="front"),),
    )
    res = asyncio.run(backend.submit_turn(request=req, tools=gate))

    assert res.status == "completed"
    assert res.code == "x = 1\n"
    assert res.cached_input_tokens == 40
    assert gate.accepted_call_id == "call_1"
    assert len(seen_messages) == 1

    first_req = seen_messages[0][0]
    assert isinstance(first_req, ModelRequest)
    assert isinstance(first_req.parts[0], SystemPromptPart)
    assert first_req.parts[0].content == "SYS"
    user_part = first_req.parts[1]
    assert isinstance(user_part, UserPromptPart)
    content = list(user_part.content)
    assert content[0] == "STATIC_HISTORY"
    assert isinstance(content[1], CachePoint)
    assert content[2] == "DYNAMIC_OBS"
    assert content[3] == "[Image: front]"
    assert isinstance(content[4], BinaryContent)


def test_api_backend_compile_repair_preserves_bad_code_and_succeeds(
    tmp_path: Path,
) -> None:
    calls: list[list[Any]] = []

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        calls.append(list(messages))
        if len(calls) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="python",
                        args={"code": "def broken(:\n"},
                        tool_call_id="bad_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "def fixed():\n    return 1\n"},
                    tool_call_id="good_2",
                )
            ]
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path)
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))

    assert res.status == "completed"
    assert res.code == "def fixed():\n    return 1\n"
    assert res.requests == 2
    assert len(gate.submission_attempts) == 1
    assert "SyntaxError" in gate.submission_attempts[0]["result"]["error"]

    second_msgs = calls[1]
    assert len(second_msgs) == 3
    assert isinstance(second_msgs[1], ModelResponse)
    assert isinstance(second_msgs[2], ModelRequest)
    ret_part = second_msgs[2].parts[0]
    assert isinstance(ret_part, ToolReturnPart)
    assert ret_part.content["accepted"] is False
    assert "SyntaxError" in ret_part.content["error"]


def test_api_backend_strategy_decision_end_turn_stops_without_extra_llm_call(
    tmp_path: Path,
) -> None:
    class _EndAfterSecondOperatorStrategy(BaseContextStrategy):
        name = "test_end_turn"

        def __init__(self) -> None:
            self.calls = 0

        def build_request(self, ctx: TurnContext) -> Request:
            return _simple_request()

        def on_tool_result(
            self,
            ctx: TurnContext,
            call: ContextToolCallPart,
            result: ContextToolResultPart,
        ) -> Decision:
            self.calls += 1
            return Decision.CONTINUE if self.calls == 1 else Decision.END_TURN

    llm_calls = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal llm_calls
        llm_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="request_operator_verdict",
                    args={"note": f"q{llm_calls}"},
                    tool_call_id=f"op_{llm_calls}",
                )
            ]
        )

    strategy = _EndAfterSecondOperatorStrategy()
    gate = _make_gate(tmp_path, with_operator_tools=True, strategy=strategy)
    backend = ApiBackend(model=FunctionModel(_fn))
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))

    assert res.status == "completed"
    assert res.code is None
    assert llm_calls == 2
    assert res.requests == 2
    assert len(gate.operator_tool_calls) == 2


def test_api_backend_no_code_returns_assistant_text(tmp_path: Path) -> None:
    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="I think we are done.")])

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path)
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))

    assert res.status == "no_code"
    assert res.code is None
    assert res.assistant_text == "I think we are done."


def test_api_backend_token_budget_exceeded_fails_closed(tmp_path: Path) -> None:
    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        raise AssertionError("model should not be called when over budget")

    backend = ApiBackend(model=FunctionModel(_fn), max_input_tokens=5)
    gate = _make_gate(tmp_path)
    req = _simple_request(
        system="SYS" * 50,
        static_text="HIST" * 50,
        dynamic_text="OBS",
    )
    with pytest.raises(InputTokenBudgetExceeded):
        asyncio.run(backend.submit_turn(request=req, tools=gate))


def test_api_backend_anthropic_settings_disable_auto_cache_messages_and_set_thinking() -> (
    None
):
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="sk-test")
    )
    backend = ApiBackend(
        model=model,
        max_tokens=2048,
        reasoning_effort="high",
    )
    assert backend._tool_choice == "auto"
    _, settings = backend._resolve_api_settings()
    assert settings["anthropic_cache_messages"] is False
    assert settings["anthropic_cache_instructions"] is True
    assert settings["anthropic_cache_tool_definitions"] is True
    assert settings["thinking"] == "high"
    assert settings["tool_choice"] == "auto"
    assert "tool_choice" not in settings.get("extra_body", {})


def test_api_backend_anthropic_without_thinking_forces_python_tool_choice() -> None:
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="sk-test")
    )
    backend = ApiBackend(
        model=model,
        max_tokens=2048,
        reasoning_effort="none",
    )
    assert backend._tool_choice == "python"
    _, settings = backend._resolve_api_settings()
    assert settings["anthropic_cache_messages"] is False
    assert settings["thinking"] is False
    assert settings["tool_choice"] == ["python"]
    assert "tool_choice" not in settings.get("extra_body", {})

    _, settings_with_ops = backend._resolve_api_settings(has_operator_tools=True)
    assert settings_with_ops["tool_choice"] == "required"


def test_api_backend_adapt_system_prompt_appends_guidance_only_for_auto_tool_choice() -> (
    None
):
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from rpent.prompt.stateless_code import PYTHON_TOOL_FORMAT_GUIDANCE

    def _noop(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="noop")])

    raw = "You are a robot controller.\n"

    forced_backend = ApiBackend(model=FunctionModel(_noop))
    assert forced_backend._tool_choice == "python"
    assert PYTHON_TOOL_FORMAT_GUIDANCE not in forced_backend.adapt_system_prompt(raw)

    auto_backend = ApiBackend(
        model=FunctionModel(_noop),
        model_overrides=ModelRequestOverrides(tool_choice="auto"),
    )
    assert auto_backend._tool_choice == "auto"
    assert PYTHON_TOOL_FORMAT_GUIDANCE in auto_backend.adapt_system_prompt(raw)

    anth_model = AnthropicModel(
        "claude-sonnet-4-5", provider=AnthropicProvider(api_key="sk-test")
    )
    anth_thinking = ApiBackend(model=anth_model, reasoning_effort="high")
    assert anth_thinking._tool_choice == "auto"
    assert PYTHON_TOOL_FORMAT_GUIDANCE in anth_thinking.adapt_system_prompt(raw)

    anth_no_thinking = ApiBackend(model=anth_model, reasoning_effort="none")
    assert anth_no_thinking._tool_choice == "python"
    assert PYTHON_TOOL_FORMAT_GUIDANCE not in anth_no_thinking.adapt_system_prompt(raw)


def test_api_backend_openai_responses_and_google_models_receive_native_tool_choice() -> (
    None
):
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    models = [
        OpenAIResponsesModel("gpt-5", provider=OpenAIProvider(api_key="sk-test")),
        GoogleModel("gemini-2.5-pro", provider=GoogleProvider(api_key="sk-test")),
    ]
    for model in models:
        backend = ApiBackend(model=model, reasoning_effort="high")
        assert backend._tool_choice == "python"

        _, forced = backend._resolve_api_settings(has_operator_tools=False)
        assert forced["tool_choice"] == ["python"]
        assert "tool_choice" not in forced.get("extra_body", {})

        _, with_ops = backend._resolve_api_settings(has_operator_tools=True)
        assert with_ops["tool_choice"] == "required"

        auto_backend = ApiBackend(
            model=model,
            reasoning_effort="high",
            model_overrides=ModelRequestOverrides(tool_choice="auto"),
        )
        assert auto_backend._resolve_api_settings()[1]["tool_choice"] == "auto"


def test_api_backend_operator_tools_execute_intra_turn_then_accept_python(
    tmp_path: Path,
) -> None:
    seen_tool_names: list[list[str]] = []
    seen_messages: list[list[Any]] = []

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen_tool_names.append([t.name for t in info.function_tools])
        seen_messages.append(list(messages))
        if len(seen_messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="request_operator_verdict",
                        args={"note": "confirm grasp?"},
                        tool_call_id="op_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "x = 2\n"},
                    tool_call_id="py_1",
                )
            ]
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path, with_operator_tools=True)
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))

    assert res.status == "completed"
    assert res.code == "x = 2\n"
    assert gate.accepted_call_id == "py_1"
    assert res.requests == 2
    assert len(gate.operator_tool_calls) == 1
    assert gate.operator_tool_calls[0].tool_name == "request_operator_verdict"
    assert gate.operator_tool_calls[0].arguments == {"note": "confirm grasp?"}
    assert gate.operator_tool_calls[0].result["approved"] is True
    assert "python" in seen_tool_names[0]
    assert "request_operator_verdict" in seen_tool_names[0]

    second_msgs = seen_messages[1]
    assert isinstance(second_msgs[-1], ModelRequest)
    ret_part = second_msgs[-1].parts[0]
    assert isinstance(ret_part, ToolReturnPart)
    assert ret_part.tool_name == "request_operator_verdict"
    assert ret_part.tool_call_id == "op_1"
    assert ret_part.content["approved"] is True
    assert ret_part.content["echo"] == "confirm grasp?"


def test_api_backend_terminal_finish_operator_tool_ends_turn_cleanly(
    tmp_path: Path,
) -> None:
    llm_calls = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal llm_calls
        llm_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="request_operator_verdict",
                    args={"note": "all done"},
                    tool_call_id="fin_1",
                )
            ]
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path, with_operator_tools=True)
    orig_exec = gate._policy_tools.execute_operator_tool

    def _exec_and_finish(name: str, arguments: dict[str, Any]) -> ToolResult:
        res = orig_exec(name, arguments)
        gate._policy_tools._finish_result = {
            "_finish": True,
            "success": True,
            "summary": arguments.get("note", "all done"),
        }
        return res

    gate._policy_tools.execute_operator_tool = _exec_and_finish  # type: ignore[method-assign]
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))

    assert res.status == "completed"
    assert res.code is None
    assert llm_calls == 1
    assert gate.finish_result is not None
    assert gate.finish_result["summary"] == "all done"


def test_estimate_request_input_tokens_counts_binary_content_images_as_1200_each() -> (
    None
):
    from rpent.planner.context.types import IMAGE_TOKEN_ESTIMATE
    from rpent.planner.driver.backends.api import _estimate_request_input_tokens

    assert IMAGE_TOKEN_ESTIMATE == 1200

    text_only = ModelRequest(parts=[UserPromptPart(content=["hello world"])])
    one_img = ModelRequest(
        parts=[
            UserPromptPart(
                content=[
                    "hello world",
                    BinaryContent(data=_TINY_PNG, media_type="image/png"),
                ]
            )
        ]
    )
    three_imgs = ModelRequest(
        parts=[
            UserPromptPart(
                content=[
                    "hello world",
                    BinaryContent(data=_TINY_PNG, media_type="image/png"),
                    BinaryContent(data=_TINY_PNG, media_type="image/png"),
                    BinaryContent(data=_TINY_PNG, media_type="image/png"),
                ]
            )
        ]
    )

    base = _estimate_request_input_tokens([text_only])
    assert _estimate_request_input_tokens([one_img]) == base + 1200
    assert _estimate_request_input_tokens([three_imgs]) == base + 3600


def test_api_backend_timeout_during_multi_request_turn_preserves_observed_usage(
    tmp_path: Path,
) -> None:
    calls = 0

    async def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="python",
                        args={"code": "def broken(:\n"},
                        tool_call_id="bad_1",
                    )
                ],
                usage=RequestUsage(
                    input_tokens=120,
                    cache_read_tokens=45,
                    output_tokens=20,
                ),
            )
        await asyncio.sleep(2.0)
        return ModelResponse(parts=[TextPart(content="late")])

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path)
    res = asyncio.run(
        backend.submit_turn(request=_simple_request(), tools=gate, timeout_s=0.25)
    )
    assert res.status == "error"
    assert res.retryable is True
    assert res.error is not None and "TimeoutError" in res.error
    assert res.requests == 1
    assert res.input_tokens == 120
    assert res.cached_input_tokens == 45
    assert res.output_tokens == 20


def test_api_backend_finish_reason_length_returns_no_code_and_preserves_usage(
    tmp_path: Path,
) -> None:
    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[
                TextPart(content="partial reasoning"),
                ToolCallPart(
                    tool_name="python",
                    args={"code": "x = 1\n"},
                    tool_call_id="trunc_1",
                ),
            ],
            usage=RequestUsage(
                input_tokens=150,
                cache_read_tokens=30,
                output_tokens=64,
            ),
            finish_reason="length",
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path)
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    assert res.status == "no_code"
    assert res.code is None
    assert res.metadata["finish_reason"] == "length"
    assert res.metadata["no_code_reason"] == "response_truncated"
    assert res.error is not None and "length" in res.error
    assert res.requests == 1
    assert res.input_tokens == 150
    assert res.cached_input_tokens == 30
    assert res.output_tokens == 64
    assert res.assistant_text == "partial reasoning"


def test_api_backend_finish_reason_content_filter_returns_unexpected_finish_reason(
    tmp_path: Path,
) -> None:
    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart(content="blocked")],
            usage=RequestUsage(input_tokens=80, output_tokens=12),
            finish_reason="content_filter",
        )

    backend = ApiBackend(model=FunctionModel(_fn))
    gate = _make_gate(tmp_path)
    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    assert res.status == "no_code"
    assert res.code is None
    assert res.metadata["finish_reason"] == "content_filter"
    assert res.metadata["no_code_reason"] == "unexpected_finish_reason"
    assert res.requests == 1
    assert res.input_tokens == 80
    assert res.output_tokens == 12


def test_api_backend_capture_aligns_run_step_and_binds_operator_tool_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.session import Payload
    from rpent.session.env_capture import current_tool_call

    bound_during_operator: list[str | None] = []
    calls = 0

    def _fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        del messages, info
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="request_operator_verdict",
                        args={"note": "hello"},
                        tool_call_id="op_1",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "x = 42\n"},
                    tool_call_id="py_1",
                )
            ]
        )

    state = EnvState(tmp_path / "traj")
    state.start_task(instruction="test", config=Payload("json", {}))

    backend = ApiBackend(model=FunctionModel(_fn))
    backend.attach_capture(state, "conv_1")
    gate = _make_gate(tmp_path, with_operator_tools=True)
    orig_handle = gate.handle

    def _wrapped_handle(call_part: Any) -> Any:
        if call_part.name == "request_operator_verdict":
            active = current_tool_call.get()
            bound_during_operator.append(active.tool_call_id if active else None)
        return orig_handle(call_part)

    monkeypatch.setattr(gate, "handle", _wrapped_handle)

    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    assert res.status == "completed"
    assert res.code == "x = 42\n"
    assert len(bound_during_operator) == 1
    assert bound_during_operator[0] is not None
    assert gate.accepted_tool_capture is not None
    assert backend._capture.calls == {}


def test_api_backend_cancel_is_atomic_with_active_lock(tmp_path: Path) -> None:
    backend = ApiBackend(model=FunctionModel(lambda _m, _i: ModelResponse(parts=[])))
    gate = _make_gate(tmp_path)

    async def _run() -> Any:
        await backend.aclose()
        return await backend.submit_turn(request=_simple_request(), tools=gate)

    res = asyncio.run(_run())
    assert res.status == "cancelled"
    assert res.error == "cancelled"


def test_api_backend_finishes_accepted_tool_capture_as_cancelled_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import Payload

    def _fn(messages: list[Any], info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "x = 1\n"},
                    tool_call_id="py_1",
                )
            ]
        )

    state = EnvState(tmp_path / "traj")
    state.start_task(instruction="test", config=Payload("json", {}))

    backend = ApiBackend(model=FunctionModel(_fn))
    backend.attach_capture(state, "conv_1")
    gate = _make_gate(tmp_path)

    orig_feedback = backend._capture.feedback

    def _abort_after_accept(ctx: Any, kind: str, payload: Any) -> None:
        orig_feedback(ctx, kind, payload)
        if kind == "rpent.stateless.submission":
            raise asyncio.CancelledError

    monkeypatch.setattr(backend._capture, "feedback", _abort_after_accept)

    res = asyncio.run(backend.submit_turn(request=_simple_request(), tools=gate))
    assert res.status == "cancelled"
    assert gate.accepted_tool_capture is None
    records = state.tool_call_records()
    assert len(records) == 1
    assert records[0].status == "not_executed"


def test_api_backend_anthropic_extra_body_thinking_downgrades_tool_choice_when_reasoning_omitted() -> (
    None
):
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    model = AnthropicModel(
        "claude-sonnet-4-5",
        provider=AnthropicProvider(api_key="test-key"),
    )
    overrides = ModelRequestOverrides(
        omit_reasoning_effort=True,
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 2048}},
    )
    backend = ApiBackend(
        model=model,
        reasoning_effort="high",
        model_overrides=overrides,
    )
    tool_choice, settings = backend._resolve_api_settings()
    assert tool_choice == "auto"
    assert settings["tool_choice"] == "auto"
    assert backend._tool_choice == "auto"


def test_api_backend_inner_task_cancellation_isolation(tmp_path: Path) -> None:
    async def _run() -> None:
        started = asyncio.Event()

        async def _blocking_fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
            del messages, info
            started.set()
            await asyncio.Event().wait()
            return ModelResponse(parts=[])

        # 1. backend.cancel() cancels only inner_task and returns status="cancelled".
        backend1 = ApiBackend(model=FunctionModel(_blocking_fn))
        gate1 = _make_gate(tmp_path / "c1")
        turn_task = asyncio.create_task(
            backend1.submit_turn(request=_simple_request(), tools=gate1, timeout_s=5.0)
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        backend1.cancel()
        res = await turn_task
        current = asyncio.current_task()
        assert current is not None
        if sys.version_info >= (3, 11):
            assert current.cancelling() == 0
        assert res.status == "cancelled"
        assert res.error == "cancelled"
        assert res.code is None

        # 2. Cancelling the outer task propagates CancelledError rather than swallowing it.
        started.clear()
        backend2 = ApiBackend(model=FunctionModel(_blocking_fn))
        gate2 = _make_gate(tmp_path / "c2")
        outer_task = asyncio.create_task(
            backend2.submit_turn(request=_simple_request(), tools=gate2, timeout_s=5.0)
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        outer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer_task

    asyncio.run(_run())


def test_api_backend_maps_truncation_and_context_window_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        req = Request(
            system="SYS", items=(Item(role="user", parts=(ContextTextPart("go"),)),)
        )

        class _TruncIter:
            async def __aenter__(self) -> "_TruncIter":
                raise UnexpectedModelBehavior(
                    "Exceeded token limit before any response was generated"
                )

            async def __aexit__(self, *_a: Any) -> bool:
                return False

        class _CtxIter:
            async def __aenter__(self) -> "_CtxIter":
                raise RuntimeError("maximum context length is 128000 tokens")

            async def __aexit__(self, *_a: Any) -> bool:
                return False

        backend = ApiBackend(model=TestModel())

        monkeypatch.setattr(
            "rpent.planner.driver.backends.api.Agent.iter",
            lambda self, **_kw: _TruncIter(),
        )
        gate.begin_turn(turn=1, next_cell_index=1)
        res_trunc = asyncio.run(backend.submit_turn(request=req, tools=gate))
        assert res_trunc.status == "no_code"
        assert res_trunc.metadata == {
            "finish_reason": "length",
            "no_code_reason": "response_truncated",
        }

        monkeypatch.setattr(
            "rpent.planner.driver.backends.api.Agent.iter",
            lambda self, **_kw: _CtxIter(),
        )
        gate.begin_turn(turn=2, next_cell_index=1)
        res_ctx = asyncio.run(backend.submit_turn(request=req, tools=gate))
        assert res_ctx.status == "token_window_exceeded"
    finally:
        policy.close()


def test_tool_gate_toolset_cancellation_drains_and_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DummyToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        started = threading.Event()
        release = threading.Event()
        cancel_calls: list[str] = []

        def _slow_handle(_call: Any) -> Any:
            started.set()
            release.wait(timeout=5.0)
            return SimpleNamespace(
                content={"code": "tool_cancelled"}, is_error=True
            ), None

        def _fake_cancel_active_and_wait(timeout_s: float = 5.0) -> bool:
            cancel_calls.append(f"cancel:{timeout_s}")
            release.set()
            return True

        monkeypatch.setattr(gate, "handle", _slow_handle)
        monkeypatch.setattr(
            policy, "cancel_active_and_wait", _fake_cancel_active_and_wait
        )

        tool_def = ToolDefinition(
            name="python",
            description="py",
            parameters_json_schema={"type": "object"},
        )
        toolset = _ToolGateToolset(gate=gate, tool_defs=(tool_def,))
        ctx = RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            tool_call_id="call_1",
        )

        async def _run() -> None:
            task = asyncio.create_task(
                toolset.call_tool("python", {"code": "x = 1"}, ctx, None)  # type: ignore[arg-type]
            )
            await asyncio.to_thread(started.wait, 2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert cancel_calls == ["cancel:5.0"]
    finally:
        policy.close()


def test_build_tool_definitions_substitute_and_thinking_type_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _TemplatedOpToolkit(_DummyToolkit):
        def _register_common_tools(self) -> None:
            super()._register_common_tools()
            self.add_tool(self.templated_op)

        @tool(readonly=True)
        def templated_op(self) -> ToolResult:
            """Dummy op."""
            return ToolResult(data={})

    monkeypatch.setattr(
        "rpent.planner.driver.policy_tools.OPERATOR_TOOLS",
        frozenset({"templated_op"}),
    )
    monkeypatch.setattr(
        "rpent.code_policy.toolkit.OPERATOR_TOOLS",
        frozenset({"templated_op"}),
    )
    robot = _TemplatedOpToolkit(tmp_path / "robot")
    robot._tools["templated_op"]._input_schema["description"] = "Dir={{output_dir}}"
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        gate = _ToolGate(policy)
        defs = _build_tool_definitions(gate)
        op_def = next(d for d in defs if d.name == "templated_op")
        assert op_def.parameters_json_schema.get("description") == f"Dir={tmp_path}"
    finally:
        policy.close()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    backend = ApiBackend(
        model=AnthropicModel("claude-sonnet-4-5"),
        reasoning_effort="none",
        model_overrides=ModelRequestOverrides(
            extra_body={"thinking": {"type": " Disabled "}}
        ),
    )
    tool_choice, _ = backend._resolve_api_settings()
    assert tool_choice == "python"
