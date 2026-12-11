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

"""Offline unit tests for submission validation and ApiStatelessBackend."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import ImageUrl, InstructionPart, SystemPromptPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.planner.model_settings import ModelRequestOverrides
from rpent.planner.stateless.backends import api as api_mod
from rpent.planner.stateless.backends.api import (
    ApiStatelessBackend,
    _estimate_request_input_tokens,
)
from rpent.planner.stateless.contracts import (
    CodeSubmission,
    InputTokenBudgetExceeded,
    TurnImage,
    _validate_program,
)
from rpent.planner.stateless.retry import _is_transient_turn_error
from rpent.session import EnvState, Payload


class _ScriptedModel(Model):
    system = "fake"

    def __init__(self, responses: list[Any], *, name: str = "fake-model"):
        self._responses, self._name = list(responses), name
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._name

    async def request(
        self,
        messages: list[Any],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "model_settings": dict(model_settings or {}),
                "model_request_parameters": model_request_parameters,
            }
        )
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


def _py_resp(
    args: Any,
    call_id: str = "c1",
    *,
    finish_reason: Any = "tool_call",
    usage: Any = None,
) -> ModelResponse:
    kw: dict[str, Any] = {
        "parts": [ToolCallPart("python", args, call_id)],
        "finish_reason": finish_reason,
    }
    return ModelResponse(**({**kw, "usage": usage} if usage is not None else kw))


def _chat_resp(idx: int, code: str) -> httpx.Response:
    tc = {
        "id": f"c{idx}",
        "type": "function",
        "function": {"name": "python", "arguments": json.dumps({"code": code})},
    }
    return httpx.Response(
        200,
        json={
            "id": f"cmpl-{idx}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tc],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        },
    )


def _mock_oai_backend(handler: Any, **kw: Any) -> ApiStatelessBackend:
    prov = OpenAIProvider(
        api_key="test-key",
        base_url="http://127.0.0.1:9999/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ApiStatelessBackend(
        model=OpenAIChatModel("deepseek-chat", provider=prov), **kw
    )


def _submit(backend: ApiStatelessBackend, **kw: Any) -> Any:
    return backend.submit_turn(
        **{
            "turn": 1,
            "next_cell_index": 1,
            "system_prompt": "SYS",
            "user_text": "{}",
            "images": [],
            **kw,
        }
    )


def test_validate_program_accepts_valid_and_rejects_bad_payloads() -> None:
    assert _validate_program({"code": "x = 1\n"}) == "x = 1\n"
    for bad, exc_type in (
        ("x = 1", ValueError),
        ({}, ValueError),
        ({"code": "x = 1", "extra": True}, ValueError),
        ({"code": 123}, TypeError),
        ({"code": ""}, ValueError),
        ({"code": "a" * (MAX_SOURCE_BYTES + 1)}, ValueError),
        ({"code": "def broken(:"}, SyntaxError),
    ):
        with pytest.raises(exc_type):
            _validate_program(bad)


def test_code_submission_gate_accepts_once_and_writes_turn_file(tmp_path: Path) -> None:
    sub = CodeSubmission(tmp_path / "submissions")
    sub.begin(turn=1, next_cell_index=1)
    assert sub.submit("python", {"code": "def broken(:"})["accepted"] is False
    ok = sub.submit("python", {"code": "y = 2"})
    assert ok["accepted"] is True and ok["cell_id"] == "cell_000001"
    assert (tmp_path / "submissions/turn_0001.py").read_text("utf-8") == "y = 2"
    assert sub.submit("python", {"code": "y = 3"})["accepted"] is False


def test_api_backend_repairs_invalid_submissions_and_aggregates_usage(
    tmp_path: Path,
) -> None:
    def _u(i: int, o: int, c: int) -> RequestUsage:
        return RequestUsage(input_tokens=i, output_tokens=o, cache_read_tokens=c)

    model = _ScriptedModel(
        [
            _py_resp("{not json", "c1", usage=_u(100, 10, 20)),
            _py_resp({"code": "def bad(:"}, "c2", usage=_u(120, 12, 25)),
            _py_resp(
                {"code": "robo.move_step(delta=0.1)"}, "c3", usage=_u(140, 15, 30)
            ),
        ],
        name="openai-chat:gpt-test",
    )
    overrides = ModelRequestOverrides(temperature=0.4, extra_body={"top_k": 20})
    with closing(
        ApiStatelessBackend(
            model=model,
            max_tokens=2048,
            reasoning_effort="none",
            model_overrides=overrides,
            output_dir=tmp_path,
        )
    ) as backend:
        res = _submit(
            backend, images=[TurnImage(label="front", image_bytes=b"\x89PNGabc")]
        )
    assert (
        res.status,
        res.code,
        res.requests,
        res.input_tokens,
        res.cached_input_tokens,
        res.output_tokens,
    ) == ("completed", "robo.move_step(delta=0.1)", 3, 360, 75, 37)
    s0 = model.calls[0]["model_settings"]
    assert s0["tool_choice"] == ["python"] and s0["temperature"] == 0.4
    rets = [
        p
        for m in model.calls[2]["messages"]
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert len(rets) == 2 and "SyntaxError" in json.loads(rets[1].content)["error"]


def test_api_backend_captures_repair_attempts_in_planner_trajectory(
    tmp_path: Path,
) -> None:
    model = _ScriptedModel(
        [_py_resp({"code": "def bad(:"}, "c1"), _py_resp({"code": "x = 1"}, "c2")]
    )
    state = EnvState(tmp_path / "state")
    state.start_task(instruction="test", config=Payload("test", {}))
    with closing(ApiStatelessBackend(model=model, output_dir=tmp_path)) as backend:
        backend.attach_capture(state, "conv-1")
        assert _submit(backend).status == "completed"
    state.end_task(status="completed", stop_reason="finish")
    assert (
        len(
            (state.save_planner_trajectory() / "planners.jsonl")
            .read_text("utf-8")
            .splitlines()
        )
        == 2
    )


def test_api_backend_exhausts_repair_attempts() -> None:
    with closing(
        ApiStatelessBackend(
            model=_ScriptedModel([_py_resp({"code": "if:"}, f"c{i}") for i in range(3)])
        )
    ) as backend:
        res = _submit(backend)
    assert (
        res.status == "no_code"
        and res.requests == 3
        and "3 attempt" in (res.error or "")
    )
    assert (
        backend.resolved_request.tool_choice == "python"
        and not backend.resolved_request.python_tool_format_prompt
    )


@pytest.mark.parametrize(
    ("overrides", "exp_eb", "exp_omit"),
    [
        (ModelRequestOverrides(tool_choice="auto"), None, False),
        (
            ModelRequestOverrides(
                tool_choice="auto", omit_reasoning_effort=True, extra_body={"top_k": 20}
            ),
            {"top_k": 20},
            True,
        ),
        (
            ModelRequestOverrides(
                tool_choice="auto",
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ),
            {"chat_template_kwargs": {"enable_thinking": False}},
            True,
        ),
    ],
)
def test_api_backend_tool_choice_auto_and_reasoning_omission(
    overrides: ModelRequestOverrides, exp_eb: dict[str, Any] | None, exp_omit: bool
) -> None:
    model = _ScriptedModel([_py_resp({"code": "x = 1"})])
    with closing(
        ApiStatelessBackend(
            model=model, reasoning_effort="high", model_overrides=overrides
        )
    ) as backend:
        assert _submit(backend).status == "completed"
        assert backend.resolved_request.effective_reasoning_effort is (
            None if exp_omit else "high"
        )
    call = model.calls[0]
    assert (
        call["model_settings"]["tool_choice"] == "auto"
        and call["model_request_parameters"].allow_text_output is True
    )
    assert call["model_settings"].get("extra_body") == exp_eb


@pytest.mark.parametrize(
    "overrides",
    [
        ModelRequestOverrides(extra_body={"reasoning_effort": "low"}),
        ModelRequestOverrides(
            tool_choice="auto",
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "high",
            },
        ),
    ],
)
def test_api_backend_rejects_conflicting_reasoning_effort(
    overrides: ModelRequestOverrides,
) -> None:
    with pytest.raises(ValueError, match="conflicting reasoning_effort"):
        ApiStatelessBackend(
            model=_ScriptedModel([]), reasoning_effort="high", model_overrides=overrides
        )


def test_estimate_request_input_tokens_excludes_images() -> None:
    messages = [
        ModelRequest(
            parts=[
                SystemPromptPart("A" * 30),
                UserPromptPart(
                    [
                        "B" * 30,
                        BinaryContent(b"\xff" * 100_000, media_type="image/png"),
                        ImageUrl("https://example.invalid/c.png"),
                    ]
                ),
            ]
        ),
        ModelResponse(
            parts=[
                ThinkingPart("C" * 15),
                TextPart("D" * 15),
                ToolCallPart("python", {"code": "x = 1"}),
            ]
        ),
    ]
    params = ModelRequestParameters(instruction_parts=[InstructionPart("F" * 30)])
    assert (
        30
        <= _estimate_request_input_tokens(messages, model_request_parameters=params)
        < 200
    )


@pytest.mark.parametrize(
    ("response", "expected_err"),
    [
        (_py_resp({"code": "x=1"}, finish_reason="length"), "truncated"),
        (
            _py_resp({"code": "x=1"}, finish_reason="content_filter"),
            "unexpected model finish_reason",
        ),
        (
            ModelResponse(parts=[TextPart("hello")], finish_reason="stop"),
            "expected exactly one python tool call",
        ),
        (
            ModelResponse(
                parts=[
                    ToolCallPart("python", {"code": "x=1"}),
                    ToolCallPart("python", {"code": "x=2"}),
                ],
                finish_reason="tool_call",
            ),
            "expected exactly one python tool call",
        ),
        (
            ModelResponse(parts=[ToolCallPart("other", {})], finish_reason="tool_call"),
            "expected exactly one python tool call",
        ),
    ],
)
def test_api_backend_rejects_malformed_responses(
    response: ModelResponse, expected_err: str
) -> None:
    with closing(ApiStatelessBackend(model=_ScriptedModel([response]))) as backend:
        res = _submit(backend)
    assert res.status == "no_code" and expected_err in (res.error or "")


def test_api_backend_enforces_token_budget_before_request() -> None:
    model = _ScriptedModel([])
    with closing(ApiStatelessBackend(model=model, max_input_tokens=10)) as backend:
        with pytest.raises(InputTokenBudgetExceeded):
            _submit(backend, system_prompt="A" * 200)
        assert model.calls == []


@pytest.mark.parametrize(
    ("exc", "expected_retryable", "expected_status"),
    [
        (TimeoutError("upstream timed out"), True, None),
        (type("E", (Exception,), {"status_code": 408})("timeout"), True, 408),
        (type("E", (Exception,), {"status_code": 429})("rate limited"), True, 429),
        (type("E", (Exception,), {"status_code": 503})("unavailable"), True, 503),
        (type("E", (Exception,), {"status_code": 400})("bad request"), False, 400),
        (type("E", (Exception,), {"status_code": 401})("unauthorized"), False, 401),
        (type("E", (Exception,), {"status_code": 403})("forbidden"), False, 403),
        (ValueError("bad schema"), False, None),
    ],
)
def test_api_backend_classifies_errors(
    exc: Exception, expected_retryable: bool, expected_status: int | None
) -> None:
    with closing(ApiStatelessBackend(model=_ScriptedModel([exc]))) as backend:
        res = _submit(backend)
    assert res.status == "error" and res.retryable is expected_retryable
    assert (
        res.metadata.get("status_code") == expected_status
        and _is_transient_turn_error(res) is expected_retryable
    )


def test_api_backend_reuses_persistent_event_loop_across_turns_with_httpx_async_client() -> (
    None
):
    seen_loops: list[asyncio.AbstractEventLoop] = []

    async def _handler(_req: httpx.Request) -> httpx.Response:
        loop = asyncio.get_running_loop()
        if seen_loops and seen_loops[0].is_closed():
            raise RuntimeError("Event loop is closed")
        seen_loops.append(loop)
        return _chat_resp(len(seen_loops), f"step = {len(seen_loops)}")

    with closing(_mock_oai_backend(_handler, timeout_s=15.0)) as backend:
        for turn in (1, 2, 3):
            res = _submit(backend, turn=turn, next_cell_index=turn)
            assert res.status == "completed" and res.code == f"step = {turn}"
        assert len(seen_loops) == 3 and seen_loops[0] is seen_loops[1] is seen_loops[2]
    assert (
        seen_loops[0].is_closed()
        and _submit(backend, turn=4, next_cell_index=4).status == "cancelled"
    )


def test_api_backend_cancels_inflight_turn() -> None:
    entered = threading.Event()

    async def _blocking(_req: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.sleep(30.0)
        return httpx.Response(200, json={})

    with closing(_mock_oai_backend(_blocking, timeout_s=30.0)) as backend:
        worker = threading.Thread(
            target=lambda: entered.wait(20.0) and backend.cancel(), daemon=True
        )
        worker.start()
        try:
            res = _submit(backend)
        finally:
            worker.join(timeout=2.0)
    assert entered.is_set() and res.status == "cancelled"


def test_api_backend_forwards_remaining_timeout_to_httpx_and_captures_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr(api_mod.time, "monotonic", lambda: clock["now"])
    seen_timeouts: list[dict[str, Any]] = []
    codes = ["def bad(:", "step = 1", "step = 2"]

    async def _handler(req: httpx.Request) -> httpx.Response:
        idx = len(seen_timeouts)
        seen_timeouts.append(dict(req.extensions.get("timeout") or {}))
        if idx == 0:
            clock["now"] += 125.0
        return _chat_resp(idx + 1, codes[idx])

    state = EnvState(tmp_path / "state")
    state.start_task(instruction="test", config=Payload("test", {}))
    with closing(
        _mock_oai_backend(_handler, timeout_s=1800.0, output_dir=tmp_path)
    ) as backend:
        backend.attach_capture(state, "conv-timeout")
        r1 = _submit(backend)
        r2 = _submit(backend, turn=2, next_cell_index=2, timeout_s=95.0)
    assert (r1.status, r1.requests, r2.status, r2.requests) == (
        "completed",
        2,
        "completed",
        1,
    )
    assert [t["read"] for t in seen_timeouts] == pytest.approx([1800.0, 1675.0, 95.0])
    state.end_task(status="completed", stop_reason="finish")
    rows = [
        json.loads(line)
        for line in (state.save_planner_trajectory() / "planners.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    assert [
        r["request"]["data"]["model_settings"]["timeout"] for r in rows
    ] == pytest.approx([1800.0, 1675.0, 95.0])
