# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for submission validation and stateless model backends."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import (
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.planner.capabilities import InputTokenBudgetExceeded, ModelRequestOverrides
from rpent.session import EnvState, Payload
from rpent.stateless.backends import (
    ApiStatelessBackend,
    CodexStatelessBackend,
    _SubmissionBridgeToolkit,
)
from rpent.stateless.contracts import (
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
    CodeSubmission,
    TurnImage,
    validate_program,
)


class _ScriptedModel(Model):
    """Minimal offline pydantic-ai Model that records calls and replays responses."""

    def __init__(self, responses: list[ModelResponse], *, name: str = "fake-model"):
        self._responses = list(responses)
        self._name = name
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def system(self) -> str:
        return "fake"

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
        return self._responses.pop(0)


def test_validate_program_and_code_submission_gate(tmp_path: Path):
    assert validate_program({"code": "x = 1\n"}) == "x = 1\n"

    with pytest.raises(ValueError, match="JSON object"):
        validate_program("x = 1")
    with pytest.raises(ValueError, match="missing required field"):
        validate_program({})
    with pytest.raises(ValueError, match="unexpected argument"):
        validate_program({"code": "x = 1", "extra": True})
    with pytest.raises(TypeError, match="string"):
        validate_program({"code": 123})
    with pytest.raises(ValueError, match="non-empty"):
        validate_program({"code": ""})
    with pytest.raises(ValueError, match="64 KiB"):
        validate_program({"code": "a" * (MAX_SOURCE_BYTES + 1)})
    with pytest.raises(SyntaxError):
        validate_program({"code": "def broken(:"})

    sub = CodeSubmission(tmp_path / "submissions")
    sub.begin(turn=1, next_cell_index=1)

    bad = sub.submit("python", {"code": "def broken(:"})
    assert bad["accepted"] is False
    assert bad["motion_attempted"] is False
    assert len(sub.attempts) == 1

    ok = sub.submit("python", {"code": "y = 2"})
    assert ok["accepted"] is True
    assert ok["cell_id"] == "cell_000001"
    assert ok["planner_turn"] == 1
    assert (tmp_path / "submissions" / "turn_0001.py").read_text() == "y = 2"

    # Second submission in the same turn is rejected.
    second = sub.submit("python", {"code": "y = 3"})
    assert second["accepted"] is False
    assert "only one cell" in second["error"]


def test_api_backend_repairs_invalid_submissions_up_to_three_attempts(tmp_path: Path):
    responses = [
        # Attempt 1: invalid JSON string
        ModelResponse(
            parts=[
                ToolCallPart(tool_name="python", args="{not json", tool_call_id="c1")
            ],
            usage=RequestUsage(
                input_tokens=100, output_tokens=10, cache_read_tokens=20
            ),
            finish_reason="tool_call",
        ),
        # Attempt 2: SyntaxError
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "def bad(:"},
                    tool_call_id="c2",
                )
            ],
            usage=RequestUsage(
                input_tokens=120, output_tokens=12, cache_read_tokens=25
            ),
            finish_reason="tool_call",
        ),
        # Attempt 3: valid Python
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python",
                    args={"code": "robo.move_step(delta=0.1)"},
                    tool_call_id="c3",
                )
            ],
            usage=RequestUsage(
                input_tokens=140, output_tokens=15, cache_read_tokens=30
            ),
            finish_reason="tool_call",
        ),
    ]
    model = _ScriptedModel(responses, name="openai-chat:gpt-test")
    overrides = ModelRequestOverrides(
        temperature=0.4,
        extra_body={"top_k": 20},
    )
    backend = ApiStatelessBackend(
        model=model,
        max_tokens=2048,
        reasoning_effort="none",
        model_overrides=overrides,
        output_dir=tmp_path,
    )
    state = EnvState(tmp_path / "state")
    state.start_task(instruction="test", config=Payload("test", {}))
    backend.attach_capture(state, "conv-1")

    res = backend.submit_turn(
        turn=1,
        next_cell_index=1,
        system_prompt="SYS",
        user_text='{"state": {}}',
        images=[TurnImage(label="Current camera: front", png_bytes=b"\x89PNGabc")],
    )

    assert res.status == "completed"
    assert res.code == "robo.move_step(delta=0.1)"
    assert res.accepted_cell is not None
    assert res.accepted_cell["cell_id"] == "cell_000001"
    assert res.tool_call_id == "c3"
    assert res.requests == 3
    assert res.input_tokens == 360
    assert res.cached_input_tokens == 75
    assert res.output_tokens == 37
    assert len(res.submission_attempts) == 2

    # Verify model settings: parallel_tool_calls=False, forced python tool_choice, overrides forwarded.
    first_call = model.calls[0]
    assert first_call["model_settings"]["parallel_tool_calls"] is False
    assert first_call["model_settings"]["tool_choice"] == ["python"]
    assert first_call["model_settings"]["temperature"] == 0.4
    assert first_call["model_settings"]["extra_body"] == {"top_k": 20}
    assert first_call["model_request_parameters"].allow_text_output is False

    # Verify repair history was appended for attempt 2 and 3.
    third_messages = model.calls[2]["messages"]
    tool_returns = [
        part
        for msg in third_messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(tool_returns) == 2
    assert json.loads(tool_returns[0].content)["accepted"] is False
    assert "SyntaxError" in json.loads(tool_returns[1].content)["error"]

    # Verify CapturingModel wrote all requests to planners.jsonl.
    state.end_task(status="completed", stop_reason="finish")
    traj_dir = state.save_planner_trajectory()
    planner_rows = [
        json.loads(line)
        for line in (traj_dir / "planners.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(planner_rows) == 3
    assert planner_rows[0]["request"]["format"] == "pydantic_ai.model_request"


def test_api_backend_rejects_after_three_invalid_and_qwen_auto_tool_choice():
    bad_responses = [
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python", args={"code": "if:"}, tool_call_id=f"c{i}"
                )
            ],
            finish_reason="tool_call",
        )
        for i in range(3)
    ]
    model = _ScriptedModel(bad_responses, name="Qwen3.5-27B-student")
    backend = ApiStatelessBackend(model=model)
    res = backend.submit_turn(
        turn=1,
        next_cell_index=1,
        system_prompt="SYS",
        user_text="{}",
        images=[],
    )
    assert res.status == "no_code"
    assert res.code is None
    assert res.requests == 3
    assert "3 attempt" in (res.error or "")
    # Qwen defaults to tool_choice="auto", enable_thinking=False, and omits reasoning_effort.
    assert model.calls[0]["model_settings"]["tool_choice"] == "auto"
    assert model.calls[0]["model_request_parameters"].allow_text_output is True
    assert model.calls[0]["model_settings"]["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }
    assert "openai_reasoning_effort" not in model.calls[0]["model_settings"]


def test_api_backend_qwen_omits_reasoning_effort_even_when_high_defaulted(
    monkeypatch: pytest.MonkeyPatch,
):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)

    class _RecordingOpenAIQwen(OpenAIChatModel):
        def __init__(self) -> None:
            super().__init__(
                "Qwen3.5-27B-student",
                provider=OpenAIProvider(
                    api_key="test-key", base_url="http://127.0.0.1:9999/v1"
                ),
            )
            self.recorded_settings: list[dict[str, Any]] = []

        async def request(self, messages, model_settings, model_request_parameters):
            self.recorded_settings.append(dict(model_settings or {}))
            return ModelResponse(
                parts=[ToolCallPart(tool_name="python", args={"code": "x = 1"})],
                finish_reason="tool_call",
            )

    model = _RecordingOpenAIQwen()
    backend = ApiStatelessBackend(
        model=model,
        reasoning_effort="high",
        model_overrides=ModelRequestOverrides(
            temperature=0.7, extra_body={"top_k": 20}
        ),
    )
    res = backend.submit_turn(
        turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
    )
    assert res.status == "completed"
    sent = model.recorded_settings[0]
    assert "openai_reasoning_effort" not in sent
    assert sent["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["extra_body"]["top_k"] == 20
    assert sent["temperature"] == 0.7


@pytest.mark.parametrize(
    "response,expected_err",
    [
        (
            ModelResponse(
                parts=[ToolCallPart(tool_name="python", args={"code": "x=1"})],
                finish_reason="length",
            ),
            "truncated",
        ),
        (
            ModelResponse(
                parts=[ToolCallPart(tool_name="python", args={"code": "x=1"})],
                finish_reason="content_filter",
            ),
            "unexpected model finish_reason='content_filter'",
        ),
        (
            ModelResponse(
                parts=[ToolCallPart(tool_name="python", args={"code": "x=1"})],
                finish_reason="error",
            ),
            "unexpected model finish_reason='error'",
        ),
        (
            ModelResponse(parts=[TextPart("hello")], finish_reason="stop"),
            "expected exactly one python tool call",
        ),
        (
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="python", args={"code": "x=1"}),
                    ToolCallPart(tool_name="python", args={"code": "x=2"}),
                ],
                finish_reason="tool_call",
            ),
            "expected exactly one python tool call",
        ),
        (
            ModelResponse(
                parts=[ToolCallPart(tool_name="other_tool", args={})],
                finish_reason="tool_call",
            ),
            "expected exactly one python tool call",
        ),
    ],
)
def test_api_backend_rejects_malformed_model_responses(
    response: ModelResponse, expected_err: str
):
    model = _ScriptedModel([response])
    backend = ApiStatelessBackend(model=model)
    res = backend.submit_turn(
        turn=1,
        next_cell_index=1,
        system_prompt="SYS",
        user_text="{}",
        images=[],
    )
    assert res.status == "no_code"
    assert res.code is None
    assert expected_err in (res.error or "")


def test_api_backend_enforces_token_budget_on_repair():
    model = _ScriptedModel(
        [
            ModelResponse(
                parts=[ToolCallPart(tool_name="python", args={"code": "def ("})],
                finish_reason="tool_call",
            )
        ]
    )
    backend = ApiStatelessBackend(model=model, max_input_tokens=10)
    with pytest.raises(InputTokenBudgetExceeded):
        backend.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="A" * 200,
            user_text="{}",
            images=[],
        )
    assert model.calls == []


def test_codex_backend_lazy_import_and_mcp_submission_bridge(
    monkeypatch: pytest.MonkeyPatch,
):
    # Constructing CodexStatelessBackend must NOT import openai_codex.
    monkeypatch.setitem(sys.modules, "openai_codex", None)
    backend = CodexStatelessBackend(model="gpt-6-astra", reasoning_effort="high")
    assert backend.model == "gpt-6-astra"
    assert backend.reasoning_effort == "high"
    assert backend.transport_name == "codex"
    backend.close()

    # Submission bridge exposes ONLY python(code) with lento description and schema.
    sub = CodeSubmission()
    sub.begin(turn=1, next_cell_index=1)
    bridge = _SubmissionBridgeToolkit(sub)
    tools = bridge.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "python"
    assert tools[0].description == PYTHON_TOOL_DESCRIPTION
    assert tools[0].input_schema == PYTHON_TOOL_SCHEMA

    err_res = bridge.execute_tool("python", {"code": "def bad(:"})
    assert err_res.data["accepted"] is False
    ok_res = bridge.execute_tool("python", {"code": "x = 1"})
    assert ok_res.data["accepted"] is True
    assert ok_res.data["cell_id"] == "cell_000001"


def _install_fake_codex_sdk(monkeypatch: pytest.MonkeyPatch, fake_codex_factory):
    """Install a lightweight fake openai_codex + HttpMcpServer for offline tests."""
    import asyncio
    import types

    from rpent.planner.utils import http_mcp_server
    from rpent.stateless import backends as backends_mod

    class _FakeJsonRpcError(Exception):
        def __init__(self, message: str = "rpc error") -> None:
            super().__init__(message)
            self.message = message

    class _FakeEnum:
        deny_all = "deny_all"
        read_only = "read_only"
        workspace_write = "workspace_write"
        full_access = "full_access"
        danger_full_access = "danger_full_access"
        none = "none"
        low = "low"
        medium = "medium"
        high = "high"
        xhigh = "xhigh"

    fake_v2 = types.ModuleType("openai_codex.generated.v2_all")
    fake_v2.ReasoningEffort = _FakeEnum

    fake_generated = types.ModuleType("openai_codex.generated")
    fake_generated.v2_all = fake_v2

    fake_sdk = types.ModuleType("openai_codex")
    fake_sdk.JsonRpcError = _FakeJsonRpcError
    fake_sdk.ApprovalMode = _FakeEnum
    fake_sdk.Sandbox = _FakeEnum
    fake_sdk.SandboxMode = _FakeEnum
    fake_sdk.TextInput = lambda text: {"type": "text", "text": text}
    fake_sdk.ImageInput = lambda url: {"type": "image", "url": url}
    fake_sdk.Config = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_sdk.CodexConfig = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_sdk.AsyncCodex = fake_codex_factory

    if "rpent.planner.codex" not in sys.modules:
        # Ensure monkeypatch teardown removes the fake-SDK-bound module even
        # when rpent.planner.codex had not been imported before this test.
        monkeypatch.setitem(sys.modules, "rpent.planner.codex", None)
    monkeypatch.delitem(sys.modules, "rpent.planner.codex", raising=False)
    monkeypatch.setitem(sys.modules, "openai_codex", fake_sdk)
    monkeypatch.setitem(sys.modules, "openai_codex.generated", fake_generated)
    monkeypatch.setitem(sys.modules, "openai_codex.generated.v2_all", fake_v2)

    class _FakeMcpServer:
        def __init__(self, toolkit: Any) -> None:
            self.toolkit = toolkit
            self.url = "http://127.0.0.1:0/mcp/"
            self.stopped = False

        def start(self) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _FakeMcpServer)
    return asyncio, backends_mod


def test_codex_backend_ephemeral_threads_immediate_interrupt_and_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    turn_events_queue: list[Any] = []
    started_threads: list[dict[str, Any]] = []
    interrupt_calls: list[int] = []

    class _FakeTurn:
        def __init__(self, idx: int, script) -> None:
            self.id = f"turn_{idx}"
            self._idx = idx
            self._script = script

        async def interrupt(self) -> None:
            interrupt_calls.append(self._idx)

        async def stream(self):
            for ev in self._script():
                yield ev

    class _FakeThread:
        def __init__(self, idx: int) -> None:
            self.id = f"thread_{idx}"
            self._idx = idx

        async def turn(self, inputs, **kwargs):
            return _FakeTurn(self._idx, turn_events_queue.pop(0))

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            self.cfg = cfg
            self.closed = False

        async def thread_start(self, **kwargs):
            started_threads.append(dict(kwargs))
            return _FakeThread(len(started_threads))

        async def close(self) -> None:
            self.closed = True

    _install_fake_codex_sdk(monkeypatch, _FakeCodex)
    backend = CodexStatelessBackend(
        model="gpt-6-astra",
        reasoning_effort="high",
        output_dir=tmp_path,
        timeout_s=5.0,
    )

    def _turn1_script():
        backend._submission.submit("python", {"code": "x = 1"})
        return [
            {
                "method": "thread/tokenUsage/updated",
                "payload": {
                    "token_usage": {
                        "total": {
                            "input_tokens": 100,
                            "cached_input_tokens": 50,
                            "output_tokens": 20,
                            "reasoning_output_tokens": 10,
                        }
                    }
                },
            },
            {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "id": "call_1",
                        "status": "completed",
                        "arguments": {"code": "x = 1"},
                    }
                },
            },
            {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            },
        ]

    def _turn2_script():
        backend._submission.submit("python", {"code": "x = 2"})
        return [
            {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "id": "call_2",
                        "status": "completed",
                        "arguments": {"code": "x = 2"},
                    }
                },
            },
            # If Codex begins another item before usage arrives, interrupt immediately
            # to prevent a second sampling request.
            {"method": "item/started", "payload": {"item": {"type": "agentMessage"}}},
            {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            },
        ]

    turn_events_queue.extend([_turn1_script, _turn2_script])
    try:
        r1 = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
        r2 = backend.submit_turn(
            turn=2, next_cell_index=2, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    assert (
        r1.status == "completed" and r1.code == "x = 1" and r1.tool_call_id == "call_1"
    )
    assert r1.input_tokens == 100 and r1.cached_input_tokens == 50 and r1.requests == 1
    assert (
        r2.status == "completed" and r2.code == "x = 2" and r2.tool_call_id == "call_2"
    )
    # Fresh ephemeral thread started for every turn with empty developer_instructions.
    assert len(started_threads) == 2
    assert all(
        t["ephemeral"] is True and t["developer_instructions"] == ""
        for t in started_threads
    )
    # Immediate interrupt called once per accepted turn.
    assert interrupt_calls == [1, 2]


@pytest.mark.parametrize(
    "case",
    [
        "missing_turn_completed",
        "wrong_server",
        "arguments_mismatch",
        "failed_after_accept",
        "stream_error_with_accept",
    ],
)
def test_codex_backend_rejects_unconfirmed_or_failed_accepted_code(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _FakeTurn:
        id = "t1"

        async def interrupt(self) -> None:
            return None

        async def stream(self):
            backend._submission.submit("python", {"code": "x = 1"})
            if case == "missing_turn_completed":
                yield {
                    "method": "item/completed",
                    "payload": {
                        "item": {
                            "type": "mcpToolCall",
                            "server": "rpent",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "x = 1"},
                        }
                    },
                }
                return
            if case == "wrong_server":
                yield {
                    "method": "item/completed",
                    "payload": {
                        "item": {
                            "type": "mcpToolCall",
                            "server": "other_mcp",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "x = 1"},
                        }
                    },
                }
                yield {
                    "method": "turn/completed",
                    "payload": {"turn": {"status": "completed"}},
                }
                return
            if case == "arguments_mismatch":
                yield {
                    "method": "item/completed",
                    "payload": {
                        "item": {
                            "type": "mcpToolCall",
                            "server": "rpent",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "x = 999"},
                        }
                    },
                }
                yield {
                    "method": "turn/completed",
                    "payload": {"turn": {"status": "completed"}},
                }
                return
            if case == "failed_after_accept":
                yield {
                    "method": "item/completed",
                    "payload": {
                        "item": {
                            "type": "mcpToolCall",
                            "server": "rpent",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "x = 1"},
                        }
                    },
                }
                yield {
                    "method": "turn/completed",
                    "payload": {
                        "turn": {
                            "status": "failed",
                            "error": {"message": "upstream fail"},
                        }
                    },
                }
                return
            if case == "stream_error_with_accept":
                yield {
                    "method": "error",
                    "payload": {"will_retry": False, "message": "fatal stream error"},
                }
                yield {
                    "method": "item/completed",
                    "payload": {
                        "item": {
                            "type": "mcpToolCall",
                            "server": "rpent",
                            "tool": "python",
                            "status": "completed",
                            "arguments": {"code": "x = 1"},
                        }
                    },
                }
                yield {
                    "method": "turn/completed",
                    "payload": {"turn": {"status": "interrupted"}},
                }

    class _FakeThread:
        id = "th1"

        async def turn(self, inputs, **kwargs):
            return _FakeTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            return None

    _install_fake_codex_sdk(monkeypatch, _FakeCodex)
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=5.0)
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
        assert res.status == "error"
        assert res.code is None
        assert backend._needs_reset is True
    finally:
        backend.close()


def test_codex_backend_fixed_post_interrupt_cap_retry_logging_and_cleanup_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    asyncio_mod, backends_mod = _install_fake_codex_sdk(monkeypatch, None)
    monkeypatch.setattr(backends_mod, "_POST_INTERRUPT_TIMEOUT_S", 0.08)
    monkeypatch.setattr(backends_mod, "_CLEANUP_TIMEOUT_S", 0.05)

    class _FloodingTurn:
        id = "t_flood"

        async def interrupt(self) -> None:
            # Hang forever to verify _safe_interrupt timeout protection.
            await asyncio_mod.sleep(10.0)

        async def stream(self):
            backend._submission.submit("python", {"code": "x = 1"})
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "x = 1"},
                    }
                },
            }
            yield {
                "method": "error",
                "payload": {
                    "will_retry": True,
                    "message": "Selected model is at capacity",
                },
            }
            # Continuously emit events faster than post-interrupt timeout; must NOT extend cap.
            for _ in range(50):
                await asyncio_mod.sleep(0.02)
                yield {"method": "item/started", "payload": {}}

    class _FakeThread:
        id = "th_flood"

        async def turn(self, inputs, **kwargs):
            return _FloodingTurn()

    class _HangingCloseCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            await asyncio_mod.sleep(10.0)

    sys.modules["openai_codex"].AsyncCodex = _HangingCloseCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=5.0)
    with caplog.at_level("WARNING"):
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
        backend.close()

    assert res.status == "error"
    assert res.code is None
    assert "post-accept interrupt timed out" in (res.error or "")
    assert "Selected model is at capacity" in (res.error or "")
    assert res.metadata["retries"] == 1
    assert any("retrying" in rec.message for rec in caplog.records)

    # Calling cancel() before submit_turn() short-circuits immediately without starting Codex.
    cancelled_backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=5.0)
    cancelled_backend.cancel()
    res_cancel = cancelled_backend.submit_turn(
        turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
    )
    assert res_cancel.status == "cancelled"
    cancelled_backend.close()


def test_codex_backend_timeout_resets_runtime_and_blocks_late_old_turn_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    asyncio_mod, backends_mod = _install_fake_codex_sdk(monkeypatch, None)
    monkeypatch.setattr(backends_mod, "_CLEANUP_TIMEOUT_S", 0.05)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "_codex_home"))
    monkeypatch.setenv("HOME", str(tmp_path))

    codex_instances: list[Any] = []
    old_submission_holder: list[Any] = []
    attempt_num = 0

    class _Turn1Timeout:
        id = "t_old"

        async def interrupt(self) -> None:
            return None

        async def stream(self):
            # Capture Attempt 1's submission gate before timing out.
            old_submission_holder.append(backend._submission)
            await asyncio_mod.sleep(5.0)
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "completed"}},
            }

    class _Turn2Fresh:
        id = "t_new"

        async def interrupt(self) -> None:
            return None

        async def stream(self):
            # Simulate a late submission arriving on Attempt 1's abandoned gate
            # while Attempt 2 is active — must be rejected and ignored!
            late_receipt = old_submission_holder[0].submit(
                "python", {"code": "OLD_STALE_CODE = 1"}
            )
            assert late_receipt["accepted"] is False
            # Attempt 2's own fresh gate accepts NEW_VALID_CODE cleanly.
            ok_receipt = backend._submission.submit(
                "python", {"code": "NEW_VALID_CODE = 2"}
            )
            assert ok_receipt["accepted"] is True
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "id": "call_fresh",
                        "status": "completed",
                        "arguments": {"code": "NEW_VALID_CODE = 2"},
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        def __init__(self, idx: int) -> None:
            self.id = f"thread_{idx}"
            self._idx = idx

        async def turn(self, inputs, **kwargs):
            return _Turn1Timeout() if self._idx == 1 else _Turn2Fresh()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            codex_instances.append(self)
            self.closed = False

        async def thread_start(self, **kwargs):
            nonlocal attempt_num
            attempt_num += 1
            return _FakeThread(attempt_num)

        async def close(self) -> None:
            self.closed = True

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=0.08)
    try:
        r1 = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
        assert r1.status == "error"
        assert r1.retryable is True
        assert backend._needs_reset is True

        # Retry same turn: must tear down old Codex+MCP and isolate a fresh CodeSubmission.
        r2 = backend.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="SYS",
            user_text="{}",
            images=[],
            timeout_s=5.0,
        )
        assert r2.status == "completed"
        assert r2.code == "NEW_VALID_CODE = 2"
        assert len(codex_instances) == 2
        assert codex_instances[0].closed is True
    finally:
        backend.close()


@pytest.mark.parametrize(
    ("exc", "expected_retryable"),
    [
        (TimeoutError("upstream timed out"), True),
        (type("Http429", (Exception,), {"status_code": 429})("rate limited"), True),
        (
            type("Http503", (Exception,), {"status_code": 503})("service unavailable"),
            True,
        ),
        (type("Http401", (Exception,), {"status_code": 401})("unauthorized"), False),
        (type("Http400", (Exception,), {"status_code": 400})("bad request"), False),
        (ValueError("bad schema"), False),
    ],
)
def test_api_backend_classifies_transient_vs_non_retryable_errors(
    exc: Exception, expected_retryable: bool
):
    class _FailingModel(_ScriptedModel):
        async def request(self, messages, model_settings, model_request_parameters):
            raise exc

    backend = ApiStatelessBackend(model=_FailingModel([]))
    res = backend.submit_turn(
        turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
    )
    assert res.status == "error"
    assert res.retryable is expected_retryable


def test_codex_backend_fast_aborts_on_capacity_retry_event_and_resubmits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    asyncio_mod, _ = _install_fake_codex_sdk(monkeypatch, None)
    codex_instances: list[Any] = []
    turn_interrupts: list[str] = []
    attempt_num = 0

    class _CapacityTurn:
        id = "t_cap"

        async def interrupt(self) -> None:
            turn_interrupts.append(self.id)

        async def stream(self):
            yield {
                "method": "error",
                "payload": {
                    "will_retry": True,
                    "error": {
                        "message": "Reconnecting... 1/5",
                        "additional_details": (
                            "Selected model is at capacity. "
                            "Please try a different model."
                        ),
                    },
                },
            }
            # Would otherwise stall ~300s obeying server backoff.
            await asyncio_mod.sleep(10.0)

    class _FreshTurn:
        id = "t_ok"

        async def interrupt(self) -> None:
            turn_interrupts.append(self.id)

        async def stream(self):
            sub_res = backend._submission.submit("python", {"code": "FAST_OK = 1"})
            assert sub_res["accepted"] is True
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "id": "tc_fast",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "FAST_OK = 1"},
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        def __init__(self, idx: int) -> None:
            self.id = f"th_cap_{idx}"
            self._idx = idx

        async def turn(self, inputs, **kwargs):
            return _CapacityTurn() if self._idx == 1 else _FreshTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            codex_instances.append(self)
            self.closed = False

        async def thread_start(self, **kwargs):
            nonlocal attempt_num
            attempt_num += 1
            return _FakeThread(attempt_num)

        async def close(self) -> None:
            self.closed = True

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=60.0)
    try:
        with caplog.at_level("WARNING"):
            r1 = backend.submit_turn(
                turn=1,
                next_cell_index=1,
                system_prompt="SYS",
                user_text="{}",
                images=[],
            )
        assert r1.status == "error"
        assert r1.code is None
        assert r1.retryable is True
        assert r1.elapsed_s < 2.0
        assert r1.metadata["retry_kind"] == "capacity_fast_retry"
        assert r1.metadata["fast_retry_abort"] is True
        assert "t_cap" in turn_interrupts
        assert backend._needs_reset is True
        assert any("aborting immediately" in rec.message for rec in caplog.records)

        r2 = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
        assert r2.status == "completed"
        assert r2.code == "FAST_OK = 1"
        assert len(codex_instances) == 2
        assert codex_instances[0].closed is True
    finally:
        backend.close()


def test_codex_backend_does_not_fast_abort_non_capacity_will_retry_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _install_fake_codex_sdk(monkeypatch, None)
    codex_instances: list[Any] = []
    turn_interrupts: list[str] = []

    class _TransientDisconnectTurn:
        id = "t_net"

        async def interrupt(self) -> None:
            turn_interrupts.append(self.id)

        async def stream(self):
            # Ordinary network disconnect (not capacity): must NOT fast-abort; let Codex reconnect.
            yield {
                "method": "error",
                "payload": {
                    "will_retry": True,
                    "error": {
                        "message": "Reconnecting... 1/5",
                        "additional_details": "Connection reset by peer",
                    },
                },
            }
            sub_res = backend._submission.submit("python", {"code": "RECONNECTED = 1"})
            assert sub_res["accepted"] is True
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "id": "tc_net",
                        "server": "rpent",
                        "tool": "python",
                        "status": "completed",
                        "arguments": {"code": "RECONNECTED = 1"},
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        id = "th_net"

        async def turn(self, inputs, **kwargs):
            return _TransientDisconnectTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            codex_instances.append(self)

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=60.0)
    try:
        with caplog.at_level("WARNING"):
            res = backend.submit_turn(
                turn=1,
                next_cell_index=1,
                system_prompt="SYS",
                user_text="{}",
                images=[],
            )
        assert res.status == "completed"
        assert res.code == "RECONNECTED = 1"
        assert res.metadata["retries"] == 1
        assert len(codex_instances) == 1
        assert any("retrying (1)" in rec.message for rec in caplog.records)
        assert not any("aborting immediately" in rec.message for rec in caplog.records)
    finally:
        backend.close()


def test_codex_backend_config_overrides_disable_internal_stream_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_codex_sdk(monkeypatch, None)
    seen_cfgs: list[Any] = []

    class _RecordingCodex:
        def __init__(self, cfg) -> None:
            seen_cfgs.append(cfg)

        async def thread_start(self, **kwargs):
            raise RuntimeError("stop after config capture")

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _RecordingCodex

    # 1. Default (no base_url): uses rpent_openai custom provider with stream/request_max_retries=0.
    b1 = CodexStatelessBackend(output_dir=tmp_path / "b1", timeout_s=5.0)
    try:
        b1.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        b1.close()
    ov1 = tuple(seen_cfgs[-1].config_overrides)
    assert 'model_provider="rpent_openai"' in ov1
    assert 'model_providers.rpent_openai.name="OpenAI"' in ov1
    assert "model_providers.rpent_openai.requires_openai_auth=true" in ov1
    assert "model_providers.rpent_openai.supports_websockets=false" in ov1
    assert "model_providers.rpent_openai.stream_max_retries=0" in ov1
    assert "model_providers.rpent_openai.request_max_retries=0" in ov1

    # 2. Custom base_url: attaches retries to build_codex_config's custom provider without overriding model_provider.
    from rpent.planner.codex import PROVIDER_ID

    b2 = CodexStatelessBackend(
        output_dir=tmp_path / "b2",
        base_url="http://127.0.0.1:9000/v1",
        timeout_s=5.0,
    )
    try:
        b2.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        b2.close()
    ov2 = tuple(seen_cfgs[-1].config_overrides)
    assert 'model_provider="rpent_openai"' not in ov2
    assert f"model_providers.{PROVIDER_ID}.stream_max_retries=0" in ov2
    assert f"model_providers.{PROVIDER_ID}.request_max_retries=0" in ov2

    # 3. Explicitly disabled override (None): no custom provider retry overrides added.
    b3 = CodexStatelessBackend(
        output_dir=tmp_path / "b3",
        stream_max_retries=None,
        request_max_retries=None,
        timeout_s=5.0,
    )
    try:
        b3.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        b3.close()
    ov3 = tuple(seen_cfgs[-1].config_overrides)
    assert not any("stream_max_retries" in item for item in ov3)
    assert not any("rpent_openai" in item for item in ov3)


@pytest.mark.parametrize(
    ("error_event", "turn_error", "expected_retryable", "expected_kind"),
    [
        # Live Probe 4: direct serverOverloaded capacity error when stream_max_retries=0.
        (
            {
                "will_retry": False,
                "error": {
                    "codex_error_info": "serverOverloaded",
                    "message": "Selected model is at capacity. Please try a different model.",
                },
            },
            {
                "codex_error_info": "serverOverloaded",
                "message": "Selected model is at capacity. Please try a different model.",
            },
            True,
            "capacity_fast_retry",
        ),
        # Mock HTTP 503 with Retry-After + capacity message: must NOT be blocked by "unexpected status".
        (
            {
                "will_retry": False,
                "error": {
                    "codex_error_info": {
                        "http_connection_failed": {"http_status_code": 503}
                    },
                    "message": "unexpected status 503 Service Unavailable: Selected model is at capacity. Please try a different model.",
                },
            },
            {
                "message": "unexpected status 503 Service Unavailable: Selected model is at capacity. Please try a different model.",
            },
            True,
            "capacity_fast_retry",
        ),
        # Mock ordinary SSE stream disconnect when stream_max_retries=0 -> turn-level timeout_or_other retry.
        (
            {
                "will_retry": False,
                "error": {
                    "message": "stream disconnected before completion: stream closed before response.completed",
                },
            },
            {
                "message": "stream disconnected before completion: stream closed before response.completed",
            },
            True,
            "timeout_or_other",
        ),
        # Run #4 upstream routing discovery error -> turn-level timeout_or_other retry (NOT capacity).
        (
            {
                "will_retry": False,
                "error": {
                    "additional_details": "workspace routing discovery failed",
                    "codex_error_info": {"response_stream_disconnected": {}},
                    "message": "stream disconnected before completion",
                },
            },
            {
                "additional_details": "workspace routing discovery failed",
                "message": "stream disconnected before completion",
            },
            True,
            "timeout_or_other",
        ),
        # Auth 401 failure -> non-retryable.
        (
            {
                "will_retry": False,
                "error": {"message": "401 Unauthorized: invalid_api_key"},
            },
            {"message": "401 Unauthorized: invalid_api_key"},
            False,
            None,
        ),
    ],
)
def test_codex_backend_classifies_direct_failures_with_stream_retries_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_event: dict[str, Any],
    turn_error: dict[str, Any],
    expected_retryable: bool,
    expected_kind: str | None,
):
    _install_fake_codex_sdk(monkeypatch, None)

    class _DirectFailTurn:
        id = "t_direct_fail"

        async def interrupt(self) -> None:
            pass

        async def stream(self):
            yield {"method": "error", "payload": error_event}
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "failed", "error": turn_error}},
            }

    class _FakeThread:
        id = "th_direct_fail"

        async def turn(self, inputs, **kwargs):
            return _DirectFailTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=30.0)
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    assert res.status == "error"
    assert res.code is None
    assert res.retryable is expected_retryable
    assert res.metadata.get("retry_kind") == expected_kind
    assert res.metadata["non_retryable"] is (not expected_retryable)


def test_codex_backend_persists_input_images_reasoning_and_delayed_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    asyncio_mod, _ = _install_fake_codex_sdk(monkeypatch, None)
    recorded_inputs: list[Any] = []
    interrupt_calls: list[str] = []

    class _DelayedUsageTurn:
        id = "turn_obs_1"

        async def interrupt(self) -> None:
            interrupt_calls.append(self.id)

        async def stream(self):
            yield {
                "method": "item/reasoning/summaryTextDelta",
                "payload": {"item_id": "rs_1", "delta": "Inspecting wrist view..."},
            }
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{"type": "summary_text", "text": "Align gripper"}],
                    }
                },
            }
            backend._submission.submit("python", {"code": "x = 42"})
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "id": "call_obs_1",
                        "status": "completed",
                        "arguments": {"code": "x = 42"},
                    }
                },
            }
            # Simulate thread/tokenUsage/updated arriving shortly AFTER item/completed
            # (with zero total but populated last, verifying fallback + grace wait).
            await asyncio_mod.sleep(0.03)
            yield {
                "method": "thread/tokenUsage/updated",
                "payload": {
                    "token_usage": {
                        "total": {
                            "input_tokens": 0,
                            "cached_input_tokens": 0,
                            "output_tokens": 0,
                            "reasoning_output_tokens": 0,
                        },
                        "last": {
                            "input_tokens": 2500,
                            "cached_input_tokens": 1200,
                            "output_tokens": 180,
                            "reasoning_output_tokens": 140,
                        },
                        "model_context_window": 272000,
                    }
                },
            }
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        id = "th_obs_1"

        async def turn(self, inputs, **kwargs):
            recorded_inputs.append(list(inputs))
            return _DelayedUsageTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(
        output_dir=tmp_path,
        timeout_s=5.0,
        post_accept_usage_wait_s=0.5,
    )
    img_bytes_a = b"\x89PNG\r\n\x1a\nagentview-bytes"
    img_bytes_w = b"\x89PNG\r\n\x1a\nwrist-bytes"
    try:
        res = backend.submit_turn(
            turn=3,
            next_cell_index=2,
            system_prompt="SYS",
            user_text="{}",
            images=[
                TurnImage(
                    label="Current camera: agentview",
                    png_bytes=img_bytes_a,
                    meta={"camera": "agentview", "observation_id": "obs_003"},
                ),
                TurnImage(
                    label="Current camera: wrist",
                    png_bytes=img_bytes_w,
                    meta={"camera": "wrist", "observation_id": "obs_003"},
                ),
            ],
        )
    finally:
        backend.close()

    assert res.status == "completed"
    assert res.code == "x = 42"
    assert res.requests == 1
    assert res.input_tokens == 2500
    assert res.cached_input_tokens == 1200
    assert res.output_tokens == 180
    assert res.reasoning_output_tokens == 140
    assert interrupt_calls == ["turn_obs_1"]

    # ImageInput (data URL) is preserved while PNGs are persisted under input-images/.
    sent_images = [item for item in recorded_inputs[0] if item.get("type") == "image"]
    assert len(sent_images) == 2
    assert all(item["url"].startswith("data:image/png;base64,") for item in sent_images)
    saved_a = tmp_path / "input-images" / "turn_0003_00_agentview.png"
    saved_w = tmp_path / "input-images" / "turn_0003_01_wrist.png"
    assert saved_a.read_bytes() == img_bytes_a
    assert saved_w.read_bytes() == img_bytes_w
    assert [entry["path"] for entry in res.metadata["input_images"]] == [
        "input-images/turn_0003_00_agentview.png",
        "input-images/turn_0003_01_wrist.png",
    ]
    assert res.metadata["reasoning"] == [
        {
            "id": "rs_1",
            "text": "Align gripper",
            "summary": [{"type": "summary_text", "text": "Align gripper"}],
        }
    ]
    assert res.metadata["usage_observed"] is True
    assert res.metadata["usage_detail"]["model_context_window"] == 272000


def test_codex_backend_post_accept_usage_grace_timeout_still_interrupts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    asyncio_mod, _ = _install_fake_codex_sdk(monkeypatch, None)
    interrupt_event_holder: list[Any] = []

    class _NoUsageTurn:
        id = "turn_no_usage"

        def __init__(self) -> None:
            self._interrupted = asyncio_mod.Event()
            interrupt_event_holder.append(self._interrupted)

        async def interrupt(self) -> None:
            self._interrupted.set()

        async def stream(self):
            backend._submission.submit("python", {"code": "y = 1"})
            yield {
                "method": "item/completed",
                "payload": {
                    "item": {
                        "type": "mcpToolCall",
                        "server": "rpent",
                        "tool": "python",
                        "id": "call_no_usage",
                        "status": "completed",
                        "arguments": {"code": "y = 1"},
                    }
                },
            }
            # Wait until grace timer expires and triggers interrupt(), then finish cleanly.
            await self._interrupted.wait()
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        id = "th_no_usage"

        async def turn(self, inputs, **kwargs):
            return _NoUsageTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(
        output_dir=tmp_path,
        timeout_s=5.0,
        post_accept_usage_wait_s=0.05,
    )
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    assert res.status == "completed"
    assert res.code == "y = 1"
    assert interrupt_event_holder[0].is_set() is True
    assert res.metadata["usage_observed"] is False


def test_codex_backend_input_isolation_overrides_and_host_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from rpent.stateless.backends import CODEX_STATELESS_DISABLED_FEATURES

    _install_fake_codex_sdk(monkeypatch, None)
    codex_home = tmp_path / "codex_home"
    skill_a = codex_home / "skills" / ".system" / "sys_skill" / "SKILL.md"
    skill_a.parent.mkdir(parents=True)
    skill_a.write_text("# system skill\n", encoding="utf-8")
    target_skill_dir = tmp_path / "external_skill"
    target_skill_dir.mkdir()
    (target_skill_dir / "SKILL.md").write_text("# linked skill\n", encoding="utf-8")
    (codex_home / "skills" / "linked_skill").symlink_to(target_skill_dir)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    seen_cfgs: list[Any] = []

    class _RecordingCodex:
        def __init__(self, cfg) -> None:
            seen_cfgs.append(cfg)

        async def thread_start(self, **kwargs):
            raise RuntimeError("stop after config capture")

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _RecordingCodex
    backend = CodexStatelessBackend(output_dir=tmp_path / "out", timeout_s=5.0)
    try:
        backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    ov = tuple(seen_cfgs[-1].config_overrides)
    assert len(CODEX_STATELESS_DISABLED_FEATURES) == 20
    for feature in CODEX_STATELESS_DISABLED_FEATURES:
        assert f"features.{feature}=false" in ov
    assert "features.skip_host_skill_discovery=true" in ov
    assert "features.code_mode_host=true" in ov
    assert "memories.use_memories=false" in ov
    assert "memories.generate_memories=false" in ov
    assert "project_doc_max_bytes=0" in ov
    assert 'developer_instructions=""' in ov
    assert "tools.view_image=false" in ov
    assert 'web_search="disabled"' in ov

    # Full-table mcp_servers override replaces any per-server mcp_servers.* keys.
    assert not any(item.startswith("mcp_servers.") for item in ov)
    mcp_table = [item for item in ov if item.startswith("mcp_servers={rpent={")]
    assert len(mcp_table) == 1
    assert 'enabled_tools=["python"]' in mcp_table[0]
    assert "required=true" in mcp_table[0]
    assert 'approval_mode="approve"' in mcp_table[0]
    assert "output_token_limit=30000" in mcp_table[0]

    # Both nested .system and symlinked host skills are disabled in skills.config.
    skills_ov = [item for item in ov if item.startswith("skills.config=[")]
    assert len(skills_ov) == 1
    assert str(skill_a.resolve()) in skills_ov[0]
    assert str((target_skill_dir / "SKILL.md").resolve()) in skills_ov[0]
    assert "enabled = false" in skills_ov[0]


def test_audit_codex_input_surface_verifies_and_fails_closed(tmp_path: Path):
    import asyncio

    from rpent.stateless.backends import (
        CODEX_STATELESS_DISABLED_FEATURES,
        _audit_codex_input_surface,
    )

    def _make_fake_codex(
        config_body: dict[str, Any], mcp_servers: list[dict[str, Any]]
    ):
        class _FakeSync:
            def _request_raw(self, method: str, params: dict[str, Any]):
                if method == "config/read":
                    return {"config": config_body}
                if method == "mcpServerStatus/list":
                    return {"data": mcp_servers, "nextCursor": None}
                raise AssertionError(f"unexpected RPC {method}")

        class _FakeClient:
            _sync = _FakeSync()

            async def _call_sync(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        class _FakeCodex:
            _client = _FakeClient()

            async def _ensure_initialized(self) -> None:
                return None

        return _FakeCodex()

    good_cfg = {
        "features": {
            **dict.fromkeys(CODEX_STATELESS_DISABLED_FEATURES, False),
            "skip_host_skill_discovery": True,
            "code_mode_host": True,
        },
        "memories": {"use_memories": False, "generate_memories": False},
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "developer_instructions": "",
    }
    good_mcps = [
        {
            "name": "rpent",
            "tools": {"python": {"name": "python"}},
            "resources": [],
            "resourceTemplates": [],
        }
    ]
    report = asyncio.run(
        _audit_codex_input_surface(
            _make_fake_codex(good_cfg, good_mcps),
            cwd=str(tmp_path),
            output_dir=tmp_path,
        )
    )
    assert report is not None
    assert report["client_surface_verified"] is True
    assert report["mcp_servers"][0]["tools"] == ["python"]
    assert (tmp_path / "codex_input_audit.json").is_file()

    # Leaked host MCP server fails closed.
    leaked_mcps = [*good_mcps, {"name": "codex_apps", "tools": {}, "resources": []}]
    with pytest.raises(RuntimeError, match="unexpected MCP servers"):
        asyncio.run(
            _audit_codex_input_surface(
                _make_fake_codex(good_cfg, leaked_mcps),
                cwd=str(tmp_path),
            )
        )

    # Enabled feature fails closed.
    bad_cfg = {**good_cfg, "features": {**good_cfg["features"], "apps": True}}
    with pytest.raises(RuntimeError, match="features not disabled: apps"):
        asyncio.run(
            _audit_codex_input_surface(
                _make_fake_codex(bad_cfg, good_mcps),
                cwd=str(tmp_path),
            )
        )


def test_pin_model_catalog_strips_credentials_and_wires_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from rpent.stateless.backends import pin_model_catalog

    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    cache = codex_home / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "account_id": "secret-acct",
                "etag": "etag-123",
                "models": [
                    {"slug": "gpt-6-astra", "context_window": 400000},
                ],
            }
        ),
        encoding="utf-8",
    )

    pinned_path, info = pin_model_catalog(
        tmp_path / "pin_out", "gpt-6-astra", source=cache
    )
    assert pinned_path is not None and pinned_path.is_file()
    assert info["status"] == "pinned"
    assert info["metadata_modified"] is False
    written = json.loads(pinned_path.read_text(encoding="utf-8"))
    assert list(written.keys()) == ["models"]
    assert "account_id" not in pinned_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="does not contain the selected model"):
        pin_model_catalog(tmp_path / "pin_err", "missing-model", source=cache)

    # Auto-discovery skips unknown model cleanly instead of failing.
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    skipped_path, skipped_info = pin_model_catalog(
        tmp_path / "pin_skip", "unknown-custom-model"
    )
    assert skipped_path is None
    assert skipped_info["status"] == "skipped"

    # CodexStatelessBackend wires model_catalog_json when base_url is None.
    _install_fake_codex_sdk(monkeypatch, None)
    seen_cfgs: list[Any] = []

    class _RecordingCodex:
        def __init__(self, cfg) -> None:
            seen_cfgs.append(cfg)

        async def thread_start(self, **kwargs):
            raise RuntimeError("stop after config capture")

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _RecordingCodex
    out = tmp_path / "backend_out"
    backend = CodexStatelessBackend(model="gpt-6-astra", output_dir=out, timeout_s=5.0)
    try:
        backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()
    ov = tuple(seen_cfgs[-1].config_overrides)
    expected_catalog = out / "model-catalog.json"
    assert expected_catalog.is_file()
    assert f"model_catalog_json={json.dumps(str(expected_catalog))}" in ov


@pytest.mark.parametrize(
    ("error_event", "turn_error"),
    [
        # Quota enum (camelCase) preceded by earlier will_retry=True must still be non-retryable.
        (
            {
                "will_retry": False,
                "error": {
                    "codexErrorInfo": "usageLimitExceeded",
                    "message": "You've hit your usage limit (rate limit window). Try again later.",
                },
            },
            {
                "codexErrorInfo": "usageLimitExceeded",
                "message": "You've hit your usage limit (rate limit window). Try again later.",
            },
        ),
        # Quota enum (snake_case) with spend limit.
        (
            {
                "will_retry": False,
                "error": {
                    "codex_error_info": "api_key_spend_limit_exceeded",
                    "message": "API key spend limit exceeded",
                },
            },
            {
                "codex_error_info": "api_key_spend_limit_exceeded",
                "message": "API key spend limit exceeded",
            },
        ),
        # Structured HTTP 401 inside httpConnectionFailed (camelCase alias).
        (
            {
                "will_retry": False,
                "error": {
                    "codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 401}},
                    "message": "upstream auth rejected",
                },
            },
            {
                "codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 401}},
                "message": "upstream auth rejected",
            },
        ),
        # Structured HTTP 403 inside http_connection_failed (snake_case).
        (
            {
                "will_retry": False,
                "error": {
                    "codex_error_info": {
                        "http_connection_failed": {"http_status_code": 403}
                    },
                    "message": "Selected model is at capacity? No, forbidden",
                },
            },
            {
                "codex_error_info": {
                    "http_connection_failed": {"http_status_code": 403}
                },
                "message": "Selected model is at capacity? No, forbidden",
            },
        ),
        # Structured unauthorized enum.
        (
            {
                "will_retry": False,
                "error": {"codexErrorInfo": "unauthorized", "message": "token expired"},
            },
            {"codexErrorInfo": "unauthorized", "message": "token expired"},
        ),
    ],
)
def test_codex_backend_hard_vetoes_non_retryable_terminal_errors_even_after_will_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_event: dict[str, Any],
    turn_error: dict[str, Any],
):
    from rpent.stateless.contracts import (
        BackendTurnResult,
        is_non_retryable_error,
        is_transient_error,
        is_transient_turn_error,
    )

    _install_fake_codex_sdk(monkeypatch, None)

    class _RetryThenTerminalTurn:
        id = "t_veto"

        async def interrupt(self) -> None:
            pass

        async def stream(self):
            # Earlier recoverable reconnect event sets retry_count = 1.
            yield {
                "method": "error",
                "payload": {
                    "will_retry": True,
                    "error": {"message": "Reconnecting... 1/5"},
                },
            }
            # Final error is terminal auth/quota — MUST veto retry despite retry_count > 0.
            yield {"method": "error", "payload": error_event}
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "failed", "error": turn_error}},
            }

    class _FakeThread:
        id = "th_veto"

        async def turn(self, inputs, **kwargs):
            return _RetryThenTerminalTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=30.0)
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    assert res.status == "error"
    assert res.metadata["retries"] == 1
    assert res.retryable is False
    assert res.metadata["non_retryable"] is True
    assert res.metadata.get("retry_kind") is None
    assert is_transient_turn_error(res) is False

    # Also verify bare numbers in ordinary IDs do not trigger false positives/negatives.
    assert is_transient_error("order_id=429001 failed validation") is False
    assert is_transient_error("object 503 not found in scene") is False
    assert is_non_retryable_error("request_id=401999 timed out") is False
    assert is_transient_error("request_id=401999 timed out") is True
    assert is_transient_error("HTTP status 503 Service Unavailable") is True
    assert is_transient_error("unexpected status 429: too many requests") is True
    assert is_non_retryable_error("HTTP status 401") is True
    assert is_non_retryable_error("status_code=403") is True
    # Defense-in-depth at turn-error boundary: even if retryable=True was set, quota text is vetoed.
    assert (
        is_transient_turn_error(
            BackendTurnResult(
                code=None,
                status="error",
                error="You've hit your usage limit (usageLimitExceeded)",
                retryable=True,
            )
        )
        is False
    )


@pytest.mark.parametrize("hang_stage", ["init_audit", "thread_start", "thread_turn"])
def test_codex_backend_cancel_interrupts_hanging_init_and_startup_rpcs(
    hang_stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading
    import time

    asyncio_mod, backends_mod = _install_fake_codex_sdk(monkeypatch, None)
    monkeypatch.setattr(backends_mod, "_CLEANUP_TIMEOUT_S", 0.08)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "_codex_home"))
    monkeypatch.setenv("HOME", str(tmp_path))

    entered = threading.Event()
    closed_codex: list[bool] = []

    class _FakeThread:
        id = "th_hang"

        async def turn(self, inputs, **kwargs):
            if hang_stage == "thread_turn":
                entered.set()
                await asyncio_mod.sleep(30.0)
            raise AssertionError("should not reach stream")

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            self._closed = False
            if hang_stage == "init_audit":
                self._client = self

        async def _ensure_initialized(self) -> None:
            if hang_stage == "init_audit":
                entered.set()
                await asyncio_mod.sleep(30.0)

        @property
        def _sync(self):
            return self

        def _request_raw(self, method: str, params: dict[str, Any]):
            return {}

        async def _call_sync(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

        async def thread_start(self, **kwargs):
            if hang_stage == "thread_start":
                entered.set()
                await asyncio_mod.sleep(30.0)
            return _FakeThread()

        async def close(self) -> None:
            self._closed = True
            closed_codex.append(True)

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=60.0)

    def _cancel_once_entered() -> None:
        if entered.wait(timeout=5.0):
            backend.cancel()

    canceller = threading.Thread(target=_cancel_once_entered, daemon=True)
    canceller.start()
    started = time.monotonic()
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        canceller.join(timeout=2.0)
        backend.close()

    elapsed = time.monotonic() - started
    assert entered.is_set() is True
    assert res.status == "cancelled"
    assert elapsed < 3.0
    assert backend._needs_reset is True
    assert closed_codex, "abandoned Codex runtime must be closed upon startup cancel"


@pytest.mark.parametrize("hang_stage", ["init_audit", "thread_start", "thread_turn"])
def test_codex_backend_deadline_bounds_hanging_init_and_startup_rpcs(
    hang_stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import time

    asyncio_mod, backends_mod = _install_fake_codex_sdk(monkeypatch, None)
    monkeypatch.setattr(backends_mod, "_CLEANUP_TIMEOUT_S", 0.08)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "_codex_home"))
    monkeypatch.setenv("HOME", str(tmp_path))

    closed_codex: list[bool] = []

    class _FakeThread:
        id = "th_to"

        async def turn(self, inputs, **kwargs):
            if hang_stage == "thread_turn":
                await asyncio_mod.sleep(30.0)
            raise AssertionError("should not reach stream")

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            if hang_stage == "init_audit":
                self._client = self

        async def _ensure_initialized(self) -> None:
            if hang_stage == "init_audit":
                await asyncio_mod.sleep(30.0)

        @property
        def _sync(self):
            return self

        def _request_raw(self, method: str, params: dict[str, Any]):
            return {}

        async def _call_sync(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

        async def thread_start(self, **kwargs):
            if hang_stage == "thread_start":
                await asyncio_mod.sleep(30.0)
            return _FakeThread()

        async def close(self) -> None:
            closed_codex.append(True)

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=0.3)
    started = time.monotonic()
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        backend.close()

    elapsed = time.monotonic() - started
    assert res.status == "error"
    assert res.retryable is True
    assert "timed out" in (res.error or "").lower()
    assert elapsed < 3.0
    assert backend._needs_reset is True
    assert closed_codex, "abandoned Codex runtime must be closed upon startup timeout"


def test_codex_backend_stream_cancel_sends_single_bounded_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading

    asyncio_mod, backends_mod = _install_fake_codex_sdk(monkeypatch, None)
    monkeypatch.setattr(backends_mod, "_CLEANUP_TIMEOUT_S", 0.1)

    entered_stream = threading.Event()
    interrupt_count = 0

    class _StreamingTurn:
        id = "t_stream_cancel"

        async def interrupt(self) -> None:
            nonlocal interrupt_count
            interrupt_count += 1

        async def stream(self):
            entered_stream.set()
            await asyncio_mod.sleep(30.0)
            yield {
                "method": "turn/completed",
                "payload": {"turn": {"status": "interrupted"}},
            }

    class _FakeThread:
        id = "th_stream"

        async def turn(self, inputs, **kwargs):
            return _StreamingTurn()

    class _FakeCodex:
        def __init__(self, cfg) -> None:
            pass

        async def thread_start(self, **kwargs):
            return _FakeThread()

        async def close(self) -> None:
            pass

    sys.modules["openai_codex"].AsyncCodex = _FakeCodex
    backend = CodexStatelessBackend(output_dir=tmp_path, timeout_s=60.0)

    def _cancel_mid_stream() -> None:
        if entered_stream.wait(timeout=5.0):
            backend.cancel()

    canceller = threading.Thread(target=_cancel_mid_stream, daemon=True)
    canceller.start()
    try:
        res = backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        canceller.join(timeout=2.0)
        backend.close()

    assert res.status == "cancelled"
    assert interrupt_count == 1


def test_api_backend_reuses_persistent_event_loop_across_turns_with_httpx_async_client(
    monkeypatch: pytest.MonkeyPatch,
):
    """Multi-turn submit_turn reuses one event loop so httpx.AsyncClient never hits 'Event loop is closed'."""
    import asyncio
    import threading

    import httpx
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)

    seen_loops: list[asyncio.AbstractEventLoop] = []
    call_idx = 0

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        loop = asyncio.get_running_loop()
        if seen_loops and seen_loops[0].is_closed():
            # Mirrors httpcore.AsyncConnectionPool failing when turn 1's loop was closed.
            raise RuntimeError("Event loop is closed")
        seen_loops.append(loop)
        call_idx += 1
        payload = {
            "id": f"chatcmpl-{call_idx}",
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
                        "tool_calls": [
                            {
                                "id": f"call_{call_idx}",
                                "type": "function",
                                "function": {
                                    "name": "python",
                                    "arguments": json.dumps(
                                        {"code": f"step = {call_idx}"}
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 8,
                "total_tokens": 28,
            },
        }
        return httpx.Response(200, json=payload)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    model = OpenAIChatModel(
        "deepseek-chat",
        provider=OpenAIProvider(
            api_key="test-key",
            base_url="http://127.0.0.1:9999/v1",
            http_client=http_client,
        ),
    )
    backend = ApiStatelessBackend(model=model, timeout_s=15.0)
    try:
        for turn in (1, 2, 3):
            res = backend.submit_turn(
                turn=turn,
                next_cell_index=turn,
                system_prompt="SYS",
                user_text="{}",
                images=[],
            )
            assert res.status == "completed", res
            assert res.error is None
            assert res.code == f"step = {turn}"
        assert len(seen_loops) == 3
        assert seen_loops[0] is seen_loops[1] is seen_loops[2]
        assert not seen_loops[0].is_closed()
    finally:
        backend.close()
    assert seen_loops[0].is_closed()
    # Calling close() again is idempotent, and submit_turn after close returns cancelled.
    backend.close()
    after_close = backend.submit_turn(
        turn=4, next_cell_index=4, system_prompt="SYS", user_text="{}", images=[]
    )
    assert after_close.status == "cancelled"

    # Cross-thread cancel() interrupts an in-flight turn on the persistent runner loop.
    entered = threading.Event()

    async def _blocking_handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.sleep(30.0)
        return httpx.Response(200, json={})

    cancel_client = httpx.AsyncClient(transport=httpx.MockTransport(_blocking_handler))
    cancel_model = OpenAIChatModel(
        "deepseek-chat",
        provider=OpenAIProvider(
            api_key="test-key",
            base_url="http://127.0.0.1:9999/v1",
            http_client=cancel_client,
        ),
    )
    cancel_backend = ApiStatelessBackend(model=cancel_model, timeout_s=30.0)

    def _cancel_from_other_thread() -> None:
        if entered.wait(timeout=5.0):
            cancel_backend.cancel()

    worker = threading.Thread(target=_cancel_from_other_thread, daemon=True)
    worker.start()
    try:
        cancelled_res = cancel_backend.submit_turn(
            turn=1, next_cell_index=1, system_prompt="SYS", user_text="{}", images=[]
        )
    finally:
        worker.join(timeout=2.0)
        cancel_backend.close()
    assert entered.is_set() is True
    assert cancelled_res.status == "cancelled"


def test_api_backend_forwards_remaining_timeout_to_httpx_transport(
    monkeypatch: pytest.MonkeyPatch,
):
    """Per-request HTTP read timeout tracks remaining turn budget up to timeout_s."""
    import httpx
    from pydantic_ai._http import DEFAULT_HTTP_TIMEOUT
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from rpent.stateless import backends as backends_mod

    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)

    clock = {"now": 1000.0}
    monkeypatch.setattr(backends_mod.time, "monotonic", lambda: clock["now"])

    seen_timeouts: list[dict[str, Any]] = []
    # Attempt 1 (turn 1): invalid syntax -> triggers repair after simulated 125s spend.
    # Attempt 2 (turn 1): valid code -> completes with remaining 1675s.
    # Attempt 1 (turn 2): explicit per-turn timeout_s=95.0 -> valid code.
    scripted_codes = ["def bad(:", "step = 1", "step = 2"]

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        idx = len(seen_timeouts)
        seen_timeouts.append(dict(request.extensions.get("timeout") or {}))
        code = scripted_codes[idx]
        if idx == 0:
            clock["now"] += 125.0
        payload = {
            "id": f"chatcmpl-timeout-{idx + 1}",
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
                        "tool_calls": [
                            {
                                "id": f"call_t_{idx + 1}",
                                "type": "function",
                                "function": {
                                    "name": "python",
                                    "arguments": json.dumps({"code": code}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 8,
                "total_tokens": 28,
            },
        }
        return httpx.Response(200, json=payload)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    model = OpenAIChatModel(
        "deepseek-chat",
        provider=OpenAIProvider(
            api_key="test-key",
            base_url="http://127.0.0.1:9999/v1",
            http_client=http_client,
        ),
    )
    backend = ApiStatelessBackend(model=model, timeout_s=1800.0)
    try:
        res1 = backend.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="SYS",
            user_text="{}",
            images=[],
        )
        assert res1.status == "completed", res1
        assert res1.code == "step = 1"
        assert res1.requests == 2

        res2 = backend.submit_turn(
            turn=2,
            next_cell_index=2,
            system_prompt="SYS",
            user_text="{}",
            images=[],
            timeout_s=95.0,
        )
        assert res2.status == "completed", res2
        assert res2.code == "step = 2"
        assert res2.requests == 1
    finally:
        backend.close()

    assert len(seen_timeouts) == 3
    assert seen_timeouts[0]["read"] == pytest.approx(1800.0)
    assert seen_timeouts[1]["read"] == pytest.approx(1675.0)
    assert seen_timeouts[2]["read"] == pytest.approx(95.0)
    assert DEFAULT_HTTP_TIMEOUT == 600


def test_api_backend_timeout_setting_captured_and_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Per-attempt timeout tracks remaining budget, captures cleanly, and rejects non-finite values."""
    from rpent.stateless import backends as backends_mod

    clock = {"now": 500.0}
    monkeypatch.setattr(backends_mod.time, "monotonic", lambda: clock["now"])

    class _ClockAdvancingModel(_ScriptedModel):
        async def request(
            self,
            messages: list[Any],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            response = await super().request(
                messages, model_settings, model_request_parameters
            )
            if len(self.calls) == 1:
                clock["now"] += 5.0
            return response

    responses = [
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python", args={"code": "def bad(:"}, tool_call_id="c1"
                )
            ],
            finish_reason="tool_call",
        ),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="python", args={"code": "x = 1"}, tool_call_id="c2"
                )
            ],
            finish_reason="tool_call",
        ),
    ]
    model = _ClockAdvancingModel(responses, name="openai-chat:gpt-test")
    backend = ApiStatelessBackend(model=model, timeout_s=1800.0, output_dir=tmp_path)
    state = EnvState(tmp_path / "state")
    state.start_task(instruction="test", config=Payload("test", {}))
    backend.attach_capture(state, "conv-timeout")
    try:
        with pytest.raises(ValueError, match="finite"):
            backend.submit_turn(
                turn=1,
                next_cell_index=1,
                system_prompt="SYS",
                user_text="{}",
                images=[],
                timeout_s=float("inf"),
            )

        res = backend.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="SYS",
            user_text="{}",
            images=[],
        )
        assert res.status == "completed", res
        assert len(model.calls) == 2
        assert model.calls[0]["model_settings"]["timeout"] == pytest.approx(1800.0)
        # Attempt 2 sees remaining = 1800 - 5 = 1795.
        assert model.calls[1]["model_settings"]["timeout"] == pytest.approx(1795.0)
    finally:
        backend.close()

    state.end_task(status="completed", stop_reason="finish")
    traj_dir = state.save_planner_trajectory()
    planner_rows = [
        json.loads(line)
        for line in (traj_dir / "planners.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(planner_rows) == 2
    assert planner_rows[0]["request"]["data"]["model_settings"][
        "timeout"
    ] == pytest.approx(1800.0)
    assert planner_rows[1]["request"]["data"]["model_settings"][
        "timeout"
    ] == pytest.approx(1795.0)


def test_api_backend_accepts_standard_openai_config_and_requires_model(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="requires model"):
        ApiStatelessBackend()

    backend = ApiStatelessBackend(
        model="Qwen3.5-27B",
        base_url="http://127.0.0.1:8000/v1",
        api_key="test-openai-key",
        output_dir=tmp_path,
    )
    try:
        assert backend.model_name == "Qwen3.5-27B"
        assert not hasattr(backend, "set_session_id")
    finally:
        backend.close()
