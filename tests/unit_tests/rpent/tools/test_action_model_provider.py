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

"""Unit tests for Tool.with_field_overrides, run_action_model, and ActionModelProvider."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Annotated, Any
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from rpent.tools import BaseToolProvider, Tool, ToolCancelled, Toolkit, ToolResult
from rpent.tools.base import ToolSpec
from rpent.tools.robot import (
    ActionModelProvider,
    ActionModelRunResult,
    ChunkOutcome,
    action_model,
    run_action_model,
    step_actions_with_cancel,
)


class _StubHooks:
    """Minimal EpisodeHooks stub that records captures without disk/camera deps."""

    def __init__(self) -> None:
        self._step = 0

    def capture(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        del command, result, elapsed_s
        self._step += 1
        return ToolResult(
            data={"step": self._step, "terminated": False, "truncated": False}
        )

    def initial_observation(self) -> ToolResult | None:
        return None

    def episode_status(self) -> dict[str, Any] | None:
        return {
            "done": False,
            "terminated": False,
            "truncated": False,
            "success": False,
        }

    def solved(self) -> bool:
        return False


def _make_toolkit(
    provider: ActionModelProvider,
    *,
    action_model_available: bool = True,
    prefix: str | None = None,
) -> Toolkit:
    tk = Toolkit(
        memory=None,
        action_model_available=action_model_available,
        include_common_tools=False,
        hooks=_StubHooks(),
    )
    tk.mount(provider, prefix=prefix)
    return tk


def test_action_model_public_exports() -> None:
    expected = {
        "ActionModelProvider",
        "ActionModelRunResult",
        "ChunkOutcome",
        "run_action_model",
        "step_actions_with_cancel",
    }
    assert set(action_model.__all__) == expected
    assert len(action_model.__all__) == 5
    for removed in (
        "no_prompt",
        "optional_prompt",
        "required_prompt",
        "TOOLKIT_RESERVED_KEYS",
        "default_format_result",
        "CheckCancelled",
        "PromptToolHook",
        "ResultFormatter",
        "ActionModelStopReason",
    ):
        assert not hasattr(action_model, removed)


def test_tool_with_field_overrides_preserves_metadata_and_model_config() -> None:
    class _Params(BaseModel):
        model_config = ConfigDict(
            extra="forbid",
            allow_inf_nan=False,
            populate_by_name=True,
            json_schema_extra={"additionalProperties": False},
        )
        tags: list[str] = Field(
            default_factory=lambda: ["base"],
            description="Tag list",
            json_schema_extra={"x-origin": "factory"},
        )
        target_id: int = Field(alias="targetId", description="Target identifier")
        count: Annotated[int, Field(ge=1, le=5, description="Original count")] = 1

    orig = Tool(
        spec=ToolSpec(
            name="demo",
            description="demo tool",
            _input_schema=_Params.model_json_schema(),
            args_schema=_Params,
        ),
        handler=lambda **kwargs: ToolResult(data=kwargs),
    )

    updated = orig.with_field_overrides(
        {
            "count": (Annotated[int, Field(ge=1, le=10, description="New count")], 3),
            "prompt": (Annotated[str, Field(min_length=1, description="Prompt")], ...),
        },
        model_name="demoCustomParameters",
    )

    assert updated.args_schema is not None
    assert updated.args_schema.model_config == _Params.model_config

    tags_field = updated.args_schema.model_fields["tags"]
    assert tags_field.default_factory is not None
    assert tags_field.description == "Tag list"
    assert tags_field.json_schema_extra == {"x-origin": "factory"}
    orig_tags_extra = _Params.model_fields["tags"].json_schema_extra
    assert isinstance(orig_tags_extra, dict)
    assert isinstance(tags_field.json_schema_extra, dict)
    assert tags_field.json_schema_extra is not orig_tags_extra
    tags_field.json_schema_extra["x-mutated"] = True
    assert "x-mutated" not in orig_tags_extra

    target_field = updated.args_schema.model_fields["target_id"]
    assert target_field.alias == "targetId"
    assert target_field.description == "Target identifier"

    props = updated.input_schema["properties"]
    assert props["tags"]["x-origin"] == "factory"
    assert props["tags"]["description"] == "Tag list"
    assert "targetId" in props
    assert props["count"]["maximum"] == 10
    assert props["prompt"]["minLength"] == 1
    assert "prompt" in updated.input_schema["required"]

    inst1 = updated.args_schema.model_validate(
        {"targetId": 7, "prompt": "go"}, strict=True
    )
    inst2 = updated.args_schema.model_validate(
        {"targetId": 8, "prompt": "go"}, strict=True
    )
    assert inst1.tags == ["base"]
    assert inst1.tags is not inst2.tags
    assert inst1.count == 3

    empty_override = orig.with_field_overrides({})
    assert empty_override.args_schema is not None
    assert set(empty_override.args_schema.model_fields) == set(_Params.model_fields)
    assert empty_override.input_schema["required"] == ["targetId"]
    assert (
        empty_override.args_schema.model_fields["tags"].json_schema_extra
        is not orig_tags_extra
    )

    flipped = orig.with_field_overrides(
        {
            "target_id": (int | None, Field(default=None, alias="targetId")),
            "count": (Annotated[int, Field(ge=1, le=5)], ...),
        }
    )
    assert set(flipped.input_schema["required"]) == {"count"}
    flipped_inst = flipped.args_schema.model_validate({"count": 2}, strict=True)  # type: ignore[union-attr]
    assert flipped_inst.target_id is None
    assert flipped_inst.count == 2

    no_schema_tool = Tool(
        spec=ToolSpec(name="raw", description="raw", _input_schema={"type": "object"}),
        handler=lambda: ToolResult(),
    )
    with pytest.raises(ValueError, match="args_schema"):
        no_schema_tool.with_field_overrides({"x": (int, 1)})


def test_run_action_model_order_and_chunk_context() -> None:
    events: list[str] = []

    def check_cancelled() -> None:
        events.append("cancel")

    @contextmanager
    def chunk_context(prompt: str | None):
        events.append(f"ctx_enter:{prompt}")
        try:
            yield
        finally:
            events.append("ctx_exit")

    def prepare_input(prompt: str | None) -> dict[str, Any]:
        events.append(f"prepare:{prompt}")
        return {"obs": len(events)}

    def predict(model_input: dict[str, Any]) -> dict[str, Any]:
        events.append(f"predict:{model_input['obs']}")
        return {"raw": [1, 2]}

    def decode_actions(pred: dict[str, Any], model_input: dict[str, Any]) -> list[int]:
        events.append(f"decode:{model_input['obs']}")
        return [x + 10 for x in pred["raw"]]

    def execute_actions(actions: list[int], cancel_fn) -> ChunkOutcome:
        assert cancel_fn is check_cancelled
        events.append(f"exec:{actions}")
        return ChunkOutcome(steps_executed=len(actions), details={"first": actions[0]})

    result = run_action_model(
        predict=predict,
        prepare_input=prepare_input,
        execute_actions=execute_actions,
        decode_actions=decode_actions,
        check_cancelled=check_cancelled,
        chunk_context=chunk_context,
        max_chunks=2,
        prompt="pick cup",
    )

    assert result == ActionModelRunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=False,
        truncated=False,
        stop_reason="completed",
        stop_detail=None,
        error=None,
        chunk_details=({"first": 11}, {"first": 11}),
        prompt_used="pick cup",
    )
    assert events == [
        "cancel",
        "prepare:pick cup",
        "cancel",
        "ctx_enter:pick cup",
        "predict:2",
        "decode:2",
        "cancel",
        "exec:[11, 12]",
        "ctx_exit",
        "cancel",
        "prepare:pick cup",
        "cancel",
        "ctx_enter:pick cup",
        "predict:11",
        "decode:11",
        "cancel",
        "exec:[11, 12]",
        "ctx_exit",
    ]


def test_run_action_model_skips_prepare_input_when_episode_ended() -> None:
    prepare = Mock()
    predict = Mock()
    execute = Mock()

    result = run_action_model(
        predict=predict,
        prepare_input=prepare,
        execute_actions=execute,
        is_terminated=lambda: True,
        is_truncated=lambda: False,
        max_chunks=3,
    )
    assert result.chunks_executed == 0
    assert result.steps_executed == 0
    assert result.terminated is True
    assert result.truncated is False
    assert result.stop_reason == "episode_ended"
    prepare.assert_not_called()
    predict.assert_not_called()
    execute.assert_not_called()


def test_run_action_model_empty_chunk_and_early_stop_hooks() -> None:
    execute = Mock()
    empty = run_action_model(
        predict=Mock(return_value=[]),
        prepare_input=lambda _p: {},
        execute_actions=execute,
        max_chunks=5,
    )
    assert empty.chunks_executed == 0
    assert empty.steps_executed == 0
    assert empty.stop_reason == "empty_chunk"
    execute.assert_not_called()

    # should_stop with string detail stops after chunk 1
    stopped = run_action_model(
        predict=lambda _x: [1, 2],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        should_stop=lambda outcome: "plateau" if outcome.steps_executed == 2 else None,
        max_chunks=4,
    )
    assert stopped.chunks_executed == 1
    assert stopped.steps_executed == 2
    assert stopped.stop_reason == "stopped"
    assert stopped.stop_detail == "plateau"

    # step_actions_with_cancel stop_when with string detail
    ran: list[int] = []
    outcome = step_actions_with_cancel(
        [1, 2, 3],
        step_action=ran.append,
        stop_when=lambda: "contact" if len(ran) == 1 else False,
    )
    assert ran == [1]
    assert outcome == ChunkOutcome(
        steps_executed=1,
        terminated=False,
        truncated=False,
        stopped=True,
        stop_detail="contact",
    )

    # Outcome.stopped propagates from execute_actions
    chunk_stopped = run_action_model(
        predict=lambda _x: [1, 2, 3],
        prepare_input=lambda _p: {},
        execute_actions=lambda _acts, _c: outcome,
        max_chunks=4,
    )
    assert chunk_stopped.chunks_executed == 1
    assert chunk_stopped.steps_executed == 1
    assert chunk_stopped.stop_reason == "stopped"
    assert chunk_stopped.stop_detail == "contact"

    # episode_ended takes priority over stop_when
    end_ran: list[int] = []
    end_outcome = step_actions_with_cancel(
        [1, 2],
        step_action=end_ran.append,
        is_terminated=lambda: len(end_ran) == 1,
        stop_when=lambda: "should_not_win" if len(end_ran) == 1 else False,
    )
    assert end_outcome == ChunkOutcome(
        steps_executed=1, terminated=True, truncated=False
    )


def test_run_action_model_cancel_propagation() -> None:
    prepare = Mock()
    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=Mock(),
            prepare_input=prepare,
            execute_actions=Mock(),
            check_cancelled=Mock(side_effect=ToolCancelled("early")),
        )
    prepare.assert_not_called()

    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=Mock(side_effect=ToolCancelled("during predict")),
            prepare_input=lambda _p: {},
            execute_actions=Mock(),
            predict_is_stateless=True,
        )

    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=lambda _x: [1],
            prepare_input=lambda _p: {},
            decode_actions=Mock(side_effect=ToolCancelled("during decode")),
            execute_actions=Mock(),
            predict_is_stateless=True,
        )

    seen: list[str] = []
    step_count = 0

    def check_mid() -> None:
        seen.append("cancel")
        if step_count == 1:
            raise ToolCancelled("mid-chunk")

    def step_action(item: int) -> None:
        nonlocal step_count
        step_count += 1
        seen.append(f"step:{item}")

    with pytest.raises(ToolCancelled, match="mid-chunk"):
        step_actions_with_cancel(
            [10, 20], step_action=step_action, check_cancelled=check_mid
        )
    assert seen == ["cancel", "step:10", "cancel"]


def test_stateless_vs_stateful_and_decode_error_handling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Stateless 0-step predict error -> tool_error with execution_uncertain=False
    stateless = ActionModelProvider(
        predict=Mock(side_effect=ValueError("bad chunk")),
        prepare_input=lambda _p: {},
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk1 = _make_toolkit(stateless)
    try:
        with caplog.at_level(logging.ERROR):
            res1 = tk1.execute_tool("act", {})
        assert res1.is_error
        assert res1.data["error"]["code"] == "action_model_predict_failed"
        assert res1.data["error"]["message"] == "bad chunk"
        assert res1.execution_uncertain is False
        assert "Stateless action-model prediction failed" in caplog.text
    finally:
        tk1.close()

    # Stateless chunk-2 predict error -> propagates with execution_uncertain=True
    calls = 0

    def fail_chunk_2(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 boom")
        return [1]

    chunk2 = ActionModelProvider(
        predict=fail_chunk_2,
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        predict_is_stateless=True,
    )
    tk2 = _make_toolkit(chunk2)
    try:
        res2 = tk2.execute_tool("act", {"max_chunks": 2})
        assert res2.is_error
        assert res2.execution_uncertain is True
    finally:
        tk2.close()

    # Stateful 0-step predict error -> propagates with execution_uncertain=True
    stateful = ActionModelProvider(
        predict=Mock(side_effect=ValueError("session broke")),
        prepare_input=lambda _p: {},
        execute_actions=Mock(),
        predict_is_stateless=False,
    )
    tk3 = _make_toolkit(stateful)
    try:
        res3 = tk3.execute_tool("act", {})
        assert res3.is_error
        assert res3.execution_uncertain is True
    finally:
        tk3.close()

    # decode_actions error is NOT caught as action_model_predict_failed even when stateless
    decode_err = ActionModelProvider(
        predict=lambda _inp: {"raw": [1]},
        prepare_input=lambda _p: {},
        decode_actions=Mock(side_effect=ValueError("bad decode")),
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk4 = _make_toolkit(decode_err)
    try:
        res4 = tk4.execute_tool("act", {})
        assert res4.is_error
        assert res4.execution_uncertain is True
        assert "bad decode" in str(res4.data["error"])
        assert "action_model_predict_failed" not in str(res4.data)
    finally:
        tk4.close()


def test_max_chunks_default_direct_call_matches_toolkit() -> None:
    calls = 0

    def predict(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        return [1]

    provider = ActionModelProvider(
        predict=predict,
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        max_chunks_default=3,
        max_chunks_cap=5,
    )
    direct = provider.act()
    assert not direct.is_error
    assert direct.data["chunks_executed"] == 3
    assert direct.data["steps_executed"] == 3
    assert "success" not in direct.data

    tk = _make_toolkit(provider)
    try:
        decl = tk.get_tool("act")
        assert decl is not None
        assert decl.input_schema["properties"]["max_chunks"]["maximum"] == 5
        assert "prompt" not in decl.input_schema["properties"]
        via_tk = tk.execute_tool("act", {})
        assert not via_tk.is_error
        assert via_tk.data["tool_result"]["chunks_executed"] == 3
        assert via_tk.data["tool_result"]["steps_executed"] == 3
        assert calls == 6
    finally:
        tk.close()

    for bad_chunks in (0, -1, 6, True, False):
        with pytest.raises(ValueError, match="max_chunks"):
            provider.act(max_chunks=bad_chunks)  # type: ignore[arg-type]


def test_tool_hook_enables_prompt_and_none_rejects_prompt() -> None:
    received: list[str | None] = []

    no_hook = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda p: (received.append(p), {})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
    )
    with pytest.raises(ValueError, match="tool_hook"):
        no_hook.act(prompt="forbidden")
    tk_no_hook = _make_toolkit(no_hook)
    try:
        rejected = tk_no_hook.execute_tool("act", {"prompt": "forbidden"})
        assert rejected.is_error
        assert received == []
    finally:
        tk_no_hook.close()

    def add_prompt(decl: Tool) -> Tool:
        return decl.with_field_overrides(
            {
                "prompt": (
                    Annotated[str, Field(min_length=1, description="Subtask prompt.")],
                    ...,
                )
            },
            model_name=f"{decl.name}WithPromptParameters",
        )

    with_hook = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda p: (received.append(p), {})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        tool_name="vla_act",
        tool_hook=add_prompt,
    )
    tk_hook = _make_toolkit(with_hook)
    try:
        decl = tk_hook.get_tool("vla_act")
        assert decl is not None
        assert "prompt" in decl.input_schema["required"]
        missing = tk_hook.execute_tool("vla_act", {})
        assert missing.is_error
        ok = tk_hook.execute_tool("vla_act", {"prompt": "grasp mug"})
        assert not ok.is_error
        assert received == ["grasp mug"]
        assert ok.data["tool_result"]["prompt_used"] == "grasp mug"
    finally:
        tk_hook.close()


def test_format_result_error_propagates_and_does_not_swallow() -> None:
    def boom(_r: ActionModelRunResult) -> dict[str, Any]:
        raise RuntimeError("formatter exploded")

    provider = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        format_result=boom,
    )
    with pytest.raises(RuntimeError, match="formatter exploded"):
        provider.act()

    tk = _make_toolkit(provider)
    try:
        res = tk.execute_tool("act", {})
        assert res.is_error
        assert res.execution_uncertain is True
        assert "formatter exploded" in str(res.data["error"])
    finally:
        tk.close()

    non_mapping = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        format_result=lambda _r: ["not", "a", "mapping"],  # type: ignore[return-value]
    )
    with pytest.raises(TypeError, match="mapping"):
        non_mapping.act()


def test_provider_validation_gating_and_borrowed_client_close() -> None:
    client = Mock()
    ok_kwargs: dict[str, Any] = {
        "predict": client.predict,
        "prepare_input": lambda p: p,
        "execute_actions": lambda _a, _c: ChunkOutcome(steps_executed=1),
    }

    with pytest.raises(ValueError, match="predict_is_stateless"):
        ActionModelProvider(**ok_kwargs, predict_is_stateless=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="predict_is_stateless"):
        run_action_model(**ok_kwargs, predict_is_stateless=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_chunks_cap"):
        ActionModelProvider(**ok_kwargs, max_chunks_cap=0)
    with pytest.raises(ValueError, match="max_chunks_default"):
        ActionModelProvider(**ok_kwargs, max_chunks_default=5, max_chunks_cap=4)
    with pytest.raises(ValueError, match="tool_name"):
        ActionModelProvider(**ok_kwargs, tool_name="  ")
    with pytest.raises(TypeError, match="tool_hook"):
        ActionModelProvider(**ok_kwargs, tool_hook="bad")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must return a Tool"):
        ActionModelProvider(**ok_kwargs, tool_hook=lambda _d: "nope").tools()  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError, match="preserve tool name"):
        ActionModelProvider(
            **ok_kwargs, tool_hook=lambda d: d.wrap(name="other")
        ).tools()
    with pytest.raises(ValueError, match="requires_action_model=True"):

        def _drop_flag(decl: Tool) -> Tool:
            from dataclasses import replace

            return replace(decl, spec=replace(decl.spec, requires_action_model=False))

        ActionModelProvider(**ok_kwargs, tool_hook=_drop_flag).tools()

    provider = ActionModelProvider(**ok_kwargs)
    assert isinstance(provider, BaseToolProvider)
    tk_disabled = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_disabled.list_tools() == ()
    finally:
        tk_disabled.close()
    client.close.assert_not_called()


def test_chunk_outcome_invalid_args() -> None:
    for bad_steps in (True, False, -1):
        with pytest.raises(ValueError, match="steps_executed"):
            ChunkOutcome(steps_executed=bad_steps)  # type: ignore[arg-type]
    for flag in ("terminated", "truncated", "stopped"):
        with pytest.raises(ValueError, match=flag):
            ChunkOutcome(steps_executed=0, **{flag: 1})  # type: ignore[arg-type]


def test_step_actions_with_cancel_empty_and_no_double_poll() -> None:
    term_empty = Mock(return_value=False)
    trunc_empty = Mock(return_value=True)
    cancel_empty = Mock()
    stop_empty = Mock(return_value=False)
    empty_outcome = step_actions_with_cancel(
        [],
        step_action=Mock(),
        check_cancelled=cancel_empty,
        is_terminated=term_empty,
        is_truncated=trunc_empty,
        stop_when=stop_empty,
    )
    assert empty_outcome == ChunkOutcome(
        steps_executed=0, terminated=False, truncated=True
    )
    term_empty.assert_called_once()
    trunc_empty.assert_called_once()
    cancel_empty.assert_not_called()
    stop_empty.assert_not_called()

    events: list[str] = []
    ran: list[int] = []
    term_calls = 0
    trunc_calls = 0
    stop_calls = 0

    def is_term() -> bool:
        nonlocal term_calls
        term_calls += 1
        events.append("term")
        return False

    def is_trunc() -> bool:
        nonlocal trunc_calls
        trunc_calls += 1
        events.append("trunc")
        return False

    def stop_when() -> bool:
        nonlocal stop_calls
        stop_calls += 1
        events.append("stop")
        return False

    outcome = step_actions_with_cancel(
        [1, 2, 3],
        step_action=lambda a: (ran.append(a), events.append(f"step:{a}")),
        check_cancelled=lambda: events.append("cancel"),
        is_terminated=is_term,
        is_truncated=is_trunc,
        stop_when=stop_when,
    )
    assert ran == [1, 2, 3]
    assert outcome == ChunkOutcome(steps_executed=3, terminated=False, truncated=False)
    assert term_calls == 4
    assert trunc_calls == 4
    assert stop_calls == 4
    assert events == [
        "cancel",
        "term",
        "trunc",
        "stop",
        "step:1",
        "term",
        "trunc",
        "stop",
        "cancel",
        "step:2",
        "term",
        "trunc",
        "stop",
        "cancel",
        "step:3",
        "term",
        "trunc",
        "stop",
    ]


def test_max_chunks_cap_above_20_via_toolkit() -> None:
    provider = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        max_chunks_cap=25,
    )
    tk = _make_toolkit(provider)
    try:
        decl = tk.get_tool("act")
        assert decl is not None
        assert decl.input_schema["properties"]["max_chunks"]["maximum"] == 25
        res = tk.execute_tool("act", {"max_chunks": 25})
        assert not res.is_error
        assert res.data["tool_result"]["chunks_executed"] == 25
        assert res.data["tool_result"]["steps_executed"] == 25
        over = tk.execute_tool("act", {"max_chunks": 26})
        assert over.is_error
    finally:
        tk.close()
