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

"""Unit tests for ToolPreExecutionError, run_action_model, and ActionModelProvider."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import ConfigDict, Field, create_model

from rpent.tools import (
    BaseToolProvider,
    Tool,
    ToolCancelled,
    Toolkit,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
)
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
        self.capture_calls = 0

    def capture(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        del command, result, elapsed_s
        self.capture_calls += 1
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
) -> tuple[Toolkit, _StubHooks]:
    hooks = _StubHooks()
    tk = Toolkit(
        memory=None,
        action_model_available=action_model_available,
        include_common_tools=False,
        hooks=hooks,
    )
    tk.mount(provider, prefix=prefix)
    return tk, hooks


def _provider(**overrides: Any) -> ActionModelProvider:
    kwargs: dict[str, Any] = {
        "tool_name": "act",
        "description": "Execute bounded action-model chunks.",
        "predict": lambda _inp: [1],
        "build_input": lambda _params: {},
        "execute_actions": lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
    }
    kwargs.update(overrides)
    return ActionModelProvider(**kwargs)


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
    assert not hasattr(ActionModelProvider, "act")


def test_pre_execution_and_refused_errors_through_toolkit() -> None:
    hooks = _StubHooks()
    tk = Toolkit(memory=None, include_common_tools=False, hooks=hooks)
    tk.add_tool(
        Tool(
            spec=ToolSpec(
                name="legacy_refuse",
                description="legacy",
                _input_schema={"type": "object", "properties": {}},
            ),
            handler=lambda: (_ for _ in ()).throw(ToolRefusedError("nope")),
        )
    )
    tk.add_tool(
        Tool(
            spec=ToolSpec(
                name="coded_refuse",
                description="coded refuse",
                _input_schema={"type": "object", "properties": {}},
            ),
            handler=lambda: (_ for _ in ()).throw(
                ToolRefusedError("bad arg", code="invalid_arg")
            ),
        )
    )
    tk.add_tool(
        Tool(
            spec=ToolSpec(
                name="pre_exec_fail",
                description="pre exec",
                _input_schema={"type": "object", "properties": {}},
            ),
            handler=lambda: (_ for _ in ()).throw(
                ToolPreExecutionError("model down", code="predict_failed")
            ),
        )
    )
    try:
        r_legacy = tk.execute_tool("legacy_refuse", {})
        assert r_legacy.is_error
        assert r_legacy.data == {"error": "nope"}
        assert "code" not in r_legacy.data
        assert "success" not in r_legacy.data
        assert r_legacy.execution_uncertain is False

        r_refuse = tk.execute_tool("coded_refuse", {})
        assert r_refuse.is_error
        assert r_refuse.data == {"error": "bad arg", "code": "invalid_arg"}
        assert "success" not in r_refuse.data
        assert r_refuse.execution_uncertain is False

        r_pre = tk.execute_tool("pre_exec_fail", {})
        assert r_pre.is_error
        assert r_pre.data == {"error": "model down", "code": "predict_failed"}
        assert "success" not in r_pre.data
        assert r_pre.execution_uncertain is False

        assert hooks.capture_calls == 0
    finally:
        tk.close()


def test_run_action_model_order_and_result() -> None:
    events: list[str] = []

    def check_cancelled() -> None:
        events.append("cancel")

    def prepare_input() -> dict[str, Any]:
        events.append("prepare")
        return {"obs": len(events)}

    def predict(model_input: dict[str, Any]) -> dict[str, Any]:
        events.append(f"predict:{model_input['obs']}")
        return {"raw": [1, 2]}

    def decode_actions(pred: dict[str, Any], model_input: dict[str, Any]) -> list[int]:
        events.append(f"decode:{model_input['obs']}")
        return [x + 10 for x in pred["raw"]]

    def execute_actions(actions: list[int], cancel_fn: Any) -> ChunkOutcome:
        assert cancel_fn is check_cancelled
        events.append(f"exec:{actions}")
        return ChunkOutcome(steps_executed=len(actions), details={"first": actions[0]})

    result = run_action_model(
        prepare_input=prepare_input,
        predict=predict,
        execute_actions=execute_actions,
        decode_actions=decode_actions,
        check_cancelled=check_cancelled,
        max_chunks=2,
    )

    assert result == ActionModelRunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=False,
        truncated=False,
        stop_reason="max_chunks",
        stop_detail=None,
        chunk_details=({"first": 11}, {"first": 11}),
    )
    assert events == [
        "cancel",
        "prepare",
        "cancel",
        "predict:2",
        "decode:2",
        "cancel",
        "exec:[11, 12]",
        "cancel",
        "prepare",
        "cancel",
        "predict:9",
        "decode:9",
        "cancel",
        "exec:[11, 12]",
    ]


def test_run_action_model_termination_before_and_after_prepare_input() -> None:
    prepare = Mock()
    predict = Mock()
    execute = Mock()

    res_before = run_action_model(
        prepare_input=prepare,
        predict=predict,
        execute_actions=execute,
        is_terminated=lambda: True,
        is_truncated=lambda: False,
        max_chunks=3,
    )
    assert res_before.chunks_executed == 0
    assert res_before.steps_executed == 0
    assert res_before.terminated is True
    assert res_before.truncated is False
    assert res_before.stop_reason == "episode_ended"
    prepare.assert_not_called()
    predict.assert_not_called()
    execute.assert_not_called()

    # Termination discovered during prepare_input prevents predict().
    ended = False

    def refresh_and_end() -> dict[str, Any]:
        nonlocal ended
        ended = True
        return {}

    predict_after = Mock()
    res_after = run_action_model(
        prepare_input=refresh_and_end,
        predict=predict_after,
        execute_actions=execute,
        is_terminated=lambda: ended,
        is_truncated=lambda: False,
        max_chunks=2,
    )
    assert res_after.chunks_executed == 0
    assert res_after.steps_executed == 0
    assert res_after.terminated is True
    assert res_after.stop_reason == "episode_ended"
    predict_after.assert_not_called()
    execute.assert_not_called()


def test_run_action_model_zero_step_outcome_preserves_stateless_safety() -> None:
    calls = 0

    def predict(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 predict down")
        return [1]

    with pytest.raises(ToolPreExecutionError, match="chunk 2 predict down") as exc_info:
        run_action_model(
            prepare_input=lambda: {},
            predict=predict,
            execute_actions=lambda _acts, _c: ChunkOutcome(steps_executed=0),
            max_chunks=2,
            predict_is_stateless=True,
        )
    assert exc_info.value.code == "action_model_predict_failed"

    # Zero-step chunk does not increment chunks_executed.
    zero = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: [1],
        execute_actions=lambda _acts, _c: ChunkOutcome(steps_executed=0),
        max_chunks=2,
    )
    assert zero.chunks_executed == 0
    assert zero.steps_executed == 0
    assert zero.stop_reason == "max_chunks"


def test_run_action_model_rejects_non_action_sequences_without_decoder() -> None:
    for bad_pred in ({"actions": [1]}, "abc", b"abc", bytearray(b"abc"), 42):
        with pytest.raises(TypeError, match="Sequence"):
            run_action_model(
                prepare_input=lambda: {},
                predict=lambda _inp, p=bad_pred: p,
                execute_actions=Mock(),
            )


def test_run_action_model_empty_chunk_and_early_stop_hooks() -> None:
    execute = Mock()
    empty = run_action_model(
        prepare_input=lambda: {},
        predict=Mock(return_value=[]),
        execute_actions=execute,
        max_chunks=5,
    )
    assert empty.chunks_executed == 0
    assert empty.steps_executed == 0
    assert empty.stop_reason == "empty_chunk"
    execute.assert_not_called()

    stopped = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _x: [1, 2],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        should_stop=lambda outcome: "plateau" if outcome.steps_executed == 2 else None,
        max_chunks=4,
    )
    assert stopped.chunks_executed == 1
    assert stopped.steps_executed == 2
    assert stopped.stop_reason == "stopped"
    assert stopped.stop_detail == "plateau"

    ran: list[int] = []
    outcome = step_actions_with_cancel(
        [1, 2, 3],
        step_action=lambda a: (ran.append(a), a * 10)[1],
        stop_when=lambda steps, res: "contact" if steps == 1 and res == 10 else False,
    )
    assert ran == [1]
    assert outcome == ChunkOutcome(
        steps_executed=1,
        terminated=False,
        truncated=False,
        stopped=True,
        stop_detail="contact",
    )

    chunk_stopped = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _x: [1, 2, 3],
        execute_actions=lambda _acts, _c: outcome,
        max_chunks=4,
    )
    assert chunk_stopped.chunks_executed == 1
    assert chunk_stopped.steps_executed == 1
    assert chunk_stopped.stop_reason == "stopped"
    assert chunk_stopped.stop_detail == "contact"

    end_ran: list[int] = []
    end_outcome = step_actions_with_cancel(
        [1, 2],
        step_action=end_ran.append,
        is_terminated=lambda: len(end_ran) == 1,
        stop_when=lambda _steps, _res: "should_not_win",
    )
    assert end_outcome == ChunkOutcome(
        steps_executed=1, terminated=True, truncated=False
    )


def test_run_action_model_cancel_and_error_propagation() -> None:
    prepare = Mock()
    with pytest.raises(ToolCancelled):
        run_action_model(
            prepare_input=prepare,
            predict=Mock(),
            execute_actions=Mock(),
            check_cancelled=Mock(side_effect=ToolCancelled("early")),
        )
    prepare.assert_not_called()

    for exc in (
        ToolCancelled("during predict"),
        ToolRefusedError("refused", code="r"),
        ToolPreExecutionError("pre", code="p"),
    ):
        with pytest.raises(type(exc)):
            run_action_model(
                prepare_input=lambda: {},
                predict=Mock(side_effect=exc),
                execute_actions=Mock(),
                predict_is_stateless=True,
            )

    with pytest.raises(ToolCancelled):
        run_action_model(
            prepare_input=lambda: {},
            predict=lambda _x: [1],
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
    stateless = _provider(
        predict=Mock(side_effect=ValueError("bad chunk")),
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk1, hooks1 = _make_toolkit(stateless)
    try:
        with caplog.at_level(logging.WARNING):
            res1 = tk1.execute_tool("act", {})
        assert res1.is_error
        assert res1.data == {
            "error": "bad chunk",
            "code": "action_model_predict_failed",
        }
        assert "success" not in res1.data
        assert res1.execution_uncertain is False
        assert hooks1.capture_calls == 0
        assert "Stateless action-model prediction failed" in caplog.text
    finally:
        tk1.close()

    calls = 0

    def fail_chunk_2(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 boom")
        return [1]

    chunk2 = _provider(predict=fail_chunk_2, predict_is_stateless=True)
    tk2, _ = _make_toolkit(chunk2)
    try:
        res2 = tk2.execute_tool("act", {"max_chunks": 2})
        assert res2.is_error
        assert res2.execution_uncertain is True
    finally:
        tk2.close()

    stateful = _provider(
        predict=Mock(side_effect=ValueError("session broke")),
        execute_actions=Mock(),
        predict_is_stateless=False,
    )
    tk3, _ = _make_toolkit(stateful)
    try:
        res3 = tk3.execute_tool("act", {})
        assert res3.is_error
        assert res3.execution_uncertain is True
    finally:
        tk3.close()

    decode_err = _provider(
        predict=lambda _inp: {"raw": [1]},
        decode_actions=Mock(side_effect=ValueError("bad decode")),
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk4, _ = _make_toolkit(decode_err)
    try:
        res4 = tk4.execute_tool("act", {})
        assert res4.is_error
        assert res4.execution_uncertain is True
        assert "bad decode" in str(res4.data["error"])
        assert "action_model_predict_failed" not in str(res4.data)
    finally:
        tk4.close()


def test_default_tool_schema_and_toolkit_execution() -> None:
    calls = 0

    def predict(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        return [1]

    provider = _provider(predict=predict, max_chunks_default=3, max_chunks_cap=5)
    decl = provider.tools()[0]
    assert decl.spec._validate_json_schema is False
    assert decl.input_schema["properties"]["max_chunks"]["maximum"] == 5
    assert decl.input_schema["properties"]["max_chunks"]["default"] == 3
    assert "prompt" not in decl.input_schema["properties"]

    direct = decl()
    assert not direct.is_error
    assert direct.data["chunks_executed"] == 3
    assert direct.data["steps_executed"] == 3
    assert direct.data["stop_reason"] == "max_chunks"
    assert "success" not in direct.data

    tk, _ = _make_toolkit(provider)
    try:
        via_tk = tk.execute_tool("act", {})
        assert not via_tk.is_error
        assert via_tk.data["tool_result"]["chunks_executed"] == 3
        assert via_tk.data["tool_result"]["steps_executed"] == 3
        assert calls == 6
    finally:
        tk.close()

    for bad_chunks in (0, -1, 6, True, False):
        with pytest.raises(ToolRefusedError, match="max_chunks") as exc_info:
            decl(max_chunks=bad_chunks)
        assert exc_info.value.code == "invalid_max_chunks"


def test_wrap_tool_adds_prompt_subclass_and_renames_max_chunks() -> None:
    seen_params: list[dict[str, Any]] = []

    def add_prompt(decl: Tool) -> Tool:
        assert decl.args_schema is not None

        class PromptArgs(decl.args_schema):  # type: ignore[valid-type,misc]
            prompt: str | None = None

        return decl.wrap(args_schema=PromptArgs)

    with_prompt = _provider(
        tool_name="vla_act",
        build_input=lambda params: (seen_params.append(dict(params)), {})[1],
        wrap_tool=add_prompt,
    )
    tk, _ = _make_toolkit(with_prompt)
    try:
        ok = tk.execute_tool("vla_act", {"prompt": "grasp mug", "max_chunks": 2})
        assert not ok.is_error
        assert seen_params == [{"prompt": "grasp mug"}, {"prompt": "grasp mug"}]
    finally:
        tk.close()

    def rename_chunks(decl: Tool) -> Tool:
        chunks_model = create_model(
            "RenamedChunksArgs",
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            chunks=(int, Field(default=1, ge=1, le=5)),
        )
        return decl.wrap(
            args_schema=chunks_model,
            transform_args=lambda kw: {"max_chunks": kw["chunks"]},
        )

    renamed = _provider(wrap_tool=rename_chunks)
    tk2, _ = _make_toolkit(renamed)
    try:
        res = tk2.execute_tool("act", {"chunks": 3})
        assert not res.is_error
        assert res.data["tool_result"]["chunks_executed"] == 3
    finally:
        tk2.close()


def test_wrap_tool_invariant_enforcement() -> None:
    def _bad(wrap_fn: Any) -> None:
        _provider(wrap_tool=wrap_fn).tools()

    with pytest.raises(TypeError, match="must return a Tool"):
        _bad(lambda _d: "nope")
    with pytest.raises(ValueError, match="preserve tool name"):
        _bad(lambda d: d.wrap(name="other"))
    with pytest.raises(ValueError, match="requires_action_model=True"):
        _bad(lambda d: replace(d, spec=replace(d.spec, requires_action_model=False)))
    with pytest.raises(ValueError, match="readonly=False"):
        _bad(lambda d: d.wrap(readonly=True))
    with pytest.raises(ValueError, match="lock_group='robot'"):
        _bad(lambda d: d.wrap(lock_group="workspace", observation_mode="none"))
    with pytest.raises(ValueError, match="exclusive=True"):
        _bad(lambda d: d.wrap(exclusive=False, observation_mode="none"))
    with pytest.raises(ValueError, match="observation_mode"):
        _bad(lambda d: d.wrap(observation_mode="none"))
    with pytest.raises(ValueError, match="preserve_result=True"):
        _bad(lambda d: d.wrap(preserve_result=False))
    with pytest.raises(ValueError, match="may_have_side_effects_on_error=True"):
        _bad(lambda d: d.wrap(uncertain_on_error=False))

    def _allow_extra(decl: Tool) -> Tool:
        assert decl.args_schema is not None

        class ExtraArgs(decl.args_schema):  # type: ignore[valid-type,misc]
            model_config = ConfigDict(extra="allow", allow_inf_nan=False)

        return decl.wrap(args_schema=ExtraArgs)

    with pytest.raises(ValueError, match="extra='forbid'"):
        _bad(_allow_extra)

    def _drop_max_chunks(decl: Tool) -> Tool:
        no_chunks = create_model(
            "NoChunksArgs",
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            note=(str | None, None),
        )
        return decl.wrap(args_schema=no_chunks)

    with pytest.raises(ValueError, match="removed 'max_chunks'"):
        _bad(_drop_max_chunks)

    with pytest.raises(ValueError, match="args_schema"):
        _bad(lambda d: d.wrap(args_schema=None))

    with pytest.raises(ValueError, match="args_schema"):
        _bad(
            lambda d: d.wrap(
                input_schema={"type": "object", "properties": {"x": {"type": "string"}}}
            )
        )

    def _drop_max_chunks_with_result_wrap(decl: Tool) -> Tool:
        no_chunks = create_model(
            "NoChunksResultOnlyArgs",
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            note=(str | None, None),
        )
        return decl.wrap(args_schema=no_chunks, transform_result=lambda r: r)

    execute = Mock(return_value=ChunkOutcome(steps_executed=1))
    sneaky = _provider(
        execute_actions=execute,
        wrap_tool=_drop_max_chunks_with_result_wrap,
    )
    tk, hooks = _make_toolkit(sneaky)
    try:
        res = tk.execute_tool("act", {"note": "hi"})
        assert res.is_error
        assert res.data["code"] == "invalid_max_chunks"
        assert isinstance(res.data["error"], str)
        assert "success" not in res.data
        assert res.execution_uncertain is False
        assert hooks.capture_calls == 0
        execute.assert_not_called()
    finally:
        tk.close()


def test_build_input_params_isolated_across_chunks() -> None:
    seen: list[dict[str, Any]] = []

    def add_prompt(decl: Tool) -> Tool:
        assert decl.args_schema is not None

        class PromptArgs(decl.args_schema):  # type: ignore[valid-type,misc]
            prompt: str | None = None

        return decl.wrap(args_schema=PromptArgs)

    def build_input(params: dict[str, Any]) -> dict[str, Any]:
        seen.append(dict(params))
        params["prompt"] = "mutated"
        params["leaked"] = True
        return {}

    provider = _provider(build_input=build_input, wrap_tool=add_prompt)
    tk, _ = _make_toolkit(provider)
    try:
        res = tk.execute_tool("act", {"prompt": "pick cup", "max_chunks": 2})
        assert not res.is_error
        assert seen == [{"prompt": "pick cup"}, {"prompt": "pick cup"}]
    finally:
        tk.close()


def test_format_result_custom_and_errors() -> None:
    custom = _provider(
        format_result=lambda r: {"steps": r.steps_executed, "reason": r.stop_reason}
    )
    out = custom.tools()[0]()
    assert out.data == {"steps": 1, "reason": "max_chunks"}

    boom_provider = _provider(
        format_result=Mock(side_effect=RuntimeError("formatter exploded"))
    )
    with pytest.raises(RuntimeError, match="formatter exploded"):
        boom_provider.tools()[0]()

    tk, _ = _make_toolkit(boom_provider)
    try:
        res = tk.execute_tool("act", {})
        assert res.is_error
        assert res.execution_uncertain is True
        assert "formatter exploded" in str(res.data["error"])
    finally:
        tk.close()

    non_mapping = _provider(format_result=lambda _r: ["not", "a", "mapping"])  # type: ignore[return-value]
    with pytest.raises(TypeError, match="mapping"):
        non_mapping.tools()[0]()


def test_provider_validation_gating_and_borrowed_client_close() -> None:
    client = Mock()
    ok_kwargs: dict[str, Any] = {
        "tool_name": "act",
        "description": "Execute action model.",
        "predict": client.predict,
        "build_input": lambda p: p,
        "execute_actions": lambda _a, _c: ChunkOutcome(steps_executed=1),
    }

    with pytest.raises(ValueError, match="predict_is_stateless"):
        ActionModelProvider(**ok_kwargs, predict_is_stateless=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="predict_is_stateless"):
        run_action_model(
            prepare_input=lambda: {},
            predict=client.predict,
            execute_actions=lambda _a, _c: ChunkOutcome(steps_executed=1),
            predict_is_stateless=0,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="max_chunks_cap"):
        ActionModelProvider(**ok_kwargs, max_chunks_cap=0)
    with pytest.raises(ValueError, match="max_chunks_default"):
        ActionModelProvider(**ok_kwargs, max_chunks_default=5, max_chunks_cap=4)
    with pytest.raises(ValueError, match="tool_name"):
        ActionModelProvider(**{**ok_kwargs, "tool_name": "  "})
    with pytest.raises(ValueError, match="description"):
        ActionModelProvider(**{**ok_kwargs, "description": "  "})
    with pytest.raises(ValueError, match="namespace"):
        ActionModelProvider(**ok_kwargs, namespace="  ")

    provider = ActionModelProvider(**ok_kwargs)
    assert isinstance(provider, BaseToolProvider)
    tk_disabled, _ = _make_toolkit(provider, action_model_available=False)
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
    with pytest.raises(ValueError, match="stop_detail"):
        ChunkOutcome(steps_executed=0, stop_detail=123)  # type: ignore[arg-type]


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

    def stop_when(steps: int, _res: Any) -> bool:
        nonlocal stop_calls
        stop_calls += 1
        events.append(f"stop:{steps}")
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
    assert stop_calls == 3
    assert events == [
        "term",
        "trunc",
        "cancel",
        "step:1",
        "term",
        "trunc",
        "stop:1",
        "cancel",
        "step:2",
        "term",
        "trunc",
        "stop:2",
        "cancel",
        "step:3",
        "term",
        "trunc",
        "stop:3",
    ]


def test_max_chunks_cap_above_20_via_toolkit() -> None:
    provider = _provider(max_chunks_cap=25)
    tk, _ = _make_toolkit(provider)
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
