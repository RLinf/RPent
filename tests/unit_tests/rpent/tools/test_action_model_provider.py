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

"""Unit tests for ActionModelProvider, run_action_model, prompt hooks, and formatting."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import Mock

import pytest

from rpent.tools import BaseToolProvider, Tool, ToolCancelled, Toolkit, ToolResult
from rpent.tools.robot import (
    TOOLKIT_RESERVED_KEYS,
    ActionModelProvider,
    ActionModelRunResult,
    ChunkOutcome,
    default_format_result,
    no_prompt,
    optional_prompt,
    required_prompt,
    run_action_model,
    step_actions_with_cancel,
)


class _StubHooks:
    """Minimal EpisodeHooks stub that records captures without disk/camera deps."""

    def __init__(self) -> None:
        self.captures: list[dict[str, Any]] = []
        self._step = 0

    def capture(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        self._step += 1
        self.captures.append(
            {"command": command, "result": result, "elapsed_s": elapsed_s}
        )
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


# ---------------------------------------------------------------------------
# Pure-function rollout: run_action_model & step_actions_with_cancel
# ---------------------------------------------------------------------------


def test_run_action_model_executes_in_strict_order_and_passes_input_to_decode() -> None:
    events: list[str] = []

    def check_cancelled() -> None:
        events.append("cancel")

    def prepare_input(prompt: str | None) -> dict[str, Any]:
        events.append(f"prepare:{prompt}")
        return {"obs": len(events), "prompt": prompt}

    def is_episode_over() -> bool:
        events.append("is_over")
        return False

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
        decode_actions=decode_actions,
        execute_actions=execute_actions,
        is_episode_over=is_episode_over,
        check_cancelled=check_cancelled,
        max_chunks=2,
        prompt="pick cup",
        model_id="test-vla",
    )

    assert result == ActionModelRunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=False,
        truncated=False,
        stop_reason="completed",
        chunk_details=({"first": 11}, {"first": 11}),
        model_id="test-vla",
        prompt_used="pick cup",
        error=None,
    )
    # Chunk 1 + Chunk 2 exact order:
    # cancel -> prepare -> is_over -> cancel -> predict -> decode -> cancel -> exec -> is_over
    assert events == [
        "cancel",
        "prepare:pick cup",
        "is_over",
        "cancel",
        "predict:2",
        "decode:2",
        "cancel",
        "exec:[11, 12]",
        "is_over",
        "cancel",
        "prepare:pick cup",
        "is_over",
        "cancel",
        "predict:11",
        "decode:11",
        "cancel",
        "exec:[11, 12]",
        "is_over",
    ]


def test_run_action_model_refreshes_obs_before_checking_episode_over() -> None:
    obs_state = {"terminated": False, "truncated": False}
    predict = Mock()
    execute = Mock()

    def prepare_input(_prompt: str | None) -> dict[str, Any]:
        # Simulates env.get_obs() discovering episode is already terminated.
        obs_state["terminated"] = True
        return dict(obs_state)

    result = run_action_model(
        predict=predict,
        prepare_input=prepare_input,
        execute_actions=execute,
        is_terminated=lambda: obs_state["terminated"],
        is_truncated=lambda: obs_state["truncated"],
        max_chunks=3,
    )
    assert result.chunks_executed == 0
    assert result.steps_executed == 0
    assert result.terminated is True
    assert result.truncated is False
    assert result.stop_reason == "episode_ended"
    predict.assert_not_called()
    execute.assert_not_called()


def test_run_action_model_stops_immediately_on_empty_chunk_instead_of_spinning() -> (
    None
):
    predict = Mock(return_value=[])
    result = run_action_model(
        predict=predict,
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        max_chunks=5,
    )
    assert predict.call_count == 1
    assert result.chunks_executed == 1
    assert result.steps_executed == 0
    assert result.terminated is False
    assert result.truncated is False
    assert result.stop_reason == "empty_chunk"


def test_run_action_model_stops_early_on_chunk_terminated_or_truncated() -> None:
    calls = 0

    def execute_actions(_actions: Any, _cancel) -> ChunkOutcome:
        nonlocal calls
        calls += 1
        return ChunkOutcome(steps_executed=2, terminated=(calls == 2))

    result = run_action_model(
        predict=lambda inp: [0, 1],
        prepare_input=lambda _p: {},
        execute_actions=execute_actions,
        max_chunks=5,
    )
    assert result.chunks_executed == 2
    assert result.steps_executed == 4
    assert result.terminated is True
    assert result.truncated is False
    assert result.stop_reason == "episode_ended"


def test_run_action_model_propagates_tool_cancelled_at_every_stage() -> None:
    # 1. Cancelled before prepare_input
    prepare = Mock()
    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=Mock(),
            prepare_input=prepare,
            execute_actions=Mock(),
            check_cancelled=Mock(side_effect=ToolCancelled("early")),
        )
    prepare.assert_not_called()

    # 2. Cancelled inside predict (even when predict_is_stateless=True)
    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=Mock(side_effect=ToolCancelled("during predict")),
            prepare_input=lambda _p: {},
            execute_actions=Mock(),
            predict_is_stateless=True,
        )

    # 3. Cancelled after predict, before execute_actions
    cancel_count = 0

    def cancel_before_exec() -> None:
        nonlocal cancel_count
        cancel_count += 1
        if cancel_count == 3:
            raise ToolCancelled("before exec")

    execute = Mock()
    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=lambda _x: [1, 2],
            prepare_input=lambda _p: {},
            execute_actions=execute,
            check_cancelled=cancel_before_exec,
        )
    execute.assert_not_called()


def test_run_action_model_stateless_vs_stateful_prediction_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Stateless failure at 0 steps: logged and returned as error result
    with caplog.at_level(logging.ERROR):
        res = run_action_model(
            predict=Mock(side_effect=ValueError("bad chunk shape")),
            prepare_input=lambda _p: {},
            execute_actions=Mock(),
            predict_is_stateless=True,
            model_id="stateless-wam",
        )
    assert res.stop_reason == "error"
    assert res.error == "bad chunk shape"
    assert res.chunks_executed == 0
    assert res.steps_executed == 0
    assert res.model_id == "stateless-wam"
    assert "Stateless action-model prediction failed" in caplog.text

    # Stateful (default) failure at 0 steps: must propagate (execution_uncertain=True)
    with pytest.raises(ValueError, match="server session broken"):
        run_action_model(
            predict=Mock(side_effect=ValueError("server session broken")),
            prepare_input=lambda _p: {},
            execute_actions=Mock(),
            predict_is_stateless=False,
        )

    # Stateless failure on chunk 2 (>0 steps already executed): must propagate!
    call_idx = 0

    def fail_on_second(_inp: Any) -> list[int]:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise RuntimeError("chunk 2 boom")
        return [1]

    with pytest.raises(RuntimeError, match="chunk 2 boom"):
        run_action_model(
            predict=fail_on_second,
            prepare_input=lambda _p: {},
            execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
            max_chunks=2,
            predict_is_stateless=True,
        )


def test_step_actions_with_cancel_checks_before_every_step_and_stops_on_done() -> None:
    seen: list[str] = []
    step_count = 0

    def check_cancelled() -> None:
        seen.append("cancel")
        if step_count == 2:
            raise ToolCancelled("mid-chunk stop")

    def step_action(a: int) -> None:
        nonlocal step_count
        step_count += 1
        seen.append(f"step:{a}")

    with pytest.raises(ToolCancelled, match="mid-chunk stop"):
        step_actions_with_cancel(
            [10, 20, 30],
            step_action=step_action,
            check_cancelled=check_cancelled,
        )
    assert seen == ["cancel", "step:10", "cancel", "step:20", "cancel"]

    # Normal early termination
    executed: list[int] = []
    outcome = step_actions_with_cancel(
        [1, 2, 3],
        step_action=executed.append,
        is_terminated=lambda: len(executed) == 2,
        is_truncated=lambda: False,
    )
    assert outcome == ChunkOutcome(steps_executed=2, terminated=True, truncated=False)
    assert executed == [1, 2]

    # Already truncated before step 0 -> executes zero steps
    step_fn = Mock()
    pre_done = step_actions_with_cancel(
        [1, 2],
        step_action=step_fn,
        is_terminated=lambda: False,
        is_truncated=lambda: True,
    )
    assert pre_done == ChunkOutcome(steps_executed=0, terminated=False, truncated=True)
    step_fn.assert_not_called()


def test_default_format_result_has_no_success_and_omits_empty_optional_fields() -> None:
    res = ActionModelRunResult(
        chunks_executed=1,
        steps_executed=3,
        terminated=False,
        truncated=False,
        stop_reason="completed",
        chunk_details=({},),
    )
    payload = default_format_result(res)
    assert payload == {
        "chunks_executed": 1,
        "steps_executed": 3,
        "terminated": False,
        "truncated": False,
        "stop_reason": "completed",
    }
    assert "success" not in payload
    assert "chunk_details" not in payload
    assert "model_id" not in payload
    assert "prompt_used" not in payload

    rich = ActionModelRunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=True,
        truncated=False,
        stop_reason="episode_ended",
        chunk_details=({"n": 2}, {"n": 2}),
        model_id="pi0",
        prompt_used="open drawer",
    )
    rich_payload = default_format_result(rich)
    assert rich_payload["model_id"] == "pi0"
    assert rich_payload["prompt_used"] == "open drawer"
    assert rich_payload["chunk_details"] == [{"n": 2}, {"n": 2}]
    assert "success" not in rich_payload


# ---------------------------------------------------------------------------
# Prompt hooks: no_prompt / optional_prompt / required_prompt (zero schema lying)
# ---------------------------------------------------------------------------


def test_prompt_hook_no_prompt_strips_prompt_and_rejects_extra_prompt() -> None:
    received_prompts: list[str | None] = []
    provider = ActionModelProvider(
        predict=lambda inp: [1],
        prepare_input=lambda p: (received_prompts.append(p), {"p": p})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        tool_name="wam_act",
        prompt_tool_hook=no_prompt,
    )
    tk, _ = _make_toolkit(provider)
    try:
        decl = tk.get_tool("wam_act")
        assert decl is not None
        assert "prompt" not in decl.input_schema["properties"]
        assert "prompt" not in decl.input_schema.get("required", [])
        assert decl.requires_action_model is True
        assert decl.lock_group == "robot"
        assert decl.observation_mode == "auto"
        assert decl.preserve_result is True
        assert decl.may_have_side_effects_on_error is True

        # Passing prompt must be rejected by Pydantic extra="forbid"
        rejected = tk.execute_tool("wam_act", {"prompt": "hello"})
        assert rejected.is_error
        assert received_prompts == []

        # Valid call without prompt succeeds
        ok = tk.execute_tool("wam_act", {"max_chunks": 1})
        assert not ok.is_error
        assert received_prompts == [None]
        assert ok.data["tool_result"]["steps_executed"] == 1
    finally:
        tk.close()


def test_prompt_hook_optional_prompt_accepts_omitted_null_and_string_and_fills_default() -> (
    None
):
    received_prompts: list[str | None] = []
    provider = ActionModelProvider(
        predict=lambda inp: [1],
        prepare_input=lambda p: (received_prompts.append(p), {"p": p})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        tool_name="vla_act",
        prompt_tool_hook=optional_prompt(default_prompt="default task"),
    )
    tk, _ = _make_toolkit(provider)
    try:
        decl = tk.get_tool("vla_act")
        assert decl is not None
        prompt_prop = decl.input_schema["properties"]["prompt"]
        assert prompt_prop["type"] == ["string", "null"]
        assert prompt_prop["minLength"] == 1
        assert "prompt" not in decl.input_schema.get("required", [])

        # Blank string rejected
        blank = tk.execute_tool("vla_act", {"prompt": "   "})
        assert blank.is_error
        assert received_prompts == []

        # Omitted and explicit None receive default_prompt
        res1 = tk.execute_tool("vla_act", {})
        assert not res1.is_error
        res2 = tk.execute_tool("vla_act", {"prompt": None})
        assert not res2.is_error
        res3 = tk.execute_tool("vla_act", {"prompt": "  grasp mug "})
        assert not res3.is_error
        assert received_prompts == ["default task", "default task", "grasp mug"]
        assert res3.data["tool_result"]["prompt_used"] == "grasp mug"
    finally:
        tk.close()


def test_prompt_hook_optional_prompt_without_default_passes_none_and_omits_prompt_used() -> (
    None
):
    received_prompts: list[str | None] = []
    provider = ActionModelProvider(
        predict=lambda inp: [1],
        prepare_input=lambda p: (received_prompts.append(p), {"p": p})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        tool_name="vla_act",
        prompt_tool_hook=optional_prompt(),
    )
    tk, _ = _make_toolkit(provider)
    try:
        res1 = tk.execute_tool("vla_act", {})
        res2 = tk.execute_tool("vla_act", {"prompt": None})
        res3 = tk.execute_tool("vla_act", {"prompt": "open box"})
        assert not res1.is_error and not res2.is_error and not res3.is_error
        assert received_prompts == [None, None, "open box"]
        assert "prompt_used" not in res1.data["tool_result"]
        assert "prompt_used" not in res2.data["tool_result"]
        assert res3.data["tool_result"]["prompt_used"] == "open box"
    finally:
        tk.close()

    with pytest.raises(ValueError, match="min_length"):
        optional_prompt(default_prompt="hi", min_length=5)
    with pytest.raises(ValueError, match="max_length"):
        optional_prompt(default_prompt="too long", max_length=3)


def test_prompt_hook_required_prompt_enforces_non_empty_string() -> None:
    received_prompts: list[str | None] = []
    provider = ActionModelProvider(
        predict=lambda inp: [1],
        prepare_input=lambda p: (received_prompts.append(p), {"p": p})[1],
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        tool_name="lingbot_act",
        prompt_tool_hook=required_prompt(description="Exact subtask prompt."),
    )
    tk, _ = _make_toolkit(provider)
    try:
        decl = tk.get_tool("lingbot_act")
        assert decl is not None
        assert decl.input_schema["required"] == ["prompt"]
        assert decl.input_schema["properties"]["prompt"]["type"] == "string"
        assert decl.input_schema["properties"]["prompt"]["minLength"] == 1

        # Missing / None / empty / whitespace rejected before execution
        for bad in ({}, {"prompt": None}, {"prompt": ""}, {"prompt": "   "}):
            res = tk.execute_tool("lingbot_act", bad)
            assert res.is_error, f"Expected error for {bad!r}"
        assert received_prompts == []

        ok = tk.execute_tool("lingbot_act", {"prompt": "place block on plate"})
        assert not ok.is_error
        assert received_prompts == ["place block on plate"]
        assert ok.data["tool_result"]["prompt_used"] == "place block on plate"
    finally:
        tk.close()


# ---------------------------------------------------------------------------
# format_result hook, reserved-key protection, and Toolkit integration
# ---------------------------------------------------------------------------


def test_format_result_custom_mapping_succeeds() -> None:
    provider = ActionModelProvider(
        predict=lambda _inp: [1, 2],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        format_result=lambda r: {
            "total_steps": r.steps_executed,
            "done": r.stop_reason == "episode_ended",
        },
    )
    tk, _ = _make_toolkit(provider)
    try:
        res = tk.execute_tool("act", {})
        assert not res.is_error
        assert res.data["tool_result"] == {"total_steps": 2, "done": False}
    finally:
        tk.close()


@pytest.mark.parametrize("reserved_key", sorted(TOOLKIT_RESERVED_KEYS))
def test_format_result_rejects_reserved_toolkit_keys_with_certain_execution(
    reserved_key: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        format_result=lambda r: {
            "steps_executed": r.steps_executed,
            reserved_key: "bad",
        },
    )
    tk, _ = _make_toolkit(provider)
    try:
        with caplog.at_level(logging.ERROR):
            res = tk.execute_tool("act", {})
        assert res.is_error
        assert res.data["code"] == "result_format_failed"
        assert res.data["steps_executed"] == 1
        assert res.execution_uncertain is False
        assert "format_result failed" in caplog.text
    finally:
        tk.close()


def test_format_result_exception_or_non_mapping_returns_structured_error() -> None:
    for bad_formatter in (
        lambda _r: (_ for _ in ()).throw(RuntimeError("boom")),
        lambda _r: ["not", "a", "mapping"],  # type: ignore[return-value]
    ):
        provider = ActionModelProvider(
            predict=lambda _inp: [1],
            prepare_input=lambda _p: {},
            execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
            model_id="demo-vla",
            prompt_tool_hook=optional_prompt(),
            format_result=bad_formatter,
        )
        tk, _ = _make_toolkit(provider)
        try:
            res = tk.execute_tool("act", {"prompt": "reach"})
            assert res.is_error
            assert res.data["code"] == "result_format_failed"
            assert res.data["model_id"] == "demo-vla"
            assert res.data["prompt_used"] == "reach"
            assert res.execution_uncertain is False
        finally:
            tk.close()


def test_toolkit_execution_uncertain_stateless_vs_stateful_predict_error() -> None:
    # Stateless 0-step predict error -> execution_uncertain=False
    stateless = ActionModelProvider(
        predict=Mock(side_effect=ValueError("invalid chunk")),
        prepare_input=lambda _p: {},
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk1, _ = _make_toolkit(stateless)
    try:
        res1 = tk1.execute_tool("act", {})
        assert res1.is_error
        assert res1.data["code"] == "action_model_predict_failed"
        assert res1.execution_uncertain is False
    finally:
        tk1.close()

    # Stateful 0-step predict error -> propagates to Toolkit -> execution_uncertain=True
    stateful = ActionModelProvider(
        predict=Mock(side_effect=ValueError("session broke")),
        prepare_input=lambda _p: {},
        execute_actions=Mock(),
        predict_is_stateless=False,
    )
    tk2, _ = _make_toolkit(stateful)
    try:
        res2 = tk2.execute_tool("act", {})
        assert res2.is_error
        assert res2.execution_uncertain is True
    finally:
        tk2.close()

    # Stateless model failing on chunk 2 (>0 steps already executed) -> execution_uncertain=True
    calls = 0

    def fail_chunk_two(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 timeout")
        return [1]

    chunk2_fail = ActionModelProvider(
        predict=fail_chunk_two,
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        predict_is_stateless=True,
    )
    tk3, _ = _make_toolkit(chunk2_fail)
    try:
        res3 = tk3.execute_tool("act", {"max_chunks": 2})
        assert res3.is_error
        assert res3.execution_uncertain is True
    finally:
        tk3.close()


def test_toolkit_action_model_available_gate_and_prefix_mounting() -> None:
    provider = ActionModelProvider(
        predict=lambda _inp: [1],
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=len(acts)),
        max_chunks_default=2,
        max_chunks_cap=5,
    )

    # action_model_available=False hides the tool at mount time
    tk_disabled, _ = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_disabled.list_tools() == ()
    finally:
        tk_disabled.close()

    # prefix="wam" produces "wam_act" with custom chunk bounds
    tk_prefixed, _ = _make_toolkit(provider, action_model_available=True, prefix="wam")
    try:
        decl = tk_prefixed.get_tool("wam_act")
        assert decl is not None
        assert decl.input_schema["properties"]["max_chunks"]["maximum"] == 5
        too_high = tk_prefixed.execute_tool("wam_act", {"max_chunks": 6})
        assert too_high.is_error
        res = tk_prefixed.execute_tool("wam_act", {})
        assert not res.is_error
        assert res.data["tool_result"]["chunks_executed"] == 2
    finally:
        tk_prefixed.close()


def test_provider_close_is_noop_and_does_not_close_borrowed_client() -> None:
    client = Mock()
    provider = ActionModelProvider(
        predict=client.predict,
        prepare_input=lambda _p: {},
        execute_actions=lambda acts, _c: ChunkOutcome(steps_executed=1),
    )
    assert isinstance(provider, BaseToolProvider)
    tk, _ = _make_toolkit(provider)
    tk.close()
    client.close.assert_not_called()


def test_provider_validates_construction_arguments() -> None:
    ok_kwargs: dict[str, Any] = {
        "predict": lambda x: x,
        "prepare_input": lambda p: p,
        "execute_actions": lambda a, c: ChunkOutcome(steps_executed=1),
    }
    with pytest.raises(ValueError, match="max_chunks_cap"):
        ActionModelProvider(**ok_kwargs, max_chunks_cap=0)
    with pytest.raises(ValueError, match="max_chunks_default"):
        ActionModelProvider(**ok_kwargs, max_chunks_default=5, max_chunks_cap=4)
    with pytest.raises(ValueError, match="tool_name"):
        ActionModelProvider(**ok_kwargs, tool_name="  ")
    with pytest.raises(TypeError, match="prompt_tool_hook"):
        ActionModelProvider(**ok_kwargs, prompt_tool_hook="bad")  # type: ignore[arg-type]

    # Hook returning non-Tool raises TypeError on tools()
    bad_hook_provider = ActionModelProvider(
        **ok_kwargs,
        prompt_tool_hook=lambda _decl: "not-a-tool",  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(TypeError, match="must return a Tool"):
        bad_hook_provider.tools()

    # Custom @tool hook preserving Tool contract works
    def custom_desc_hook(decl: Tool) -> Tool:
        return no_prompt(decl).wrap(description="Custom description.")

    custom = ActionModelProvider(**ok_kwargs, prompt_tool_hook=custom_desc_hook)
    assert custom.tools()[0].description == "Custom description."

    # Direct Python call enforces max_chunks bounds (including rejecting bool)
    for bad_chunks in (0, -1, 21, True, False):
        with pytest.raises(ValueError, match="max_chunks"):
            custom.act(max_chunks=bad_chunks)  # type: ignore[arg-type]


def test_toolkit_tool_cancelled_propagates_with_uncertain_flag() -> None:
    provider = ActionModelProvider(
        predict=Mock(side_effect=ToolCancelled("user aborted")),
        prepare_input=lambda _p: {},
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    tk, _ = _make_toolkit(provider)
    try:
        res = tk.execute_tool("act", {})
        assert res.is_error
        assert res.data["code"] == "tool_cancelled"
        assert res.data["interrupted"] is True
        assert res.execution_uncertain is True
    finally:
        tk.close()


def test_decode_actions_error_respects_stateless_and_cancel_rules() -> None:
    # ToolCancelled inside decode_actions always propagates
    with pytest.raises(ToolCancelled):
        run_action_model(
            predict=lambda _x: {"raw": [1]},
            prepare_input=lambda _p: {},
            decode_actions=Mock(side_effect=ToolCancelled("decode cancel")),
            execute_actions=Mock(),
            predict_is_stateless=True,
        )

    # ValueError inside decode_actions on stateless 0-step returns error result
    res = run_action_model(
        predict=lambda _x: {"raw": [1]},
        prepare_input=lambda _p: {},
        decode_actions=Mock(side_effect=ValueError("bad decode")),
        execute_actions=Mock(),
        predict_is_stateless=True,
    )
    assert res.stop_reason == "error"
    assert res.error == "bad decode"
    assert res.steps_executed == 0
