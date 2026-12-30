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

"""Unit tests for client statelessness, capability protocols, and ActionModelProvider."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import (
    AliasChoices,
    AliasGenerator,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel

from components.sim.libero.wam_client import LiberoWAMClient
from components.sim.robotwin.wam_client import RoboTwinWAMClient
from rpent.components.models.client import BaseWAMClient
from rpent.tools import (
    BaseToolProvider,
    ToolCancelled,
    Toolkit,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
)
from rpent.tools.robot import (
    ActionModelClient,
    ActionModelDriver,
    ActionModelProvider,
    ActionModelRunResult,
    ChunkOutcome,
    EpisodeState,
    action_model,
    capabilities,
    run_action_model,
    step_actions_with_cancel,
)


class _StubHooks:
    def __init__(self) -> None:
        self._step = 0
        self.capture_calls = 0

    def capture(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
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


class _FakeDriver:
    def __init__(
        self,
        *,
        execute_fn: Any = None,
        state_fn: Any = None,
        obs_fn: Any = None,
    ) -> None:
        self._execute_fn = execute_fn
        self._state_fn = state_fn
        self._obs_fn = obs_fn
        self.closed = False

    def get_policy_observation(self) -> Any:
        return self._obs_fn() if self._obs_fn is not None else {"obs": 1}

    def execute_action_chunk(self, actions: Any) -> ChunkOutcome:
        if self._execute_fn is not None:
            return self._execute_fn(actions)
        return ChunkOutcome(steps_executed=len(actions))

    def episode_state(self) -> EpisodeState:
        return self._state_fn() if self._state_fn is not None else EpisodeState()

    def close(self) -> None:
        self.closed = True


class _FakeModel:
    def __init__(self, predict_fn: Any = None) -> None:
        self._predict_fn = predict_fn
        self.closed = False

    def predict(self, observation: Any) -> Any:
        if self._predict_fn is not None:
            return self._predict_fn(observation)
        return [1]

    def close(self) -> None:
        self.closed = True


class _StatelessAwareModel(_FakeModel):
    def __init__(self, *, is_stateless: bool, predict_fn: Any = None) -> None:
        super().__init__(predict_fn)
        self._is_stateless = is_stateless

    @property
    def is_stateless(self) -> bool:
        return self._is_stateless


def _rpc_with_meta(meta: dict[str, Any]) -> Any:
    rpc = Mock()
    rpc.call.return_value = meta
    return rpc


def _make_toolkit(
    provider: ActionModelProvider, *, action_model_available: bool = True
) -> tuple[Toolkit, _StubHooks]:
    hooks = _StubHooks()
    tk = Toolkit(
        memory=None,
        action_model_available=action_model_available,
        include_common_tools=False,
        hooks=hooks,
    )
    tk.mount(provider)
    return tk, hooks


def test_public_exports_and_protocol_conformance() -> None:
    assert set(action_model.__all__) == {
        "ActionModelProvider",
        "ActionModelRunResult",
        "ChunkOutcome",
        "run_action_model",
        "step_actions_with_cancel",
    }
    for name in (
        "ActionModelClient",
        "ActionModelDriver",
        "ChunkOutcome",
        "EpisodeState",
    ):
        assert name in capabilities.__all__
    assert isinstance(_FakeDriver(), ActionModelDriver)
    assert isinstance(_FakeModel(), ActionModelClient)
    assert not isinstance(object(), ActionModelDriver)
    assert not isinstance(object(), ActionModelClient)


def test_wam_client_uses_sessions_and_is_stateless() -> None:
    stateless = BaseWAMClient(_rpc_with_meta({"uses_sessions": False}))
    assert stateless.uses_sessions is False
    assert stateless.is_stateless is True

    stateful = BaseWAMClient(_rpc_with_meta({"uses_sessions": True}))
    assert stateful.uses_sessions is True
    assert stateful.is_stateless is False

    missing = BaseWAMClient(_rpc_with_meta({}))
    with pytest.raises(ValueError, match="missing required boolean 'uses_sessions'"):
        _ = missing.uses_sessions

    non_bool = BaseWAMClient(_rpc_with_meta({"uses_sessions": 0}))
    with pytest.raises(ValueError, match="must be a bool"):
        _ = non_bool.is_stateless

    assert (
        LiberoWAMClient(_rpc_with_meta({"uses_sessions": False})).is_stateless is True
    )
    assert (
        RoboTwinWAMClient(_rpc_with_meta({"uses_sessions": True})).is_stateless is False
    )


def test_episode_state_and_chunk_outcome_validation() -> None:
    assert EpisodeState().done is False
    assert EpisodeState(terminated=True).done is True
    assert EpisodeState(truncated=True).done is True
    for flag in ("terminated", "truncated"):
        with pytest.raises(ValueError, match=flag):
            EpisodeState(**{flag: 1})  # type: ignore[arg-type]

    assert ChunkOutcome(steps_executed=0).done is False
    assert ChunkOutcome(steps_executed=1, truncated=True).done is True
    for bad_steps in (True, False, -1):
        with pytest.raises(ValueError, match="steps_executed"):
            ChunkOutcome(steps_executed=bad_steps)  # type: ignore[arg-type]
    for flag in ("terminated", "truncated", "stopped"):
        with pytest.raises(ValueError, match=flag):
            ChunkOutcome(steps_executed=0, **{flag: 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_detail"):
        ChunkOutcome(steps_executed=0, stop_detail=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="details"):
        ChunkOutcome(steps_executed=0, details=["bad"])  # type: ignore[arg-type]


def test_step_actions_with_cancel_behaviors() -> None:
    for bad in ({"a": 1}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42):
        with pytest.raises(TypeError):
            step_actions_with_cancel(bad, step_action=Mock())  # type: ignore[arg-type]

    # Empty sequence checks episode_state once without cancel/stop_when.
    state_empty = Mock(return_value=EpisodeState(truncated=True))
    cancel_empty = Mock()
    stop_empty = Mock()
    empty = step_actions_with_cancel(
        [],
        step_action=Mock(),
        check_cancelled=cancel_empty,
        episode_state=state_empty,
        stop_when=stop_empty,
    )
    assert empty == ChunkOutcome(steps_executed=0, truncated=True)
    state_empty.assert_called_once()
    cancel_empty.assert_not_called()
    stop_empty.assert_not_called()

    # Already done skips all steps.
    step_mock = Mock()
    already_done = step_actions_with_cancel(
        [1, 2],
        step_action=step_mock,
        episode_state=lambda: EpisodeState(terminated=True),
    )
    assert already_done == ChunkOutcome(steps_executed=0, terminated=True)
    step_mock.assert_not_called()

    # Invalid episode_state return type fails fast.
    with pytest.raises(TypeError, match="EpisodeState"):
        step_actions_with_cancel([1], step_action=Mock(), episode_state=lambda: False)  # type: ignore[return-value]

    # stop_when reads episode_state once after firing.
    ran: list[np.ndarray] = []
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    stopped = step_actions_with_cancel(
        arr,
        step_action=lambda a: ran.append(a),
        episode_state=lambda: EpisodeState(terminated=len(ran) == 1),
        stop_when=lambda steps, _out: "contact" if steps == 1 else False,
    )
    assert len(ran) == 1
    assert stopped == ChunkOutcome(
        steps_executed=1, terminated=True, stopped=True, stop_detail="contact"
    )

    # Mid-chunk cancellation raises ToolCancelled.
    seen: list[int] = []

    def cancel_on_second() -> None:
        if len(seen) == 1:
            raise ToolCancelled("mid-chunk")

    with pytest.raises(ToolCancelled, match="mid-chunk"):
        step_actions_with_cancel(
            [10, 20], step_action=seen.append, check_cancelled=cancel_on_second
        )
    assert seen == [10]


def test_run_action_model_order_unpacking_and_stop_conditions() -> None:
    events: list[str] = []

    def check_cancelled() -> None:
        events.append("cancel")

    def execute_actions(actions: Any) -> ChunkOutcome:
        events.append(f"exec:{list(actions)}")
        return ChunkOutcome(steps_executed=len(actions), details={"n": len(actions)})

    result = run_action_model(
        prepare_input=lambda: (events.append("prepare"), {"k": 1})[1],
        predict=lambda inp: (events.append("predict"), {"actions": np.array([1, 2])})[
            1
        ],
        execute_actions=execute_actions,
        check_cancelled=check_cancelled,
        max_chunks=2,
    )
    assert result == ActionModelRunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=False,
        truncated=False,
        stop_reason="max_chunks",
        chunk_details=({"n": 2}, {"n": 2}),
    )
    assert events == [
        "cancel",
        "prepare",
        "cancel",
        "predict",
        "cancel",
        "exec:[np.int64(1), np.int64(2)]",
        "cancel",
        "prepare",
        "cancel",
        "predict",
        "cancel",
        "exec:[np.int64(1), np.int64(2)]",
    ]

    # Native 2D numpy ndarray prediction without decoder works.
    nd_res = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: np.zeros((3, 4)),
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert nd_res.chunks_executed == 1
    assert nd_res.steps_executed == 3

    # Non-action mappings and invalid sequences rejected.
    for bad in ({"obs": [1]}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42):
        with pytest.raises(TypeError):
            run_action_model(
                prepare_input=lambda: {},
                predict=lambda _inp, p=bad: p,
                execute_actions=Mock(),
            )

    # Empty actions stop with empty_actions and 0 chunks_executed.
    empty_exec = Mock()
    empty_res = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: [],
        execute_actions=empty_exec,
        max_chunks=3,
    )
    assert empty_res.chunks_executed == 0
    assert empty_res.stop_reason == "empty_actions"
    empty_exec.assert_not_called()

    # Pre- and post-prepare_input termination prevent predict().
    predict_skip = Mock()
    pre_done = run_action_model(
        prepare_input=Mock(),
        predict=predict_skip,
        execute_actions=Mock(),
        episode_state=lambda: EpisodeState(terminated=True),
    )
    assert pre_done.stop_reason == "episode_ended"
    assert pre_done.terminated is True
    predict_skip.assert_not_called()

    ended = False

    def refresh_end() -> dict[str, Any]:
        nonlocal ended
        ended = True
        return {}

    post_done = run_action_model(
        prepare_input=refresh_end,
        predict=predict_skip,
        execute_actions=Mock(),
        episode_state=lambda: EpisodeState(truncated=ended),
    )
    assert post_done.stop_reason == "episode_ended"
    assert post_done.truncated is True
    predict_skip.assert_not_called()

    # should_stop fires after chunk without re-polling episode_state.
    state_calls = 0

    def count_state() -> EpisodeState:
        nonlocal state_calls
        state_calls += 1
        return EpisodeState()

    stopped = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: [1, 2],
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        episode_state=count_state,
        should_stop=lambda o: "plateau" if o.steps_executed == 2 else None,
        max_chunks=3,
    )
    assert stopped.stop_reason == "stopped"
    assert stopped.stop_detail == "plateau"
    assert state_calls == 2  # pre-prepare + post-prepare only, NO post-chunk re-poll


def test_run_action_model_error_and_stateless_semantics() -> None:
    for exc in (
        ToolCancelled("cancel"),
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

    # 0-step chunk keeps stateless safety for chunk 2 predict failure.
    calls = 0

    def fail_second(_inp: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("down")
        return [1]

    with pytest.raises(ToolPreExecutionError, match="down") as exc_info:
        run_action_model(
            prepare_input=lambda: {},
            predict=fail_second,
            execute_actions=lambda _a: ChunkOutcome(steps_executed=0),
            max_chunks=2,
            predict_is_stateless=True,
        )
    assert exc_info.value.code == "action_model_predict_failed"


def test_provider_default_schema_stateless_detection_and_toolkit_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Default 1-field schema without prompt.
    driver = _FakeDriver()
    stateless_model = _StatelessAwareModel(
        is_stateless=True, predict_fn=Mock(side_effect=ValueError("bad chunk"))
    )
    provider = ActionModelProvider(
        driver=driver,
        model=stateless_model,
        max_chunks_default=2,
        max_chunks_cap=25,
    )
    assert isinstance(provider, BaseToolProvider)
    tool = provider.tools()[0]
    assert tool.spec._validate_json_schema is False
    assert set(tool.input_schema["properties"]) == {"max_chunks"}
    assert tool.input_schema["properties"]["max_chunks"]["default"] == 2
    assert tool.input_schema["properties"]["max_chunks"]["maximum"] == 25

    for bad_chunks in (0, -1, 26, True, False):
        with pytest.raises(ToolRefusedError, match="max_chunks") as exc_info:
            tool(max_chunks=bad_chunks)
        assert exc_info.value.code == "invalid_max_chunks"

    tk, hooks = _make_toolkit(provider)
    try:
        with caplog.at_level(logging.WARNING):
            res = tk.execute_tool("wam_act", {})
        assert res.is_error
        assert res.data == {
            "error": "Action model prediction failed: bad chunk",
            "code": "action_model_predict_failed",
        }
        assert res.execution_uncertain is False
        assert hooks.capture_calls == 0

        for bad_chunks in (True, False, 1.0, 0, -1, 26, None):
            bad_res = tk.execute_tool("wam_act", {"max_chunks": bad_chunks})
            assert bad_res.is_error
            assert bad_res.execution_uncertain is False
        assert hooks.capture_calls == 0
    finally:
        tk.close()
    assert not driver.closed
    assert not stateless_model.closed

    # Stateless model failing on chunk 2 AFTER steps_executed > 0 is execution_uncertain=True.
    chunk_calls = 0

    def _fail_chunk_2(_obs: Any) -> list[int]:
        nonlocal chunk_calls
        chunk_calls += 1
        if chunk_calls == 2:
            raise RuntimeError("chunk 2 down")
        return [1]

    chunk2_provider = ActionModelProvider(
        driver=driver,
        model=_StatelessAwareModel(is_stateless=True, predict_fn=_fail_chunk_2),
    )
    tk_c2, _ = _make_toolkit(chunk2_provider)
    try:
        res_c2 = tk_c2.execute_tool("wam_act", {"max_chunks": 2})
        assert res_c2.is_error
        assert res_c2.execution_uncertain is True
        assert "chunk 2 down" in str(res_c2.data["error"])
    finally:
        tk_c2.close()

    # Unknown client defaults fail-closed to stateful (execution_uncertain=True).
    unknown = _FakeModel(predict_fn=Mock(side_effect=RuntimeError("boom")))
    tk_u, _ = _make_toolkit(ActionModelProvider(driver=driver, model=unknown))
    try:
        res_u = tk_u.execute_tool("wam_act", {})
        assert res_u.is_error
        assert res_u.execution_uncertain is True
    finally:
        tk_u.close()

    # BaseWAMClient with missing uses_sessions fails at provider construction.
    bad_wam = BaseWAMClient(_rpc_with_meta({}))
    with pytest.raises(ValueError, match="uses_sessions"):
        ActionModelProvider(driver=driver, model=bad_wam)

    # action_model_available=False hides tool.
    tk_off, _ = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_off.list_tools() == ()
    finally:
        tk_off.close()


def test_provider_extra_args_validators_and_params_isolation() -> None:
    class _PromptArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        prompt: str

        @field_validator("prompt")
        @classmethod
        def _non_empty(cls, v: str) -> str:
            if not v.strip():
                raise ValueError("prompt must not be blank")
            return v.strip()

        @model_validator(mode="after")
        def _no_forbidden(self) -> _PromptArgs:
            if "forbidden" in self.prompt:
                raise ValueError("prompt contains forbidden word")
            return self

    seen: list[dict[str, Any]] = []

    def prepare(drv: ActionModelDriver, params: Any) -> Any:
        seen.append(dict(params))
        params["prompt"] = "mutated"
        return drv.get_policy_observation()

    provider = ActionModelProvider(
        driver=_FakeDriver(),
        model=_FakeModel(),
        extra_args=_PromptArgs,
        prepare_input=prepare,
    )
    tool = provider.tools()[0]
    assert tool.spec._validate_json_schema is False
    assert set(tool.input_schema["properties"]) == {"prompt", "max_chunks"}

    tk, _ = _make_toolkit(provider)
    try:
        ok = tk.execute_tool("wam_act", {"prompt": "  grasp mug  ", "max_chunks": 2})
        assert not ok.is_error
        assert seen == [{"prompt": "grasp mug"}, {"prompt": "grasp mug"}]
        assert ok.data["tool_result"]["chunks_executed"] == 2

        assert tk.execute_tool("wam_act", {"prompt": "   "}).is_error
        assert tk.execute_tool("wam_act", {"prompt": "forbidden"}).is_error
        assert tk.execute_tool("wam_act", {"prompt": "ok", "extra": 1}).is_error
    finally:
        tk.close()

    # Invalid extra_args configurations fail fast.
    class _Shadow(BaseModel):
        max_chunks: int = 1

    class _ShadowAlias(BaseModel):
        chunks: int = Field(default=1, alias="max_chunks")

    class _ShadowValAlias(BaseModel):
        chunks: int = Field(default=1, validation_alias="max_chunks")

    class _ShadowAliasChoices(BaseModel):
        chunks: int = Field(default=1, validation_alias=AliasChoices("n", "max_chunks"))

    class _ShadowAliasPath(BaseModel):
        chunks: int = Field(default=1, validation_alias=AliasPath("max_chunks", 0))

    class _AllowExtra(BaseModel):
        model_config = ConfigDict(extra="allow")
        note: str = ""

    class _CallableJse(BaseModel):
        model_config = ConfigDict(json_schema_extra=lambda s: s.update({"x": 1}))
        note: str = ""

    class _OverrideAdditionalProps(BaseModel):
        model_config = ConfigDict(json_schema_extra={"additionalProperties": True})
        note: str = ""

    class _OverrideProperties(BaseModel):
        model_config = ConfigDict(json_schema_extra={"properties": {"x": {}}})
        note: str = ""

    class _ComputedMaxChunks(BaseModel):
        note: str = ""

        @computed_field
        @property
        def max_chunks(self) -> int:
            return 1

    driver = _FakeDriver()
    model = _FakeModel()
    with pytest.raises(TypeError, match="BaseModel"):
        ActionModelProvider(
            driver=driver,
            model=model,
            extra_args=dict,
            prepare_input=prepare,  # type: ignore[arg-type]
        )
    for bad_cls in (
        _Shadow,
        _ShadowAlias,
        _ShadowValAlias,
        _ShadowAliasChoices,
        _ShadowAliasPath,
        _ComputedMaxChunks,
    ):
        with pytest.raises(ValueError, match="max_chunks"):
            ActionModelProvider(
                driver=driver, model=model, extra_args=bad_cls, prepare_input=prepare
            )
    with pytest.raises(ValueError, match="extra='allow'"):
        ActionModelProvider(
            driver=driver, model=model, extra_args=_AllowExtra, prepare_input=prepare
        )
    with pytest.raises(ValueError, match="callable json_schema_extra"):
        ActionModelProvider(
            driver=driver, model=model, extra_args=_CallableJse, prepare_input=prepare
        )
    with pytest.raises(ValueError, match="additionalProperties"):
        ActionModelProvider(
            driver=driver,
            model=model,
            extra_args=_OverrideAdditionalProps,
            prepare_input=prepare,
        )
    with pytest.raises(ValueError, match="properties"):
        ActionModelProvider(
            driver=driver,
            model=model,
            extra_args=_OverrideProperties,
            prepare_input=prepare,
        )
    with pytest.raises(ValueError, match="prepare_input"):
        ActionModelProvider(driver=driver, model=model, extra_args=_PromptArgs)

    # alias_generator / AliasGenerator must NOT rename max_chunks.
    class _CamelArgs(BaseModel):
        model_config = ConfigDict(alias_generator=to_camel)
        target_name: str = "cup"

    class _FullAliasGenArgs(BaseModel):
        model_config = ConfigDict(
            alias_generator=AliasGenerator(
                alias=to_camel,
                validation_alias=to_camel,
                serialization_alias=to_camel,
            )
        )
        target_name: str = "cup"

    class _CollideAliasGenArgs(BaseModel):
        model_config = ConfigDict(
            alias_generator=lambda n: "prompt" if n == "max_chunks" else n
        )
        prompt: str = "hi"

    for gen_cls, expected_key, payload_key in (
        (_CamelArgs, "targetName", "targetName"),
        (_FullAliasGenArgs, "targetName", "targetName"),
        (_CollideAliasGenArgs, "prompt", "prompt"),
    ):
        gen_provider = ActionModelProvider(
            driver=driver,
            model=model,
            extra_args=gen_cls,
            prepare_input=prepare,
        )
        gen_tool = gen_provider.tools()[0]
        assert set(gen_tool.input_schema["properties"]) == {expected_key, "max_chunks"}
        tk_gen, _ = _make_toolkit(gen_provider)
        try:
            gen_ok = tk_gen.execute_tool(
                "wam_act", {payload_key: "mug", "max_chunks": 2}
            )
            assert not gen_ok.is_error
            assert gen_ok.data["tool_result"]["chunks_executed"] == 2
        finally:
            tk_gen.close()

    # extra='ignore' and allow_inf_nan=True are overridden to strict defaults.
    class _LooseArgs(BaseModel):
        model_config = ConfigDict(extra="ignore", allow_inf_nan=True)
        weight: float = 1.0
        tags: list[str] = Field(default_factory=lambda: ["a"])

    seen_tags: list[list[str]] = []

    def _mutate_nested(drv: ActionModelDriver, params: Any) -> Any:
        seen_tags.append(list(params["tags"]))
        params["tags"].append("mutated")
        return drv.get_policy_observation()

    loose_provider = ActionModelProvider(
        driver=driver,
        model=model,
        extra_args=_LooseArgs,
        prepare_input=_mutate_nested,
    )
    tk_loose, _ = _make_toolkit(loose_provider)
    try:
        ok_nested = tk_loose.execute_tool("wam_act", {"max_chunks": 2})
        assert not ok_nested.is_error
        assert seen_tags == [["a"], ["a"]]
        assert tk_loose.execute_tool("wam_act", {"unknown": 1}).is_error
        assert tk_loose.execute_tool("wam_act", {"weight": float("nan")}).is_error
        assert tk_loose.execute_tool("wam_act", {"weight": float("inf")}).is_error
    finally:
        tk_loose.close()
    with pytest.raises(TypeError, match="ActionModelDriver"):
        ActionModelProvider(driver=object(), model=model)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ActionModelClient"):
        ActionModelProvider(driver=driver, model=object())  # type: ignore[arg-type]

    # decode_actions failure stays execution_uncertain=True even for stateless model.
    decode_err = ActionModelProvider(
        driver=driver,
        model=_StatelessAwareModel(
            is_stateless=True, predict_fn=lambda _i: {"raw": [1]}
        ),
        decode_actions=Mock(side_effect=ValueError("bad decode")),
    )
    tk_d, _ = _make_toolkit(decode_err)
    try:
        res_d = tk_d.execute_tool("wam_act", {})
        assert res_d.is_error
        assert res_d.execution_uncertain is True
        assert "bad decode" in str(res_d.data["error"])
        assert "action_model_predict_failed" not in str(res_d.data)
    finally:
        tk_d.close()

    custom_fmt = ActionModelProvider(
        driver=driver,
        model=model,
        format_result=lambda r: {"steps": r.steps_executed, "reason": r.stop_reason},
    )
    assert custom_fmt.tools()[0]().data == {"steps": 1, "reason": "max_chunks"}

    bad_fmt = ActionModelProvider(
        driver=driver,
        model=model,
        format_result=lambda _r: ["not_mapping"],  # type: ignore[return-value]
    )
    with pytest.raises(TypeError, match="mapping"):
        bad_fmt.tools()[0]()
