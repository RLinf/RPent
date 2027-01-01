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

"""Unit tests for R12 ActionModelProvider and step_actions_with_cancel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from rpent.session import EnvState, Payload
from rpent.session.env_capture import (
    CapturingEnvClient,
    ToolCallCapture,
    current_tool_call,
)
from rpent.tools import (
    BaseToolProvider,
    ToolCancelled,
    Toolkit,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
    tool,
)
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ChunkOutcome,
    EpisodeState,
    RunResult,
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


class _FakeModel:
    is_stateless = False

    def __init__(self, predict_fn: Any = None, *, reset_fn: Any = None) -> None:
        self._predict_fn = predict_fn
        self._reset_fn = reset_fn
        self.reset_calls = 0

    def predict(self, observation: Any) -> Any:
        return self._predict_fn(observation) if self._predict_fn is not None else [1]

    def reset(self) -> None:
        self.reset_calls += 1
        if self._reset_fn is not None:
            self._reset_fn()


class _StatelessAwareModel(_FakeModel):
    def __init__(
        self, *, is_stateless: bool, predict_fn: Any = None, reset_fn: Any = None
    ) -> None:
        super().__init__(predict_fn, reset_fn=reset_fn)
        self._is_stateless = is_stateless

    @property
    def is_stateless(self) -> bool:
        return self._is_stateless


class _CustomMapping(Mapping[str, Any]):
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _am_tool(name: str = "act") -> Any:
    def _fn() -> ToolResult:
        """Action-model tool stub."""
        return ToolResult(data={})

    _fn.__name__ = name
    return tool(requires_action_model=True)(_fn)


def _make_provider(
    model: Any = None,
    *,
    namespace: str = "robot.test_am",
    env: Any = None,
    check_cancelled: Any = None,
    episode_state: Any = None,
    tool_fn: Any = None,
) -> ActionModelProvider:
    return ActionModelProvider(
        namespace,
        tool_fn if tool_fn is not None else _am_tool(),
        model=model if model is not None else _FakeModel(),
        env=env,
        check_cancelled=check_cancelled,
        episode_state=episode_state,
    )


def _make_capture(tmp_path: Any) -> tuple[ToolCallCapture, CapturingEnvClient]:
    state = EnvState(tmp_path)
    state.start_task(instruction="Move.", config=Payload("json", {}))
    tool_call_id = state.register_tool_call(
        planner_id=None, name="act", arguments=Payload("json", {})
    )
    capture = ToolCallCapture(state, tool_call_id)
    env = CapturingEnvClient(Mock(), state)
    return capture, env


def _make_toolkit(
    *providers: ActionModelProvider, action_model_available: bool = True
) -> tuple[Toolkit, _StubHooks]:
    hooks = _StubHooks()
    tk = Toolkit(
        memory=None,
        action_model_available=action_model_available,
        include_common_tools=False,
        hooks=hooks,
    )
    for provider in providers:
        tk.mount(provider)
    return tk, hooks


def test_provider_constructor_validation_and_toolkit_registration() -> None:
    model = _FakeModel()
    am_a = _am_tool("act_a")
    am_b = _am_tool("act_b")

    @tool
    def regular_tool() -> ToolResult:
        """Non action-model tool."""
        return ToolResult(data={})

    with pytest.raises(ValueError, match="requires a model and >= 1 tool"):
        ActionModelProvider("robot.test_am", am_a, model=None)
    with pytest.raises(ValueError, match="requires a model and >= 1 tool"):
        ActionModelProvider("robot.test_am", model=model)
    with pytest.raises(TypeError, match="requires action-model Tools"):
        ActionModelProvider("robot.test_am", regular_tool, model=model)
    with pytest.raises(TypeError, match="requires action-model Tools"):
        ActionModelProvider("robot.test_am", lambda: ToolResult(data={}), model=model)  # type: ignore[arg-type]

    class _NoPredict:
        is_stateless = False

        def reset(self) -> None:
            pass

    class _NoReset:
        is_stateless = False

        def predict(self, obs: Any) -> Any:
            return obs

    class _NoStateless:
        def predict(self, obs: Any) -> Any:
            return obs

        def reset(self) -> None:
            pass

    class _NonCallablePredict:
        is_stateless = False
        predict = "not-callable"

        def reset(self) -> None:
            pass

    class _PropertyExplodes:
        @property
        def is_stateless(self) -> bool:
            raise AssertionError("is_stateless property must not run in __init__")

        def predict(self, obs: Any) -> Any:
            return obs

        def reset(self) -> None:
            pass

    for bad_model in (_NoReset(), _NoStateless()):
        with pytest.raises(TypeError):
            ActionModelProvider("robot.test_am", am_a, model=bad_model)  # type: ignore[arg-type]

    # Models without callable predict pass __init__ (for push/pull predict= hooks)
    # and fail in run() only when predict= is omitted.
    for push_pull in (_NoPredict(), _NonCallablePredict()):
        p = ActionModelProvider("robot.test_am", am_a, model=push_pull)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            p.run(prepare_input=lambda: {}, execute_actions=Mock())

    # Omitting both predict and prepare_input is rejected upfront.
    with pytest.raises(ValueError, match="prepare_input is required"):
        _make_provider(model).run(execute_actions=Mock())

    # Static validation must not trigger @property descriptors during __init__.
    ActionModelProvider("robot.test_am", am_a, model=_PropertyExplodes())

    provider = ActionModelProvider("robot.test_am", am_a, am_b, model=model)
    assert isinstance(provider, BaseToolProvider)
    assert provider.name == "robot.test_am"
    assert provider.tools() == (am_a, am_b)

    tk, _hooks = _make_toolkit(provider, action_model_available=True)
    try:
        assert [t.name for t in tk.list_tools()] == ["act_a", "act_b"]
        assert tk.provider_tool_names(provider) == ("act_a", "act_b")
    finally:
        tk.close()

    tk_off, _ = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_off.list_tools() == ()
        assert tk_off.provider_tool_names(provider) == ()
    finally:
        tk_off.close()


def test_provider_reset_delegates_to_model() -> None:
    reset_hook = Mock()
    model = _FakeModel(reset_fn=reset_hook)
    provider = _make_provider(model)

    assert model.reset_calls == 0
    provider.reset()
    assert model.reset_calls == 1
    reset_hook.assert_called_once_with()


def test_step_actions_with_cancel_behaviors() -> None:
    for bad in ({"a": 1}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42, None):
        with pytest.raises(TypeError):
            step_actions_with_cancel(bad, step_action=Mock())  # type: ignore[arg-type]

    for bad_state in (False, (True,), (1, False), (False, 0), (True, False, False)):
        with pytest.raises(TypeError, match="\\(terminated, truncated\\) bool pair"):
            step_actions_with_cancel(
                [1], step_action=Mock(), episode_state=lambda s=bad_state: s
            )

    state_empty = Mock(return_value=(False, True))
    cancel_empty = Mock()
    stop_empty = Mock()
    step_empty = Mock()
    empty = step_actions_with_cancel(
        [],
        step_action=step_empty,
        check_cancelled=cancel_empty,
        episode_state=state_empty,
        stop_when=stop_empty,
    )
    assert empty == ChunkOutcome(steps_executed=0, truncated=True)
    state_empty.assert_called_once()
    step_empty.assert_not_called()
    cancel_empty.assert_not_called()
    stop_empty.assert_not_called()

    step_mock = Mock()
    cancel_mock = Mock()
    already_done = step_actions_with_cancel(
        [1, 2],
        step_action=step_mock,
        check_cancelled=cancel_mock,
        episode_state=lambda: (True, False),
    )
    assert already_done == ChunkOutcome(steps_executed=0, terminated=True)
    step_mock.assert_not_called()
    cancel_mock.assert_not_called()

    # Tuple input runs to completion.
    seen_tuple: list[int] = []
    done = step_actions_with_cancel((1, 2, 3), step_action=seen_tuple.append)
    assert seen_tuple == [1, 2, 3]
    assert done == ChunkOutcome(steps_executed=3)

    # Episode ending between steps stops before the next step.
    ran_end: list[int] = []
    ended = step_actions_with_cancel(
        [1, 2, 3],
        step_action=ran_end.append,
        episode_state=lambda: (len(ran_end) == 1, False),
    )
    assert ran_end == [1]
    assert ended == ChunkOutcome(steps_executed=1, terminated=True)

    # stop_when with string detail returns stopped=True and stop_detail.
    ran_arr: list[np.ndarray] = []
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    stopped_str = step_actions_with_cancel(
        arr,
        step_action=ran_arr.append,
        episode_state=lambda: (len(ran_arr) == 1, False),
        stop_when=lambda steps, _out: "contact" if steps == 1 else False,
    )
    assert len(ran_arr) == 1
    assert stopped_str == ChunkOutcome(
        steps_executed=1, terminated=True, stopped=True, stop_detail="contact"
    )

    # stop_when with bool True returns stopped=True and stop_detail=None; falsy continues.
    ran_bool: list[int] = []
    stopped_bool = step_actions_with_cancel(
        [1, 2, 3],
        step_action=ran_bool.append,
        stop_when=lambda steps, _out: True if steps == 2 else "",
    )
    assert ran_bool == [1, 2]
    assert stopped_bool == ChunkOutcome(
        steps_executed=2, stopped=True, stop_detail=None
    )

    # Cancellation before step 1 and mid-chunk propagates ToolCancelled unchanged.
    with pytest.raises(ToolCancelled, match="before first"):
        step_actions_with_cancel(
            [1],
            step_action=Mock(),
            check_cancelled=Mock(side_effect=ToolCancelled("before first")),
        )

    seen_cancel: list[int] = []

    def cancel_on_second() -> None:
        if len(seen_cancel) == 1:
            raise ToolCancelled("mid-chunk")

    with pytest.raises(ToolCancelled, match="mid-chunk"):
        step_actions_with_cancel(
            [10, 20], step_action=seen_cancel.append, check_cancelled=cancel_on_second
        )
    assert seen_cancel == [10]


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: ToolRefusedError("refused", code="refused"),
        lambda: ToolPreExecutionError("pre", code="pre"),
    ],
)
def test_step_actions_with_cancel_post_step_error_escalation(exc_factory: Any) -> None:
    exc0 = exc_factory()
    with pytest.raises(type(exc0)) as info0:
        step_actions_with_cancel([1, 2], step_action=Mock(side_effect=exc0))
    assert info0.value is exc0

    exc1 = exc_factory()
    seen: list[int] = []

    def fail_second(act: int) -> None:
        if len(seen) == 1:
            raise exc1
        seen.append(act)

    with pytest.raises(RuntimeError, match="Failed after 1 step\\(s\\)") as info1:
        step_actions_with_cancel([1, 2], step_action=fail_second)
    assert info1.value.__cause__ is exc1
    assert seen == [1]

    cancel_exc = ToolCancelled("stop")
    seen.clear()

    def cancel_second(act: int) -> None:
        if len(seen) == 1:
            raise cancel_exc
        seen.append(act)

    with pytest.raises(ToolCancelled) as info_cancel:
        step_actions_with_cancel([1, 2], step_action=cancel_second)
    assert info_cancel.value is cancel_exc


def test_run_multi_chunk_order_and_stop_reasons() -> None:
    events: list[str] = []

    def check_cancelled() -> None:
        events.append("cancel")

    def execute_actions(actions: Any) -> ChunkOutcome:
        events.append(f"exec:{len(actions)}")
        return ChunkOutcome(steps_executed=len(actions))

    model = _FakeModel(
        lambda _obs: (events.append("predict"), {"actions": np.array([1, 2])})[1]
    )
    provider = _make_provider(model, check_cancelled=check_cancelled)
    res = provider.run(
        prepare_input=lambda: (events.append("prepare"), {"k": 1})[1],
        execute_actions=execute_actions,
        max_chunks=2,
    )
    assert res == RunResult(
        chunks_executed=2,
        steps_executed=4,
        terminated=False,
        truncated=False,
        stop_reason="max_chunks",
    )
    assert events == [
        "cancel",
        "prepare",
        "cancel",
        "predict",
        "cancel",
        "exec:2",
        "cancel",
        "prepare",
        "cancel",
        "predict",
        "cancel",
        "exec:2",
    ]

    # Zero-step ChunkOutcome does not increment chunks_executed or steps_executed.
    zero_step = _make_provider(_FakeModel(lambda _obs: [1, 2])).run(
        prepare_input=lambda: {},
        execute_actions=lambda _a: ChunkOutcome(steps_executed=0),
        max_chunks=2,
    )
    assert zero_step == RunResult(0, 0, False, False, "max_chunks")

    # Empty actions stop immediately without executing or checking cancel a third time.
    for empty_val in ([], np.empty((0, 3))):
        exec_mock = Mock()
        empty_res = _make_provider(_FakeModel(lambda _obs, v=empty_val: v)).run(
            prepare_input=lambda: {},
            execute_actions=exec_mock,
            max_chunks=3,
        )
        assert empty_res == RunResult(0, 0, False, False, "empty_actions")
        exec_mock.assert_not_called()

    # episode_ended before prepare_input skips prepare, predict, and execute.
    prep_skip = Mock()
    pred_skip = Mock()
    exec_skip = Mock()
    pre_done = _make_provider(
        _FakeModel(pred_skip), episode_state=lambda: (True, False)
    ).run(prepare_input=prep_skip, execute_actions=exec_skip)
    assert pre_done == RunResult(0, 0, True, False, "episode_ended")
    prep_skip.assert_not_called()
    pred_skip.assert_not_called()
    exec_skip.assert_not_called()

    # episode_ended after prepare_input skips predict and execute.
    ended = False

    def mark_ended() -> dict[str, Any]:
        nonlocal ended
        ended = True
        return {}

    post_done = _make_provider(
        _FakeModel(pred_skip), episode_state=lambda: (False, ended)
    ).run(prepare_input=mark_ended, execute_actions=exec_skip)
    assert post_done == RunResult(0, 0, False, True, "episode_ended")
    pred_skip.assert_not_called()
    exec_skip.assert_not_called()

    # episode_ended from ChunkOutcome stops before next chunk.
    chunk_end = _make_provider(_FakeModel(lambda _obs: [1, 2])).run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(
            steps_executed=len(acts),
            terminated=True,
            stopped=True,
            stop_detail="ignored",
        ),
        max_chunks=3,
    )
    assert chunk_end == RunResult(1, 2, True, False, "episode_ended", None)

    # stopped with stop_detail stops before next chunk and preserves counts.
    state_calls = 0

    def count_state() -> EpisodeState:
        nonlocal state_calls
        state_calls += 1
        return (False, False)

    stopped = _make_provider(
        _FakeModel(lambda _obs: [1, 2]), episode_state=count_state
    ).run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(
            steps_executed=len(acts), stopped=True, stop_detail="plateau"
        ),
        max_chunks=3,
    )
    assert stopped == RunResult(1, 2, False, False, "stopped", "plateau")
    assert state_calls == 2


def test_run_cancellation_points() -> None:
    for cancel_at in (1, 2, 3):
        calls = 0
        reached: list[str] = []

        def cancel() -> None:
            nonlocal calls
            calls += 1
            if calls == cancel_at:
                raise ToolCancelled(f"stop-{cancel_at}")

        provider = _make_provider(
            _FakeModel(lambda _obs: (reached.append("predict"), [1])[1]),
            check_cancelled=cancel,
        )
        with pytest.raises(ToolCancelled, match=f"stop-{cancel_at}"):
            provider.run(
                prepare_input=lambda: (reached.append("prepare"), {})[1],
                execute_actions=lambda acts: (
                    reached.append("exec"),
                    ChunkOutcome(steps_executed=len(acts)),
                )[1],
            )
        expected = {
            1: [],
            2: ["prepare"],
            3: ["prepare", "predict"],
        }[cancel_at]
        assert reached == expected


def test_run_decode_actions_and_input_validation() -> None:
    # Default extraction: Mapping["actions"], custom Mapping, and direct ndarray.
    map_res = _make_provider(_FakeModel(lambda _obs: {"actions": [1, 2]})).run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert map_res.steps_executed == 2

    custom_res = _make_provider(
        _FakeModel(lambda _obs: _CustomMapping({"actions": [3, 4, 5]}))
    ).run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert custom_res.steps_executed == 3

    arr_res = _make_provider(_FakeModel(lambda _obs: np.zeros((3, 4)))).run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert arr_res.steps_executed == 3

    # Missing "actions" key in Mapping yields None -> TypeError.
    with pytest.raises(TypeError):
        _make_provider(_FakeModel(lambda _obs: {"obs": [1]})).run(
            prepare_input=lambda: {}, execute_actions=Mock()
        )

    # decode_actions override receives full prediction output.
    decoded_args: list[Any] = []
    dec_res = _make_provider(_FakeModel(lambda _obs: {"seq": [7, 8]})).run(
        prepare_input=lambda: {"ignored": True},
        decode_actions=lambda pred: (decoded_args.append(pred), list(pred["seq"]))[1],
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert decoded_args == [{"seq": [7, 8]}]
    assert dec_res.steps_executed == 2

    # Invalid max_chunks values.
    for bad_chunks in (0, -1, True, False, 1.5, "1"):
        with pytest.raises(ValueError, match="max_chunks"):
            _make_provider().run(
                prepare_input=lambda: {},
                execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
                max_chunks=bad_chunks,  # type: ignore[arg-type]
            )

    # Invalid model.is_stateless values.
    for bad_stateless in (1, 0, "yes", None):

        class _BadStateless(_FakeModel):
            is_stateless = bad_stateless

        with pytest.raises(ValueError, match="model.is_stateless must be a bool"):
            _make_provider(_BadStateless()).run(
                prepare_input=lambda: {},
                execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            )

    # Invalid episode_state return value.
    with pytest.raises(TypeError, match="\\(terminated, truncated\\) bool pair"):
        _make_provider(episode_state=lambda: (1, False)).run(  # type: ignore[return-value]
            prepare_input=lambda: {},
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        )

    # Invalid predicted actions.
    for bad_actions in ("abc", b"abc", bytearray(b"abc"), np.array(1.0), 42, None):
        with pytest.raises(TypeError):
            _make_provider(_FakeModel(lambda _obs, v=bad_actions: v)).run(
                prepare_input=lambda: {},
                execute_actions=Mock(),
            )

    # Invalid execute_actions return value.
    with pytest.raises(TypeError, match="ChunkOutcome"):
        _make_provider().run(
            prepare_input=lambda: {},
            execute_actions=lambda _acts: "not-an-outcome",  # type: ignore[arg-type,return-value]
        )


def test_run_capturing_env_wraps_predict_decode_and_execute(tmp_path: Any) -> None:
    capture, env = _make_capture(tmp_path)
    seen_ids: dict[str, list[str | None]] = {"predict": [], "decode": [], "exec": []}

    def _rec(stage: str) -> None:
        current = current_tool_call.get()
        seen_ids[stage].append(current.prediction_id if current is not None else None)

    chunk = 0

    def _prepare() -> dict[str, Any]:
        nonlocal chunk
        chunk += 1
        return {"instruction": f"step-{chunk}"}

    model = _FakeModel(lambda _obs: (_rec("predict"), {"actions": [1, 2]})[1])
    provider = _make_provider(model, env=env)

    with capture.bind():
        res = provider.run(
            prepare_input=_prepare,
            decode_actions=lambda pred: (_rec("decode"), pred["actions"])[1],
            execute_actions=lambda acts: (
                _rec("exec"),
                ChunkOutcome(steps_executed=len(acts)),
            )[1],
            max_chunks=2,
            capture_label=lambda obs: obs["instruction"],
        )
        assert current_tool_call.get().prediction_id is None  # type: ignore[union-attr]

    assert res.chunks_executed == 2
    assert seen_ids["predict"] == seen_ids["decode"] == seen_ids["exec"]
    assert all(pid is not None for pid in seen_ids["predict"])
    assert len(set(seen_ids["predict"])) == 2
    assert [p.instruction for p in capture.state.prediction_records()] == [
        "step-1",
        "step-2",
    ]

    # Static string label works the same way and cleans up on exception.
    static_ids: dict[str, str | None] = {}
    static_provider = _make_provider(
        _FakeModel(
            lambda _obs: (
                static_ids.__setitem__(
                    "predict", current_tool_call.get().prediction_id
                ),  # type: ignore[union-attr]
                [1],
            )[1]
        ),
        env=env,
    )
    with capture.bind():
        with pytest.raises(RuntimeError, match="boom"):
            static_provider.run(
                prepare_input=lambda: {},
                execute_actions=lambda _a: (
                    static_ids.__setitem__(
                        "exec",
                        current_tool_call.get().prediction_id,  # type: ignore[union-attr]
                    ),
                    (_ for _ in ()).throw(RuntimeError("boom")),
                )[1],
                capture_label="static-label",
            )
        assert current_tool_call.get().prediction_id is None  # type: ignore[union-attr]

    assert static_ids["predict"] is not None
    assert static_ids["predict"] == static_ids["exec"]
    assert capture.state.prediction_records()[-1].instruction == "static-label"


def test_run_skips_prediction_context_when_unlabelled_or_non_capturing(
    tmp_path: Any,
) -> None:
    capture, env = _make_capture(tmp_path)
    seen_none: list[str | None] = []

    def _check() -> None:
        current = current_tool_call.get()
        seen_none.append(current.prediction_id if current is not None else None)

    provider = _make_provider(
        _FakeModel(lambda _obs: (_check(), [1])[1]),
        env=env,
    )
    with capture.bind():
        for label in (None, "", lambda _obs: ""):
            provider.run(
                prepare_input=lambda: {},
                execute_actions=lambda acts: (
                    _check(),
                    ChunkOutcome(steps_executed=len(acts)),
                )[1],
                capture_label=label,
            )
    assert seen_none == [None] * 6
    assert capture.state.prediction_records() == []

    # Non-CapturingEnvClient env does not have .prediction invoked.
    plain_env = Mock()
    plain_provider = _make_provider(_FakeModel(), env=plain_env)
    res = plain_provider.run(
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        capture_label="ignored",
    )
    assert res.steps_executed == 1
    plain_env.prediction.assert_not_called()


def test_run_stateless_predict_error_wrapping() -> None:
    # Default _FakeModel (is_stateless=False) does not wrap predict exceptions.
    with pytest.raises(RuntimeError, match="stateful boom"):
        _make_provider(_FakeModel(Mock(side_effect=RuntimeError("stateful boom")))).run(
            prepare_input=lambda: {}, execute_actions=Mock()
        )

    # is_stateless=False does not wrap predict exceptions.
    raw_err = ValueError("stateful val")
    with pytest.raises(ValueError, match="stateful val") as info_stateful:
        _make_provider(
            _StatelessAwareModel(
                is_stateless=False, predict_fn=Mock(side_effect=raw_err)
            )
        ).run(prepare_input=lambda: {}, execute_actions=Mock())
    assert info_stateful.value is raw_err

    # is_stateless=True wraps generic Exception at steps == 0.
    cause = ValueError("bad obs")
    with pytest.raises(ToolPreExecutionError, match="bad obs") as info_pre:
        _make_provider(
            _StatelessAwareModel(is_stateless=True, predict_fn=Mock(side_effect=cause))
        ).run(prepare_input=lambda: {}, execute_actions=Mock())
    assert info_pre.value.code == "action_model_predict_failed"
    assert info_pre.value.__cause__ is cause

    # Passthrough errors are never re-wrapped even when is_stateless=True and steps == 0.
    for exc in (
        ToolCancelled("cancel"),
        ToolRefusedError("refused", code="r"),
        ToolPreExecutionError("pre", code="p"),
    ):
        with pytest.raises(type(exc)) as info_pass:
            _make_provider(
                _StatelessAwareModel(
                    is_stateless=True, predict_fn=Mock(side_effect=exc)
                )
            ).run(prepare_input=lambda: {}, execute_actions=Mock())
        assert info_pass.value is exc

    # On chunk 2 with steps == 0 executed in chunk 1, still wraps into ToolPreExecutionError.
    calls_zero = 0

    def _fail_second_zero(_obs: Any) -> list[int]:
        nonlocal calls_zero
        calls_zero += 1
        if calls_zero == 2:
            raise RuntimeError("still pre-exec")
        return [1]

    with pytest.raises(ToolPreExecutionError, match="still pre-exec") as info_zero:
        _make_provider(
            _StatelessAwareModel(is_stateless=True, predict_fn=_fail_second_zero)
        ).run(
            prepare_input=lambda: {},
            execute_actions=lambda _a: ChunkOutcome(steps_executed=0),
            max_chunks=2,
        )
    assert info_zero.value.code == "action_model_predict_failed"

    # On chunk 2 after steps > 0, does NOT wrap into ToolPreExecutionError.
    calls_post = 0
    post_err = RuntimeError("chunk 2 down")

    def _fail_second_post(_obs: Any) -> list[int]:
        nonlocal calls_post
        calls_post += 1
        if calls_post == 2:
            raise post_err
        return [1]

    with pytest.raises(RuntimeError, match="chunk 2 down") as info_post:
        _make_provider(
            _StatelessAwareModel(is_stateless=True, predict_fn=_fail_second_post)
        ).run(
            prepare_input=lambda: {},
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            max_chunks=2,
        )
    assert info_post.value is post_err
    assert not isinstance(info_post.value, ToolPreExecutionError)


@pytest.mark.parametrize(
    "stage", ["prepare_input", "predict", "decode_actions", "execute_actions"]
)
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: ToolRefusedError("refused chunk 2", code="refused"),
        lambda: ToolPreExecutionError("pre chunk 2", code="pre"),
    ],
)
def test_run_escalates_post_step_errors_to_runtime_error(
    stage: str, exc_factory: Any
) -> None:
    exc = exc_factory()
    chunk_idx = 0

    def prepare() -> dict[str, int]:
        nonlocal chunk_idx
        chunk_idx += 1
        if stage == "prepare_input" and chunk_idx == 2:
            raise exc
        return {"chunk": chunk_idx}

    def predict(obs: dict[str, int]) -> list[int]:
        if stage == "predict" and obs["chunk"] == 2:
            raise exc
        return [1, 2]

    def decode(pred: list[int]) -> list[int]:
        if stage == "decode_actions" and chunk_idx == 2:
            raise exc
        return pred

    def execute(actions: list[int]) -> ChunkOutcome:
        if stage == "execute_actions" and chunk_idx == 2:
            raise exc
        return ChunkOutcome(steps_executed=len(actions))

    provider = _make_provider(
        _StatelessAwareModel(is_stateless=True, predict_fn=predict)
    )
    with pytest.raises(RuntimeError, match="Failed after 2 step\\(s\\)") as info:
        provider.run(
            prepare_input=prepare,
            decode_actions=decode if stage == "decode_actions" else None,
            execute_actions=execute,
            max_chunks=2,
        )
    assert info.value.__cause__ is exc


def test_toolkit_formats_pre_execution_and_refused_errors_without_uncertainty() -> None:
    p_pre_holder: dict[str, ActionModelProvider] = {}
    p_ref_holder: dict[str, ActionModelProvider] = {}
    p_post_holder: dict[str, ActionModelProvider] = {}

    @tool(requires_action_model=True)
    def act_stateless() -> ToolResult:
        """Fail on stateless predict before stepping."""
        res = p_pre_holder["p"].run(
            prepare_input=lambda: {"obs": 1},
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        )
        return ToolResult(data=res._asdict())

    @tool(requires_action_model=True)
    def act_refused() -> ToolResult:
        """Refuse before stepping."""
        res = p_ref_holder["p"].run(
            prepare_input=lambda: (_ for _ in ()).throw(
                ToolRefusedError("blocked", code="safety_stop")
            ),
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        )
        return ToolResult(data=res._asdict())

    calls = 0

    def _fail_chunk_2(_obs: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 down")
        return [1, 2]

    @tool(requires_action_model=True)
    def act_post_fail() -> ToolResult:
        """Fail on chunk 2 after executing steps."""
        res = p_post_holder["p"].run(
            prepare_input=lambda: {"obs": 1},
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            max_chunks=2,
        )
        return ToolResult(data=res._asdict())

    p_pre_holder["p"] = ActionModelProvider(
        "robot.test_pre",
        act_stateless,
        model=_StatelessAwareModel(
            is_stateless=True, predict_fn=Mock(side_effect=ValueError("bad chunk"))
        ),
    )
    p_ref_holder["p"] = ActionModelProvider(
        "robot.test_ref",
        act_refused,
        model=_StatelessAwareModel(is_stateless=True),
    )
    p_post_holder["p"] = ActionModelProvider(
        "robot.test_post",
        act_post_fail,
        model=_StatelessAwareModel(is_stateless=True, predict_fn=_fail_chunk_2),
    )

    tk, hooks = _make_toolkit(
        p_pre_holder["p"],
        p_ref_holder["p"],
        p_post_holder["p"],
        action_model_available=True,
    )
    try:
        res_pre = tk.execute_tool("act_stateless", {})
        assert res_pre.is_error
        assert res_pre.data == {
            "error": "bad chunk",
            "code": "action_model_predict_failed",
        }
        assert res_pre.execution_uncertain is False
        assert hooks.capture_calls == 0

        res_ref = tk.execute_tool("act_refused", {})
        assert res_ref.is_error
        assert res_ref.data == {"error": "blocked", "code": "safety_stop"}
        assert res_ref.execution_uncertain is False
        assert hooks.capture_calls == 0

        res_post = tk.execute_tool("act_post_fail", {})
        assert res_post.is_error
        assert res_post.execution_uncertain is True
        assert hooks.capture_calls == 1
    finally:
        tk.close()


def test_with_tools_and_custom_predict_hook(tmp_path: Any) -> None:
    class _PushPullModel:
        is_stateless = True

        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    model = _PushPullModel()
    am_a = _am_tool("act_a")
    am_b = _am_tool("act_b")
    capture, env = _make_capture(tmp_path)
    base = ActionModelProvider("robot.pp", am_a, model=model, env=env)
    sibling = base.with_tools(am_b)
    assert base.tools() == (am_a,)
    assert sibling.tools() == (am_b,)
    assert sibling.name == "robot.pp"
    sibling.reset()
    assert model.reset_calls == 1

    # Custom predict= works without prepare_input.
    res_no_prep = sibling.run(
        predict=lambda: [1, 2],
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert res_no_prep == RunResult(1, 2, False, False, "max_chunks")

    # prepare_input runs outside env.prediction.
    predict_mock = Mock(return_value=[1])
    with pytest.raises(RuntimeError, match="not ready"):
        sibling.run(
            prepare_input=Mock(side_effect=RuntimeError("not ready")),
            predict=predict_mock,
            execute_actions=Mock(),
        )
    predict_mock.assert_not_called()

    # predict= runs inside CapturingEnvClient.prediction and wraps stateless 0-step errors.
    seen_pid: list[str | None] = []
    with capture.bind():
        res_cap = sibling.run(
            prepare_input=lambda: {"label": "pp-step"},
            predict=lambda: (
                seen_pid.append(current_tool_call.get().prediction_id),  # type: ignore[union-attr]
                [1, 2],
            )[1],
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            capture_label=lambda obs: obs["label"],
        )
    assert res_cap.steps_executed == 2
    assert len(seen_pid) == 1 and seen_pid[0] is not None

    boom = ValueError("get_action failed")
    with pytest.raises(ToolPreExecutionError) as info:
        sibling.run(
            predict=Mock(side_effect=boom),
            execute_actions=Mock(),
        )
    assert info.value.__cause__ is boom
