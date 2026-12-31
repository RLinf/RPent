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

"""Unit tests for client statelessness, action-model rollout, and ActionModelProvider."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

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
    tool,
)
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ActionModelRunResult,
    ChunkOutcome,
    EpisodeState,
    resolve_predict_is_stateless,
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


class _FakeModel:
    def __init__(self, predict_fn: Any = None) -> None:
        self._predict_fn = predict_fn

    def predict(self, observation: Any) -> Any:
        return self._predict_fn(observation) if self._predict_fn is not None else [1]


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


def test_wam_uses_sessions_and_resolve_predict_is_stateless() -> None:
    stateless = BaseWAMClient(_rpc_with_meta({"uses_sessions": False}))
    assert stateless.uses_sessions is False
    assert stateless.is_stateless is True

    stateful = BaseWAMClient(_rpc_with_meta({"uses_sessions": True}))
    assert stateful.uses_sessions is True
    assert stateful.is_stateless is False

    missing = BaseWAMClient(_rpc_with_meta({}))
    with pytest.raises(ValueError, match="uses_sessions"):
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

    assert resolve_predict_is_stateless(_FakeModel()) is False
    assert resolve_predict_is_stateless(_StatelessAwareModel(is_stateless=True)) is True
    assert (
        resolve_predict_is_stateless(_StatelessAwareModel(is_stateless=False)) is False
    )

    class _BadStateless:
        is_stateless = "yes"

    with pytest.raises(ValueError, match="is_stateless"):
        resolve_predict_is_stateless(_BadStateless())


def test_step_actions_with_cancel_behaviors() -> None:
    bad: Any
    for bad in ({"a": 1}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42):
        with pytest.raises(TypeError):
            step_actions_with_cancel(bad, step_action=Mock())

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

    step_mock = Mock()
    already_done = step_actions_with_cancel(
        [1, 2],
        step_action=step_mock,
        episode_state=lambda: EpisodeState(terminated=True),
    )
    assert already_done == ChunkOutcome(steps_executed=0, terminated=True)
    step_mock.assert_not_called()

    def _bad_state() -> Any:
        return False

    with pytest.raises(TypeError, match="EpisodeState"):
        step_actions_with_cancel([1], step_action=Mock(), episode_state=_bad_state)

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
        return ChunkOutcome(steps_executed=len(actions))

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

    for bad_chunks in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError, match="max_chunks"):
            run_action_model(
                prepare_input=lambda: {},
                predict=lambda _i: [1],
                execute_actions=execute_actions,
                max_chunks=bad_chunks,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="predict_is_stateless"):
        run_action_model(
            prepare_input=lambda: {},
            predict=lambda _i: [1],
            execute_actions=execute_actions,
            predict_is_stateless=1,  # type: ignore[arg-type]
        )

    nd_res = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: np.zeros((3, 4)),
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert nd_res.chunks_executed == 1
    assert nd_res.steps_executed == 3

    for bad in ({"obs": [1]}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42):
        with pytest.raises(TypeError):
            run_action_model(
                prepare_input=lambda: {},
                predict=lambda _inp, p=bad: p,
                execute_actions=Mock(),
            )

    with pytest.raises(TypeError, match="ChunkOutcome"):
        run_action_model(
            prepare_input=lambda: {},
            predict=lambda _inp: [1],
            execute_actions=lambda _a: "bad",  # type: ignore[arg-type,return-value]
        )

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

    state_calls = 0

    def count_state() -> EpisodeState:
        nonlocal state_calls
        state_calls += 1
        return EpisodeState()

    stopped = run_action_model(
        prepare_input=lambda: {},
        predict=lambda _inp: [1, 2],
        execute_actions=lambda acts: ChunkOutcome(
            steps_executed=len(acts), stopped=True, stop_detail="plateau"
        ),
        episode_state=count_state,
        max_chunks=3,
    )
    assert stopped.stop_reason == "stopped"
    assert stopped.stop_detail == "plateau"
    assert state_calls == 2

    decoded_args: list[Any] = []

    def decode_only_pred(pred: Any) -> list[int]:
        decoded_args.append(pred)
        return list(pred["seq"])

    dec_res = run_action_model(
        prepare_input=lambda: {"ignored": True},
        predict=lambda _inp: {"seq": [7, 8]},
        decode_actions=decode_only_pred,
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert decoded_args == [{"seq": [7, 8]}]
    assert dec_res.steps_executed == 2


def test_run_action_model_chunk_context_and_stateless_semantics() -> None:
    events: list[str] = []

    @contextmanager
    def ctx(model_input: dict[str, Any]):
        events.append(f"enter:{model_input['chunk']}")
        try:
            yield
        except BaseException as exc:
            events.append(f"exit_err:{type(exc).__name__}")
            raise
        else:
            events.append(f"exit_ok:{model_input['chunk']}")

    idx = 0

    def next_input() -> dict[str, Any]:
        nonlocal idx
        idx += 1
        return {"chunk": idx}

    res = run_action_model(
        prepare_input=next_input,
        predict=lambda inp: (events.append(f"predict:{inp['chunk']}"), [1])[1],
        decode_actions=lambda pred: (events.append("decode"), pred)[1],
        execute_actions=lambda acts: (
            events.append("exec"),
            ChunkOutcome(steps_executed=len(acts)),
        )[1],
        chunk_context=ctx,
        max_chunks=2,
    )
    assert res.chunks_executed == 2
    assert events == [
        "enter:1",
        "predict:1",
        "decode",
        "exec",
        "exit_ok:1",
        "enter:2",
        "predict:2",
        "decode",
        "exec",
        "exit_ok:2",
    ]

    events.clear()
    idx = 0
    with pytest.raises(RuntimeError, match="predict boom"):
        run_action_model(
            prepare_input=next_input,
            predict=Mock(side_effect=RuntimeError("predict boom")),
            execute_actions=Mock(),
            chunk_context=ctx,
        )
    assert events == ["enter:1", "exit_err:RuntimeError"]

    for exc in (
        ToolCancelled("cancel"),
        ToolRefusedError("refused", code="r"),
        ToolPreExecutionError("pre", code="p"),
    ):
        with pytest.raises(type(exc)) as exc_info:
            run_action_model(
                prepare_input=lambda: {},
                predict=Mock(side_effect=exc),
                execute_actions=Mock(),
                predict_is_stateless=True,
            )
        assert exc_info.value is exc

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


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: ToolRefusedError("refused mid-chunk", code="refused"),
        lambda: ToolPreExecutionError("pre mid-chunk", code="pre"),
    ],
)
def test_step_actions_with_cancel_wraps_post_step_errors(exc_factory: Any) -> None:
    exc0 = exc_factory()
    with pytest.raises(type(exc0)) as info0:
        step_actions_with_cancel([1, 2], step_action=Mock(side_effect=exc0))
    assert info0.value is exc0

    exc1 = exc_factory()
    seen: list[int] = []

    def step_fail_second(act: int) -> None:
        if len(seen) == 1:
            raise exc1
        seen.append(act)

    with pytest.raises(RuntimeError, match="after 1 step\\(s\\)") as info1:
        step_actions_with_cancel([1, 2], step_action=step_fail_second)
    assert info1.value.__cause__ is exc1
    assert seen == [1]

    cancel_exc = ToolCancelled("stop now")
    seen.clear()

    def step_cancel_second(act: int) -> None:
        if len(seen) == 1:
            raise cancel_exc
        seen.append(act)

    with pytest.raises(ToolCancelled) as info_cancel:
        step_actions_with_cancel([1, 2], step_action=step_cancel_second)
    assert info_cancel.value is cancel_exc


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
def test_run_action_model_wraps_post_step_errors(stage: str, exc_factory: Any) -> None:
    exc = exc_factory()
    chunk_idx = 0

    def prepare() -> dict[str, int]:
        nonlocal chunk_idx
        chunk_idx += 1
        if stage == "prepare_input" and chunk_idx == 2:
            raise exc
        return {"chunk": chunk_idx}

    def predict(inp: dict[str, int]) -> list[int]:
        if stage == "predict" and inp["chunk"] == 2:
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

    with pytest.raises(RuntimeError, match="after 2 step\\(s\\)") as exc_info:
        run_action_model(
            prepare_input=prepare,
            predict=predict,
            decode_actions=decode if stage == "decode_actions" else None,
            execute_actions=execute,
            max_chunks=2,
            predict_is_stateless=True,
        )
    assert exc_info.value.__cause__ is exc


def test_provider_mount_validation_and_toolkit_pre_vs_post_errors() -> None:
    @tool(requires_action_model=True, preserve_result=True)
    def act_stateless(max_chunks: int = 1) -> ToolResult:
        """Execute stateless chunk."""
        res = run_action_model(
            prepare_input=lambda: {"obs": 1},
            predict=Mock(side_effect=ValueError("bad chunk")),
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            max_chunks=max_chunks,
            predict_is_stateless=True,
        )
        return ToolResult(data={"steps": res.steps_executed})

    calls = 0

    def _fail_chunk_2(_obs: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 down")
        return [1, 2]

    @tool(requires_action_model=True, preserve_result=True)
    def act_chunk2(max_chunks: int = 2) -> ToolResult:
        """Fail on second chunk."""
        res = run_action_model(
            prepare_input=lambda: {"obs": 1},
            predict=_fail_chunk_2,
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
            max_chunks=max_chunks,
            predict_is_stateless=True,
        )
        return ToolResult(data={"steps": res.steps_executed})

    @tool(requires_action_model=False)
    def plain_tool() -> ToolResult:
        """Non-action-model tool."""
        return ToolResult(data={})

    provider = ActionModelProvider("robot.test_am", act_stateless, act_chunk2)
    assert isinstance(provider, BaseToolProvider)
    assert provider.name == "robot.test_am"
    assert provider.tools() == (act_stateless, act_chunk2)

    tk, hooks = _make_toolkit(provider, action_model_available=True)
    try:
        assert [t.name for t in tk.list_tools()] == ["act_stateless", "act_chunk2"]

        res_pre = tk.execute_tool("act_stateless", {})
        assert res_pre.is_error
        assert res_pre.data == {
            "error": "bad chunk",
            "code": "action_model_predict_failed",
        }
        assert res_pre.execution_uncertain is False
        assert hooks.capture_calls == 0

        res_post = tk.execute_tool("act_chunk2", {"max_chunks": 2})
        assert res_post.is_error
        assert res_post.execution_uncertain is True
        assert hooks.capture_calls == 1
    finally:
        tk.close()

    tk_off, _ = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_off.list_tools() == ()
    finally:
        tk_off.close()

    with pytest.raises(ValueError, match="requires_action_model=True"):
        ActionModelProvider("robot.test_am")
    with pytest.raises(ValueError, match="requires_action_model=True"):
        ActionModelProvider("robot.test_am", plain_tool)
    bad_tool: Any = "not_a_tool"
    with pytest.raises(ValueError, match="requires_action_model=True"):
        ActionModelProvider("robot.test_am", bad_tool)
