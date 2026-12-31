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


def test_wam_uses_sessions_and_model_is_stateless_validation() -> None:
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

    class _BadStateless:
        is_stateless = "yes"

        def predict(self, _obs: Any) -> list[int]:
            return [1]

    with pytest.raises(ValueError, match="model.is_stateless must be a bool"):
        run_action_model(
            _BadStateless(),
            prepare_input=lambda: {},
            execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
        )

    # Model without is_stateless attribute defaults to stateful (False).
    with pytest.raises(RuntimeError, match="stateful boom"):
        run_action_model(
            _FakeModel(Mock(side_effect=RuntimeError("stateful boom"))),
            prepare_input=lambda: {},
            execute_actions=Mock(),
        )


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

    model = _FakeModel(
        lambda _inp: (events.append("predict"), {"actions": np.array([1, 2])})[1]
    )
    result = run_action_model(
        model,
        prepare_input=lambda: (events.append("prepare"), {"k": 1})[1],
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
                _FakeModel(),
                prepare_input=lambda: {},
                execute_actions=execute_actions,
                max_chunks=bad_chunks,  # type: ignore[arg-type]
            )

    class _BadStatelessModel(_FakeModel):
        is_stateless = 1

    with pytest.raises(ValueError, match="model.is_stateless"):
        run_action_model(
            _BadStatelessModel(),
            prepare_input=lambda: {},
            execute_actions=execute_actions,
        )

    nd_res = run_action_model(
        _FakeModel(lambda _inp: np.zeros((3, 4))),
        prepare_input=lambda: {},
        execute_actions=lambda acts: ChunkOutcome(steps_executed=len(acts)),
    )
    assert nd_res.chunks_executed == 1
    assert nd_res.steps_executed == 3

    for bad in ({"obs": [1]}, "abc", b"abc", bytearray(b"abc"), np.array(1.0), 42):
        with pytest.raises(TypeError):
            run_action_model(
                _FakeModel(lambda _inp, p=bad: p),
                prepare_input=lambda: {},
                execute_actions=Mock(),
            )

    with pytest.raises(TypeError, match="ChunkOutcome"):
        run_action_model(
            _FakeModel(),
            prepare_input=lambda: {},
            execute_actions=lambda _a: "bad",  # type: ignore[arg-type,return-value]
        )

    empty_exec = Mock()
    empty_res = run_action_model(
        _FakeModel(lambda _inp: []),
        prepare_input=lambda: {},
        execute_actions=empty_exec,
        max_chunks=3,
    )
    assert empty_res.chunks_executed == 0
    assert empty_res.stop_reason == "empty_actions"
    empty_exec.assert_not_called()

    predict_skip = Mock()
    pre_done = run_action_model(
        _FakeModel(predict_skip),
        prepare_input=Mock(),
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
        _FakeModel(predict_skip),
        prepare_input=refresh_end,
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
        _FakeModel(lambda _inp: [1, 2]),
        prepare_input=lambda: {},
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
        _FakeModel(lambda _inp: {"seq": [7, 8]}),
        prepare_input=lambda: {"ignored": True},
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
        _FakeModel(lambda inp: (events.append(f"predict:{inp['chunk']}"), [1])[1]),
        prepare_input=next_input,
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
            _FakeModel(Mock(side_effect=RuntimeError("predict boom"))),
            prepare_input=next_input,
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
                _StatelessAwareModel(
                    is_stateless=True, predict_fn=Mock(side_effect=exc)
                ),
                prepare_input=lambda: {},
                execute_actions=Mock(),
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
            _StatelessAwareModel(is_stateless=True, predict_fn=fail_second),
            prepare_input=lambda: {},
            execute_actions=lambda _a: ChunkOutcome(steps_executed=0),
            max_chunks=2,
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
            _StatelessAwareModel(is_stateless=True, predict_fn=predict),
            prepare_input=prepare,
            decode_actions=decode if stage == "decode_actions" else None,
            execute_actions=execute,
            max_chunks=2,
        )
    assert exc_info.value.__cause__ is exc


def test_provider_constructor_validation() -> None:
    model = _FakeModel()

    def noop(max_chunks: int = 1) -> dict[str, Any]:
        """No-op hook factory."""
        del max_chunks
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
        }

    @tool(requires_action_model=True)
    def prebuilt_tool() -> ToolResult:
        """Already built tool."""
        return ToolResult(data={})

    with pytest.raises(ValueError, match="requires a model and >= 1 call"):
        ActionModelProvider("robot.test_am", noop, model=None)
    with pytest.raises(ValueError, match="requires a model and >= 1 call"):
        ActionModelProvider("robot.test_am", model=model)
    with pytest.raises(TypeError, match="callable hook factories"):
        ActionModelProvider("robot.test_am", prebuilt_tool, model=model)
    bad_callable: Any = "not_callable"
    with pytest.raises(TypeError, match="callable hook factories"):
        ActionModelProvider("robot.test_am", bad_callable, model=model)
    with pytest.raises(TypeError, match="not callable"):
        ActionModelProvider("robot.test_am", noop, model=model, wrap_handler="bad")

    events: list[str] = []

    def wrap(handler: Any) -> Any:
        def wrapped(**kwargs: Any) -> ToolResult:
            events.append("wrapped")
            return handler(**kwargs)

        return wrapped

    guarded = ActionModelProvider(
        "robot.test_guard", noop, model=model, wrap_handler=wrap
    )
    res = guarded.tools()[0]()
    assert events == ["wrapped"]
    assert res.data["steps_executed"] == 1


def test_provider_builds_tools_forwards_kwargs_formats_and_resets() -> None:
    model = _StatelessAwareModel(is_stateless=True, predict_fn=lambda _inp: [1, 2])

    def run_default(max_chunks: int = 1, hidden: str = "x") -> dict[str, Any]:
        """Run with default result dict."""
        del hidden
        return {
            "max_chunks": max_chunks,
            "prepare_input": lambda: {"obs": 1},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
        }

    def run_fmt_dict(max_chunks: int = 1) -> dict[str, Any]:
        """Run with custom dict formatter."""
        return {
            "max_chunks": max_chunks,
            "prepare_input": lambda: {"obs": 1},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
            "format_result": lambda res: {"total": res.steps_executed},
        }

    def run_fmt_result(max_chunks: int = 1) -> dict[str, Any]:
        """Run with custom ToolResult formatter."""
        return {
            "max_chunks": max_chunks,
            "prepare_input": lambda: {"obs": 1},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
            "format_result": lambda res: ToolResult(
                data={"ok": True, "chunks": res.chunks_executed},
                images=[b"frame"],
            ),
        }

    provider_excl = ActionModelProvider(
        "robot.test_excl",
        run_default,
        model=model,
        preserve_result=True,
        exclude=("hidden",),
    )
    provider = ActionModelProvider(
        "robot.test_am",
        run_fmt_dict,
        run_fmt_result,
        model=model,
        preserve_result=True,
    )
    assert isinstance(provider, BaseToolProvider)
    assert provider.name == "robot.test_am"
    assert len(provider_excl.tools()) == 1
    assert len(provider.tools()) == 2
    assert all(
        t.requires_action_model is True
        for t in (*provider_excl.tools(), *provider.tools())
    )
    assert all(
        t.preserve_result is True for t in (*provider_excl.tools(), *provider.tools())
    )

    # Excluded parameter is absent from the exposed JSON schema.
    props = provider_excl.tools()[0].input_schema["properties"]
    assert "max_chunks" in props
    assert "hidden" not in props

    tk, _hooks = _make_toolkit(provider_excl, action_model_available=True)
    tk.mount(provider)
    try:
        assert [t.name for t in tk.list_tools()] == [
            "run_default",
            "run_fmt_dict",
            "run_fmt_result",
        ]

        # Pydantic rejects invalid argument types.
        res_bad = tk.execute_tool("run_default", {"max_chunks": "not_an_int"})
        assert res_bad.is_error

        res_def = tk.execute_tool("run_default", {"max_chunks": 2})
        assert not res_def.is_error
        # stop_detail is None and omitted from default dict.
        assert res_def.data["tool_result"] == {
            "chunks_executed": 2,
            "steps_executed": 4,
            "terminated": False,
            "truncated": False,
            "stop_reason": "max_chunks",
        }

        res_fd = tk.execute_tool("run_fmt_dict", {"max_chunks": 1})
        assert not res_fd.is_error
        assert res_fd.data["tool_result"] == {"total": 2}

        res_fr = provider.tools()[1].handler(max_chunks=1)
        assert not res_fr.is_error
        assert res_fr.data == {"ok": True, "chunks": 1}
        assert res_fr.images == [b"frame"]
    finally:
        tk.close()

    tk_off, _ = _make_toolkit(provider, action_model_available=False)
    try:
        assert tk_off.list_tools() == ()
    finally:
        tk_off.close()

    assert model.reset_calls == 0
    provider.reset()
    assert model.reset_calls == 1


def test_provider_short_circuit_and_per_call_isolation() -> None:
    predict_mock = Mock(return_value=[1])
    model = _StatelessAwareModel(is_stateless=True, predict_fn=predict_mock)

    def maybe_skip(skip: bool = False) -> dict[str, Any] | ToolResult:
        """Optionally short-circuit before predict."""
        if skip:
            return ToolResult(data={"skipped": True})
        seen_in_call: list[int] = []
        return {
            "prepare_input": lambda: {"seen": len(seen_in_call)},
            "execute_actions": lambda acts: (
                seen_in_call.extend(acts),
                ChunkOutcome(steps_executed=len(acts)),
            )[1],
            "format_result": lambda _res: {"call_seen": list(seen_in_call)},
        }

    provider = ActionModelProvider(
        "robot.test_am", maybe_skip, model=model, preserve_result=True
    )
    tk, _hooks = _make_toolkit(provider, action_model_available=True)
    try:
        skipped = tk.execute_tool("maybe_skip", {"skip": True})
        assert not skipped.is_error
        assert skipped.data["tool_result"] == {"skipped": True}
        predict_mock.assert_not_called()

        first = tk.execute_tool("maybe_skip", {"skip": False})
        second = tk.execute_tool("maybe_skip", {"skip": False})
        assert first.data["tool_result"] == {"call_seen": [1]}
        assert second.data["tool_result"] == {"call_seen": [1]}
        assert predict_mock.call_count == 2
    finally:
        tk.close()


def test_provider_on_error_and_post_step_format_escalation() -> None:
    def act_on_error_dict() -> dict[str, Any]:
        """Handle Exception returning dict."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda _acts: (_ for _ in ()).throw(ValueError("boom")),
            "on_error": lambda exc: {"handled": str(exc)},
        }

    def act_on_error_result() -> dict[str, Any]:
        """Handle Exception returning ToolResult."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda _acts: (_ for _ in ()).throw(ValueError("boom2")),
            "on_error": lambda exc: ToolResult(
                data={"error": str(exc)}, images=[b"err"]
            ),
        }

    def act_on_error_none() -> dict[str, Any]:
        """Return None from on_error to re-raise."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda _acts: (_ for _ in ()).throw(ValueError("pass")),
            "on_error": lambda _exc: None,
        }

    base_exc_seen: list[BaseException] = []

    class _CustomBase(BaseException):
        pass

    def act_on_base_exception() -> dict[str, Any]:
        """Run on_error cleanup on BaseException but still re-raise."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda _acts: (_ for _ in ()).throw(_CustomBase("stop")),
            "on_error": lambda exc: (base_exc_seen.append(exc), {"ignored": True})[1],
        }

    def act_fmt_post_step_refused() -> dict[str, Any]:
        """Raise ToolRefusedError inside format_result after steps executed."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
            "format_result": lambda _res: (_ for _ in ()).throw(
                ToolRefusedError("late refusal", code="late")
            ),
        }

    def act_fmt_post_step_pre_err() -> dict[str, Any]:
        """Raise ToolPreExecutionError inside format_result after steps executed."""
        return {
            "prepare_input": lambda: {},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
            "format_result": lambda _res: (_ for _ in ()).throw(
                ToolPreExecutionError("late pre", code="late_pre")
            ),
        }

    provider = ActionModelProvider(
        "robot.test_am",
        act_on_error_dict,
        act_on_error_result,
        act_on_error_none,
        act_on_base_exception,
        act_fmt_post_step_refused,
        act_fmt_post_step_pre_err,
        model=_StatelessAwareModel(is_stateless=True, predict_fn=lambda _inp: [1]),
        preserve_result=True,
    )

    tk, _hooks = _make_toolkit(provider, action_model_available=True)
    try:
        r_dict = tk.execute_tool("act_on_error_dict", {})
        assert not r_dict.is_error
        assert r_dict.data["tool_result"] == {"handled": "boom"}

        r_res = provider.tools()[1].handler()
        assert r_res.is_error
        assert r_res.data == {"error": "boom2"}
        assert r_res.images == [b"err"]

        r_none = tk.execute_tool("act_on_error_none", {})
        assert r_none.is_error
        assert "pass" in str(r_none.data)

        with pytest.raises(_CustomBase, match="stop"):
            tk.execute_tool("act_on_base_exception", {})
        assert len(base_exc_seen) == 1
        assert isinstance(base_exc_seen[0], _CustomBase)

        r_ref = tk.execute_tool("act_fmt_post_step_refused", {})
        assert r_ref.is_error
        assert r_ref.execution_uncertain is True
        assert "after 1 step(s)" in str(r_ref.data)

        r_pre = tk.execute_tool("act_fmt_post_step_pre_err", {})
        assert r_pre.is_error
        assert r_pre.execution_uncertain is True
        assert "after 1 step(s)" in str(r_pre.data)
    finally:
        tk.close()


def test_provider_toolkit_pre_vs_post_errors() -> None:
    def act_stateless(max_chunks: int = 1) -> dict[str, Any]:
        """Execute stateless chunk that fails before stepping."""
        return {
            "max_chunks": max_chunks,
            "prepare_input": lambda: {"obs": 1},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
        }

    calls = 0

    def _fail_chunk_2(_obs: Any) -> list[int]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 down")
        return [1, 2]

    def act_chunk2(max_chunks: int = 2) -> dict[str, Any]:
        """Fail on second chunk."""
        return {
            "max_chunks": max_chunks,
            "prepare_input": lambda: {"obs": 1},
            "execute_actions": lambda acts: ChunkOutcome(steps_executed=len(acts)),
        }

    p_pre = ActionModelProvider(
        "robot.test_pre",
        act_stateless,
        model=_StatelessAwareModel(
            is_stateless=True, predict_fn=Mock(side_effect=ValueError("bad chunk"))
        ),
        preserve_result=True,
    )
    p_post = ActionModelProvider(
        "robot.test_post",
        act_chunk2,
        model=_StatelessAwareModel(is_stateless=True, predict_fn=_fail_chunk_2),
        preserve_result=True,
    )

    hooks = _StubHooks()
    tk = Toolkit(
        memory=None,
        action_model_available=True,
        include_common_tools=False,
        hooks=hooks,
    )
    tk.mount(p_pre)
    tk.mount(p_post)
    try:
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
