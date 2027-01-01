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

"""Action-model rollout engine and :class:`ActionModelProvider`."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import Any, Literal, NamedTuple, NoReturn, Protocol

import numpy as np

from rpent.session.env_capture import CapturingEnvClient
from rpent.tools.base import Tool, ToolPreExecutionError, ToolRefusedError
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.toolkit import ToolCancelled

_POST_STEP_ERRORS = (ToolRefusedError, ToolPreExecutionError)
_PASSTHROUGH_ERRORS = (ToolCancelled, *_POST_STEP_ERRORS)
EpisodeState = tuple[bool, bool]


class ActionModelClient(Protocol):
    """Minimal client contract required by :class:`ActionModelProvider`."""

    @property
    def is_stateless(self) -> bool: ...

    def reset(self) -> None: ...


class ChunkOutcome(NamedTuple):
    """Result of executing one predicted action chunk."""

    steps_executed: int
    terminated: bool = False
    truncated: bool = False
    stopped: bool = False
    stop_detail: str | None = None


class RunResult(NamedTuple):
    """Summary returned by :meth:`ActionModelProvider.run`."""

    chunks_executed: int
    steps_executed: int
    terminated: bool
    truncated: bool
    stop_reason: Literal["max_chunks", "episode_ended", "empty_actions", "stopped"]
    stop_detail: str | None = None


def _validate_actions(raw: Any) -> Sequence[Any] | np.ndarray:
    if isinstance(raw, np.ndarray) and raw.ndim >= 1:
        return raw
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        return raw
    raise TypeError(f"Expected 1D+ ndarray or Sequence, got {type(raw).__name__}")


def _read_state(fn: Callable[[], EpisodeState] | None) -> EpisodeState:
    state = (False, False) if fn is None else fn()
    if (
        isinstance(state, tuple)
        and len(state) == 2
        and all(type(flag) is bool for flag in state)
    ):
        return state
    raise TypeError(f"Expected (terminated, truncated) bool pair, got {state!r}")


def _require_attr(model: Any, attr: str, *, require_callable: bool = True) -> None:
    try:
        member = inspect.getattr_static(model, attr)
    except AttributeError as exc:
        raise TypeError(f"Model must define {attr!r}") from exc
    if require_callable and not (
        callable(member) or isinstance(member, (staticmethod, classmethod))
    ):
        raise TypeError(f"Model.{attr} must be callable")


def _reraise_post_step_error(steps_executed: int, exc: BaseException) -> NoReturn:
    if steps_executed > 0:
        raise RuntimeError(f"Failed after {steps_executed} step(s): {exc}") from exc
    raise exc


def step_actions_with_cancel(
    actions: Sequence[Any] | np.ndarray,
    step_action: Callable[[Any], Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    stop_when: Callable[[int, Any], bool | str | None] | None = None,
) -> ChunkOutcome:
    """Step through one chunk with cancellation, episode-end, and stop checks."""
    steps = 0
    try:
        for action in _validate_actions(actions):
            if any(state := _read_state(episode_state)):
                return ChunkOutcome(steps, *state)
            if check_cancelled is not None:
                check_cancelled()
            out = step_action(action)
            steps += 1
            if stop_when is not None and (stop := stop_when(steps, out)):
                detail = stop if isinstance(stop, str) else None
                return ChunkOutcome(steps, *_read_state(episode_state), True, detail)
    except _POST_STEP_ERRORS as exc:
        _reraise_post_step_error(steps, exc)
    return ChunkOutcome(steps, *_read_state(episode_state))


class ActionModelProvider(BaseToolProvider):
    """Own an action-model client, rollout engine, and tool registration."""

    def __init__(
        self,
        namespace: str,
        *tools: Tool[Any],
        model: ActionModelClient,
        env: Any = None,
        check_cancelled: Callable[[], None] | None = None,
        episode_state: Callable[[], EpisodeState] | None = None,
    ) -> None:
        """Bind an action-model client, rollout hooks, and tool declarations."""
        if model is None or not tools:
            raise ValueError("ActionModelProvider requires a model and >= 1 tool")
        _require_attr(model, "reset")
        _require_attr(model, "is_stateless", require_callable=False)
        if not all(isinstance(t, Tool) and t.requires_action_model for t in tools):
            raise TypeError("ActionModelProvider requires action-model Tools")
        super().__init__(namespace)
        self._model = model
        self._env = env
        self._cancel = check_cancelled or (lambda: None)
        self._episode_state = episode_state
        self._tools = tuple(tools)

    def with_tools(self, *tools: Tool[Any]) -> ActionModelProvider:
        """Return a sibling provider sharing this model and runtime hooks."""
        return ActionModelProvider(
            self.name,
            *tools,
            model=self._model,
            env=self._env,
            check_cancelled=self._cancel,
            episode_state=self._episode_state,
        )

    def reset(self) -> None:
        """Reset any session state held by the underlying model client."""
        self._model.reset()

    def tools(self) -> Sequence[Tool[Any]]:
        """Return the action-model tools published by this provider."""
        return self._tools

    def run(
        self,
        *,
        prepare_input: Callable[[], Any] | None = None,
        execute_actions: Callable[[Any], ChunkOutcome],
        predict: Callable[[], Any] | None = None,
        decode_actions: Callable[[Any], Any] | None = None,
        max_chunks: int = 1,
        capture_label: str | Callable[[Any], str] | None = None,
    ) -> RunResult:
        """Run up to ``max_chunks`` bounded predict-and-execute cycles."""
        if type(max_chunks) is not int or max_chunks < 1:
            raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
        if predict is None:
            if prepare_input is None:
                raise ValueError("prepare_input is required when predict is omitted")
            _require_attr(self._model, "predict")
        stateless = self._model.is_stateless
        if type(stateless) is not bool:
            raise ValueError(f"model.is_stateless must be a bool, got {stateless!r}")
        capturing = isinstance(self._env, CapturingEnvClient)
        chunks, steps, state = 0, 0, (False, False)
        try:
            for _ in range(max_chunks):
                self._cancel()
                if any(state := _read_state(self._episode_state)):
                    return RunResult(chunks, steps, *state, "episode_ended")
                obs = prepare_input() if prepare_input is not None else None
                self._cancel()
                if any(state := _read_state(self._episode_state)):
                    return RunResult(chunks, steps, *state, "episode_ended")
                label = capture_label(obs) if callable(capture_label) else capture_label
                ctx = (
                    self._env.prediction(label)
                    if capturing and label
                    else nullcontext()
                )
                with ctx:
                    try:
                        pred = (
                            predict()
                            if predict is not None
                            else self._model.predict(obs)
                        )
                    except _PASSTHROUGH_ERRORS:
                        raise
                    except Exception as exc:
                        if steps == 0 and stateless:
                            raise ToolPreExecutionError(
                                str(exc), code="action_model_predict_failed"
                            ) from exc
                        raise
                    raw = pred.get("actions") if isinstance(pred, Mapping) else pred
                    actions = _validate_actions(
                        decode_actions(pred) if decode_actions is not None else raw
                    )
                    if not len(actions):
                        return RunResult(chunks, steps, *state, "empty_actions")
                    self._cancel()
                    outcome = execute_actions(actions)
                    if not isinstance(outcome, ChunkOutcome):
                        raise TypeError(f"Expected ChunkOutcome, got {outcome!r}")
                if outcome.steps_executed > 0:
                    chunks += 1
                    steps += outcome.steps_executed
                state = (outcome.terminated, outcome.truncated)
                if any(state):
                    return RunResult(chunks, steps, *state, "episode_ended")
                if outcome.stopped:
                    return RunResult(
                        chunks, steps, *state, "stopped", outcome.stop_detail
                    )
        except _POST_STEP_ERRORS as exc:
            _reraise_post_step_error(steps, exc)
        return RunResult(chunks, steps, *state, "max_chunks")
