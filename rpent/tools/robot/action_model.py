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

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import Any, Literal, NamedTuple, NoReturn

import numpy as np

from rpent import tools as rt
from rpent.session.env_capture import CapturingEnvClient

_POST_STEP_ERRORS = (rt.ToolRefusedError, rt.ToolPreExecutionError)
_PASSTHROUGH_ERRORS = (rt.ToolCancelled, *_POST_STEP_ERRORS)
EpisodeState = tuple[bool, bool]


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
        and type(state[0]) is bool
        and type(state[1]) is bool
    ):
        return state
    raise TypeError(f"Expected (terminated, truncated) bool pair, got {state!r}")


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
    """Step through one chunk with cancellation and early-stop checks.

    Args:
        actions: Non-string sequence or 1D+ array of actions to execute.
        step_action: Callable that executes a single action.
        check_cancelled: Optional cancellation callback invoked before each step.
        episode_state: Optional ``() -> (terminated, truncated)`` probe.
        stop_when: Optional ``(steps_executed, step_output) -> bool | str | None``
            predicate that ends the chunk early when truthy.

    Returns:
        A :class:`ChunkOutcome` summarizing executed steps and stop state.
    """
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


class ActionModelProvider(rt.BaseToolProvider):
    """Own an action-model client, rollout engine, and tool registration."""

    def __init__(
        self,
        namespace: str,
        *tools: rt.Tool[Any],
        model: Any,
        env: Any = None,
        check_cancelled: Callable[[], None] | None = None,
        episode_state: Callable[[], EpisodeState] | None = None,
    ) -> None:
        """Bind an action-model client, rollout hooks, and tool declarations."""
        if model is None or not tools:
            raise ValueError("ActionModelProvider requires a model and >= 1 tool")
        if not all(isinstance(t, rt.Tool) and t.requires_action_model for t in tools):
            raise TypeError("ActionModelProvider requires action-model Tools")
        super().__init__(namespace)
        self._model = model
        self._env = env
        self._cancel = check_cancelled or (lambda: None)
        self._episode_state = episode_state
        self._tools = tuple(tools)

    def reset(self) -> None:
        """Reset any session state held by the underlying model client."""
        self._model.reset()

    def tools(self) -> Sequence[rt.Tool[Any]]:
        """Return the action-model tools published by this provider."""
        return self._tools

    def _predict(self, obs: Any, *, steps: int, stateless: bool) -> Any:
        try:
            return self._model.predict(obs)
        except Exception as exc:
            if steps > 0 or not stateless or isinstance(exc, _PASSTHROUGH_ERRORS):
                raise
            raise rt.ToolPreExecutionError(
                str(exc), code="action_model_predict_failed"
            ) from exc

    def run(
        self,
        *,
        prepare_input: Callable[[], Any],
        execute_actions: Callable[[Any], ChunkOutcome],
        decode_actions: Callable[[Any], Any] | None = None,
        max_chunks: int = 1,
        capture_label: str | Callable[[Any], str] | None = None,
    ) -> RunResult:
        """Run up to ``max_chunks`` bounded predict-and-execute cycles.

        Handles cancellation, episode-end checks, stateless pre-execution error
        wrapping, optional :class:`CapturingEnvClient` prediction tagging across
        both prediction and execution, and post-step error escalation.
        """
        if type(max_chunks) is not int or max_chunks < 1:
            raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
        stateless = getattr(self._model, "is_stateless", False)
        if not isinstance(stateless, bool):
            raise ValueError(f"model.is_stateless must be a bool, got {stateless!r}")
        capturing = isinstance(self._env, CapturingEnvClient)
        chunks = 0
        steps = 0
        state: EpisodeState = (False, False)
        try:
            for _ in range(max_chunks):
                self._cancel()
                if any(state := _read_state(self._episode_state)):
                    return RunResult(chunks, steps, *state, "episode_ended")
                obs = prepare_input()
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
                    pred = self._predict(obs, steps=steps, stateless=stateless)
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
