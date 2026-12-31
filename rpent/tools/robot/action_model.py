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

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from rpent.tools.base import Tool, ToolPreExecutionError, ToolRefusedError
from rpent.tools.execution import ToolCancelled
from rpent.tools.protocol import BaseToolProvider

_POST_ERR = (ToolRefusedError, ToolPreExecutionError)
_PASS_ERR = (ToolCancelled, *_POST_ERR)
_PRED_ERR = "action_model_predict_failed"


def _validate_actions(raw: Any) -> Sequence[Any] | np.ndarray:
    is_seq = isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray))
    if is_seq or (isinstance(raw, np.ndarray) and raw.ndim >= 1):
        return raw
    raise TypeError(f"Expected 1D+ ndarray or Sequence, got {type(raw).__name__}")


@dataclass(frozen=True)
class EpisodeState:
    terminated: bool = False
    truncated: bool = False
    done = property(lambda self: self.terminated or self.truncated)


@dataclass(frozen=True)
class ChunkOutcome:
    steps_executed: int
    terminated: bool = False
    truncated: bool = False
    stopped: bool = False
    stop_detail: str | None = None
    done = property(lambda self: self.terminated or self.truncated)


@dataclass(frozen=True)
class ActionModelRunResult:
    chunks_executed: int
    steps_executed: int
    terminated: bool
    truncated: bool
    stop_reason: Literal["max_chunks", "episode_ended", "empty_actions", "stopped"]
    stop_detail: str | None = None


def _read_state(fn: Callable[[], EpisodeState] | None) -> EpisodeState:
    st = fn() if fn else EpisodeState()
    if not isinstance(st, EpisodeState):
        raise TypeError(f"Expected EpisodeState, got {type(st).__name__}")
    return st


def resolve_predict_is_stateless(model: Any) -> bool:
    raw = getattr(model, "is_stateless", False)
    if not isinstance(raw, bool):
        raise ValueError(f"model.is_stateless must be a bool, got {raw!r}")
    return raw


def step_actions_with_cancel(
    actions: Sequence[Any] | np.ndarray,
    step_action: Callable[[Any], Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    stop_when: Callable[[int, Any], bool | str | None] | None = None,
) -> ChunkOutcome:
    seq, steps, st = _validate_actions(actions), 0, _read_state(episode_state)
    if len(seq) and not st.done:
        try:
            for action in seq:
                if (st := _read_state(episode_state)).done:
                    break
                check_cancelled and check_cancelled()
                out = step_action(action)
                steps += 1
                if stop_when and (stop := stop_when(steps, out)):
                    st = _read_state(episode_state)
                    d = stop if isinstance(stop, str) else None
                    return ChunkOutcome(steps, st.terminated, st.truncated, True, d)
            else:
                st = _read_state(episode_state)
        except _POST_ERR as exc:
            if steps > 0:
                raise RuntimeError(f"Failed after {steps} step(s): {exc}") from exc
            raise
    return ChunkOutcome(steps, st.terminated, st.truncated)


def run_action_model(
    *,
    prepare_input: Callable[[], Any],
    predict: Callable[[Any], Any],
    execute_actions: Callable[[Any], ChunkOutcome],
    max_chunks: int = 1,
    decode_actions: Callable[[Any], Sequence[Any] | np.ndarray] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    chunk_context: Callable[[Any], Any] | None = None,
    predict_is_stateless: bool = False,
) -> ActionModelRunResult:
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
    if not isinstance(predict_is_stateless, bool):
        raise ValueError("predict_is_stateless must be bool")
    c, s, tm, tr, R, inp = 0, 0, False, False, ActionModelRunResult, None
    try:
        for _ in range(max_chunks):
            for phase in (0, 1):
                check_cancelled and check_cancelled()
                if (st := _read_state(episode_state)).done:
                    return R(c, s, st.terminated, st.truncated, "episode_ended")
                inp = prepare_input() if phase == 0 else inp
            with chunk_context(inp) if chunk_context else nullcontext():
                try:
                    pred = predict(inp)
                except Exception as exc:
                    if s or not predict_is_stateless or isinstance(exc, _PASS_ERR):
                        raise
                    raise ToolPreExecutionError(str(exc), code=_PRED_ERR) from exc
                raw = decode_actions(pred) if decode_actions else pred
                if not decode_actions and isinstance(raw, Mapping):
                    raw = raw.get("actions")
                if not len(actions := _validate_actions(raw)):
                    return R(c, s, tm, tr, "empty_actions")
                check_cancelled and check_cancelled()
                oc = execute_actions(actions)
                if not isinstance(oc, ChunkOutcome):
                    raise TypeError(f"Expected ChunkOutcome, got {type(oc).__name__}")
                c, s = (c + 1, s + n) if (n := oc.steps_executed) > 0 else (c, s)
                tm, tr = oc.terminated, oc.truncated
                if oc.done:
                    return R(c, s, tm, tr, "episode_ended")
                if oc.stopped:
                    return R(c, s, tm, tr, "stopped", oc.stop_detail)
    except _POST_ERR as exc:
        if s:
            raise RuntimeError(f"Failed after {s} step(s): {exc}") from exc
        raise
    return R(c, s, tm, tr, "max_chunks")


class ActionModelProvider(BaseToolProvider):
    def __init__(self, namespace: str, *tools: Tool[Any]) -> None:
        bad = any(not isinstance(t, Tool) or not t.requires_action_model for t in tools)
        if not tools or bad:
            raise ValueError("Requires Tool(s) with requires_action_model=True")
        super().__init__(namespace)
        self._tools = tuple(tools)

    def tools(self) -> Sequence[Tool[Any]]:
        return self._tools
