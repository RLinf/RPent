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
from functools import partial
from typing import Any, Literal, NamedTuple, NoReturn

import numpy as np

from rpent import tools as rt

_POST_ERR = (rt.ToolRefusedError, rt.ToolPreExecutionError)
_PASS_ERR = (rt.ToolCancelled, *_POST_ERR)
_PRED_ERR = "action_model_predict_failed"


class EpisodeState(NamedTuple):
    terminated: bool = False
    truncated: bool = False
    done = property(lambda self: self.terminated or self.truncated)


class ChunkOutcome(NamedTuple):
    steps_executed: int
    terminated: bool = False
    truncated: bool = False
    stopped: bool = False
    stop_detail: str | None = None
    done = property(lambda self: self.terminated or self.truncated)


class ActionModelRunResult(NamedTuple):
    chunks_executed: int
    steps_executed: int
    terminated: bool
    truncated: bool
    stop_reason: Literal["max_chunks", "episode_ended", "empty_actions", "stopped"]
    stop_detail: str | None = None


def _actions(raw: Any) -> Sequence[Any] | np.ndarray:
    ok = isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray))
    if ok or (isinstance(raw, np.ndarray) and raw.ndim >= 1):
        return raw
    raise TypeError(f"Expected 1D+ ndarray or Sequence, got {type(raw).__name__}")


def _state(fn: Callable[[], EpisodeState] | None) -> EpisodeState:
    if isinstance(st := fn() if fn else EpisodeState(), EpisodeState):
        return st
    raise TypeError(f"Expected EpisodeState, got {type(st).__name__}")


def _post_err(steps: int, exc: BaseException) -> NoReturn:
    if steps and isinstance(exc, _POST_ERR):
        raise RuntimeError(f"Failed after {steps} step(s): {exc}") from exc
    raise exc


def step_actions_with_cancel(
    actions: Sequence[Any] | np.ndarray,
    step_action: Callable[[Any], Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    stop_when: Callable[[int, Any], bool | str | None] | None = None,
) -> ChunkOutcome:
    seq, steps = _actions(actions), 0
    try:
        for action in seq:
            if (st := _state(episode_state)).done:
                return ChunkOutcome(steps, *st)
            check_cancelled and check_cancelled()
            out, steps = step_action(action), steps + 1
            if stop_when and (stop := stop_when(steps, out)):
                detail = stop if isinstance(stop, str) else None
                return ChunkOutcome(steps, *_state(episode_state), True, detail)
    except _POST_ERR as exc:
        _post_err(steps, exc)
    return ChunkOutcome(steps, *_state(episode_state))


def run_action_model(
    model: Any,
    *,
    prepare_input: Callable[[], Any],
    execute_actions: Callable[[Any], ChunkOutcome],
    max_chunks: int = 1,
    decode_actions: Callable[[Any], Sequence[Any] | np.ndarray] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    chunk_context: Callable[[Any], Any] | None = None,
) -> ActionModelRunResult:
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
    if not isinstance(stateless := getattr(model, "is_stateless", False), bool):
        raise ValueError(f"model.is_stateless must be a bool, got {stateless!r}")
    chunks, steps, st, inp, Run = 0, 0, EpisodeState(), None, ActionModelRunResult
    try:
        for _ in range(max_chunks):
            for phase in (0, 1):
                check_cancelled and check_cancelled()
                if (st := _state(episode_state)).done:
                    return Run(chunks, steps, *st, "episode_ended")
                inp = prepare_input() if not phase else inp
            with chunk_context(inp) if chunk_context else nullcontext():
                try:
                    pred = model.predict(inp)
                except Exception as exc:
                    if steps or not stateless or isinstance(exc, _PASS_ERR):
                        raise
                    raise rt.ToolPreExecutionError(str(exc), code=_PRED_ERR) from exc
                default = pred.get("actions") if isinstance(pred, Mapping) else pred
                raw = decode_actions(pred) if decode_actions else default
                if not len(actions := _actions(raw)):
                    return Run(chunks, steps, *st, "empty_actions")
                check_cancelled and check_cancelled()
                if not isinstance(oc := execute_actions(actions), ChunkOutcome):
                    raise TypeError(f"Expected ChunkOutcome, got {type(oc).__name__}")
                if oc.steps_executed > 0:
                    chunks, steps = chunks + 1, steps + oc.steps_executed
                st = EpisodeState(oc.terminated, oc.truncated)
                if oc.done:
                    return Run(chunks, steps, *st, "episode_ended")
                if oc.stopped:
                    return Run(chunks, steps, *st, "stopped", oc.stop_detail)
    except _POST_ERR as exc:
        _post_err(steps, exc)
    return Run(chunks, steps, *st, "max_chunks")


class ActionModelProvider(rt.BaseToolProvider):
    def __init__(self, namespace: str, *calls: Any, model: Any, **kw: Any) -> None:
        if model is None or not calls:
            raise ValueError("ActionModelProvider requires a model and >= 1 call")
        if any(isinstance(fn, rt.Tool) or not callable(fn) for fn in calls):
            raise TypeError("ActionModelProvider requires callable hook factories")
        super().__init__(namespace)
        w = (lambda h: h) if (w := kw.pop("wrap_handler", None)) is None else w
        self._model, d = model, rt.tool(requires_action_model=True, **kw)
        self._tools = tuple(d(c).with_handler(w(partial(self._run, c))) for c in calls)

    def _run(self, fn: Callable[..., Any], **kw: Any) -> rt.ToolResult:
        if isinstance(raw := fn(**kw), rt.ToolResult):
            return raw
        cfg = {"max_chunks": kw.get("max_chunks", 1), **raw}
        res, err, fmt = None, cfg.pop("on_error", None), cfg.pop("format_result", None)
        try:
            res = run_action_model(self._model, **cfg)
            data = {k: v for k, v in res._asdict().items() if v is not None}
            out = fmt(res) if fmt else data
        except BaseException as exc:
            out = err(exc) if err else None
            if not isinstance(exc, Exception) or out is None:
                _post_err(res.steps_executed if res else 0, exc)
        return out if isinstance(out, rt.ToolResult) else rt.ToolResult(data=out)

    def reset(self) -> None:
        self._model.reset()

    def tools(self) -> Sequence[rt.Tool[Any]]:
        return self._tools
