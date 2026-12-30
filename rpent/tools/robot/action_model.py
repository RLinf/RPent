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

"""Unified action-model rollout primitive and :class:`ActionModelProvider`."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import Field

from rpent.tools.base import Tool, ToolResult, tool, tool_error
from rpent.tools.execution import ToolCancelled
from rpent.tools.protocol import BaseToolProvider

logger = logging.getLogger(__name__)

__all__ = [
    "ActionModelProvider",
    "ActionModelRunResult",
    "ChunkOutcome",
    "run_action_model",
    "step_actions_with_cancel",
]


def _noop_cancel() -> None:
    """Default no-op cancellation hook."""


def _read_flag(flag: Callable[[], bool] | None) -> bool:
    return bool(flag()) if flag is not None else False


def _normalize_stop(value: bool | str | None) -> tuple[bool, str | None]:
    if not value:
        return False, None
    return True, value if isinstance(value, str) else None


@dataclass(frozen=True)
class ChunkOutcome:
    """Objective result of executing one predicted action chunk on the robot/sim."""

    steps_executed: int
    terminated: bool = False
    truncated: bool = False
    stopped: bool = False
    stop_detail: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.steps_executed) is not int or self.steps_executed < 0:
            raise ValueError(
                f"steps_executed must be a non-negative int, got {self.steps_executed!r}"
            )
        if not isinstance(self.terminated, bool):
            raise ValueError(f"terminated must be a bool, got {self.terminated!r}")
        if not isinstance(self.truncated, bool):
            raise ValueError(f"truncated must be a bool, got {self.truncated!r}")
        if not isinstance(self.stopped, bool):
            raise ValueError(f"stopped must be a bool, got {self.stopped!r}")
        if self.stop_detail is not None and not isinstance(self.stop_detail, str):
            raise ValueError(
                f"stop_detail must be a str or None, got {type(self.stop_detail).__name__}"
            )
        if not isinstance(self.details, Mapping):
            raise ValueError(
                f"details must be a mapping, got {type(self.details).__name__}"
            )
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


@dataclass(frozen=True)
class ActionModelRunResult:
    """Objective facts collected across one bounded action-model rollout.

    Intentionally omits ``success``: task completion is determined from
    post-execution observations and environment status, never from whether
    action chunks executed without throwing.
    """

    chunks_executed: int
    steps_executed: int
    terminated: bool
    truncated: bool
    stop_reason: Literal[
        "completed", "episode_ended", "stopped", "empty_chunk", "error"
    ]
    stop_detail: str | None = None
    error: str | None = None
    chunk_details: tuple[Mapping[str, Any], ...] = ()
    prompt_used: str | None = None


def _default_format_result(result: ActionModelRunResult) -> dict[str, Any]:
    """Format an :class:`ActionModelRunResult` into a lean, canonical tool payload."""
    data: dict[str, Any] = {
        "chunks_executed": result.chunks_executed,
        "steps_executed": result.steps_executed,
        "terminated": result.terminated,
        "truncated": result.truncated,
        "stop_reason": result.stop_reason,
    }
    if result.stop_detail is not None:
        data["stop_detail"] = result.stop_detail
    if result.prompt_used is not None:
        data["prompt_used"] = result.prompt_used
    return data


def step_actions_with_cancel(
    actions: Iterable[Any],
    *,
    step_action: Callable[[Any], Any],
    check_cancelled: Callable[[], None] = _noop_cancel,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    stop_when: Callable[[], bool | str | None] | None = None,
) -> ChunkOutcome:
    """Execute single-step actions sequentially, checking cancel and stop signals per step."""
    steps = 0
    terminated = False
    truncated = False

    def _check_stop() -> ChunkOutcome | None:
        nonlocal terminated, truncated
        terminated = _read_flag(is_terminated)
        truncated = _read_flag(is_truncated)
        if terminated or truncated:
            return ChunkOutcome(
                steps_executed=steps,
                terminated=terminated,
                truncated=truncated,
            )
        if stop_when is not None:
            should_stop, stop_detail = _normalize_stop(stop_when())
            if should_stop:
                return ChunkOutcome(
                    steps_executed=steps,
                    terminated=terminated,
                    truncated=truncated,
                    stopped=True,
                    stop_detail=stop_detail,
                )
        return None

    for action in actions:
        check_cancelled()
        if steps == 0:
            early = _check_stop()
            if early is not None:
                return early
        step_action(action)
        steps += 1
        early = _check_stop()
        if early is not None:
            return early
    if steps == 0:
        terminated = _read_flag(is_terminated)
        truncated = _read_flag(is_truncated)
    return ChunkOutcome(
        steps_executed=steps,
        terminated=terminated,
        truncated=truncated,
    )


def run_action_model(
    *,
    predict: Callable[[Any], Any],
    prepare_input: Callable[[str | None], Any],
    execute_actions: Callable[[Sequence[Any], Callable[[], None]], ChunkOutcome],
    max_chunks: int = 1,
    prompt: str | None = None,
    decode_actions: Callable[[Any, Any], Sequence[Any]] | None = None,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    check_cancelled: Callable[[], None] = _noop_cancel,
    chunk_context: Callable[[str | None], AbstractContextManager[Any]] | None = None,
    should_stop: Callable[[ChunkOutcome], bool | str | None] | None = None,
    predict_is_stateless: bool = False,
) -> ActionModelRunResult:
    """Run a bounded closed-loop rollout over an action model (WAM/VLA) and robot/sim.

    Per-chunk execution order is strictly:
    1. ``check_cancelled()``
    2. Check ``is_terminated`` / ``is_truncated`` before ``prepare_input``
    3. ``prepare_input(prompt)``
    4. ``check_cancelled()``
    5. Inside ``chunk_context(prompt)`` (if provided):
       ``predict(model_input)``, optional ``decode_actions(prediction, model_input)``,
       empty-chunk check, ``check_cancelled()``, ``execute_actions(actions, check_cancelled)``
    6. Accumulate chunk/step counts and details
    7. Episode-end check (``outcome`` flags or ``is_terminated`` / ``is_truncated``)
    8. Custom early-stop check (``outcome.stopped`` or ``should_stop(outcome)``)

    ``ToolCancelled`` always propagates. When ``predict_is_stateless=True`` and
    ``predict(model_input)`` fails before any chunk or step has executed, the
    error is logged and returned with ``stop_reason="error"`` so the caller can
    surface ``execution_uncertain=False``. Errors from ``decode_actions``,
    stateful models, or failures after any chunk executes always propagate.
    """
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
    if prompt is not None and not isinstance(prompt, str):
        raise ValueError(f"prompt must be a str or None, got {type(prompt).__name__}")
    if not isinstance(predict_is_stateless, bool):
        raise ValueError(
            f"predict_is_stateless must be a bool, got {predict_is_stateless!r}"
        )

    chunks_executed = 0
    steps_executed = 0
    terminated = False
    truncated = False
    stop_reason: Literal[
        "completed", "episode_ended", "stopped", "empty_chunk", "error"
    ] = "completed"
    stop_detail: str | None = None
    chunk_details: list[Mapping[str, Any]] = []

    for _ in range(max_chunks):
        check_cancelled()
        term = _read_flag(is_terminated)
        trunc = _read_flag(is_truncated)
        if term or trunc:
            terminated = term
            truncated = trunc
            stop_reason = "episode_ended"
            break

        model_input = prepare_input(prompt)
        check_cancelled()

        ctx = chunk_context(prompt) if chunk_context is not None else nullcontext()
        with ctx:
            try:
                prediction = predict(model_input)
            except ToolCancelled:
                raise
            except Exception as exc:
                if (
                    predict_is_stateless
                    and chunks_executed == 0
                    and steps_executed == 0
                ):
                    logger.exception(
                        "Stateless action-model prediction failed before any step"
                    )
                    return ActionModelRunResult(
                        chunks_executed=0,
                        steps_executed=0,
                        terminated=terminated,
                        truncated=truncated,
                        stop_reason="error",
                        error=str(exc) or type(exc).__name__,
                        prompt_used=prompt,
                    )
                raise

            actions = (
                decode_actions(prediction, model_input)
                if decode_actions is not None
                else prediction
            )
            if len(actions) == 0:
                stop_reason = "empty_chunk"
                break

            check_cancelled()
            outcome = execute_actions(actions, check_cancelled)
            if not isinstance(outcome, ChunkOutcome):
                raise TypeError(
                    f"execute_actions must return ChunkOutcome, got {type(outcome).__name__}"
                )

        chunks_executed += 1
        steps_executed += outcome.steps_executed
        if outcome.details:
            chunk_details.append(dict(outcome.details))

        terminated = outcome.terminated or _read_flag(is_terminated)
        truncated = outcome.truncated or _read_flag(is_truncated)
        if terminated or truncated:
            stop_reason = "episode_ended"
            break

        if outcome.stopped:
            stop_reason = "stopped"
            stop_detail = outcome.stop_detail
            break
        if should_stop is not None:
            stop_flag, detail = _normalize_stop(should_stop(outcome))
            if stop_flag:
                stop_reason = "stopped"
                stop_detail = detail
                break

    return ActionModelRunResult(
        chunks_executed=chunks_executed,
        steps_executed=steps_executed,
        terminated=terminated,
        truncated=truncated,
        stop_reason=stop_reason,
        stop_detail=stop_detail,
        error=None,
        chunk_details=tuple(chunk_details),
        prompt_used=prompt,
    )


class ActionModelProvider(BaseToolProvider):
    """Expose a bounded action-model tool over borrowed model and robot callables.

    Injected callables and any underlying model/environment clients they capture
    are borrowed (never closed by :meth:`close`); runtime/caller code owns
    client teardown.
    """

    def __init__(
        self,
        *,
        predict: Callable[[Any], Any],
        prepare_input: Callable[[str | None], Any],
        execute_actions: Callable[[Sequence[Any], Callable[[], None]], ChunkOutcome],
        decode_actions: Callable[[Any, Any], Sequence[Any]] | None = None,
        is_terminated: Callable[[], bool] | None = None,
        is_truncated: Callable[[], bool] | None = None,
        check_cancelled: Callable[[], None] = _noop_cancel,
        chunk_context: Callable[[str | None], AbstractContextManager[Any]]
        | None = None,
        should_stop: Callable[[ChunkOutcome], bool | str | None] | None = None,
        namespace: str = "action_model",
        tool_name: str = "act",
        description: str | None = None,
        max_chunks_default: int = 1,
        max_chunks_cap: int = 20,
        predict_is_stateless: bool = False,
        tool_hook: Callable[[Tool], Tool] | None = None,
        format_result: Callable[[ActionModelRunResult], Mapping[str, Any]]
        | None = None,
    ) -> None:
        super().__init__(namespace)
        if not callable(predict):
            raise TypeError("predict must be callable")
        if not callable(prepare_input):
            raise TypeError("prepare_input must be callable")
        if not callable(execute_actions):
            raise TypeError("execute_actions must be callable")
        if decode_actions is not None and not callable(decode_actions):
            raise TypeError("decode_actions must be callable or None")
        if is_terminated is not None and not callable(is_terminated):
            raise TypeError("is_terminated must be callable or None")
        if is_truncated is not None and not callable(is_truncated):
            raise TypeError("is_truncated must be callable or None")
        if not callable(check_cancelled):
            raise TypeError("check_cancelled must be callable")
        if chunk_context is not None and not callable(chunk_context):
            raise TypeError("chunk_context must be callable or None")
        if should_stop is not None and not callable(should_stop):
            raise TypeError("should_stop must be callable or None")
        if tool_hook is not None and not callable(tool_hook):
            raise TypeError("tool_hook must be callable or None")
        if format_result is not None and not callable(format_result):
            raise TypeError("format_result must be callable or None")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(f"tool_name must be a non-empty string, got {tool_name!r}")
        if description is not None and (
            not isinstance(description, str) or not description.strip()
        ):
            raise ValueError(
                f"description must be a non-empty string or None, got {description!r}"
            )
        if type(max_chunks_cap) is not int or max_chunks_cap < 1:
            raise ValueError(
                f"max_chunks_cap must be a positive int, got {max_chunks_cap!r}"
            )
        if (
            type(max_chunks_default) is not int
            or not 1 <= max_chunks_default <= max_chunks_cap
        ):
            raise ValueError(
                f"max_chunks_default must be an int in [1, {max_chunks_cap}], "
                f"got {max_chunks_default!r}"
            )
        if not isinstance(predict_is_stateless, bool):
            raise ValueError(
                f"predict_is_stateless must be a bool, got {predict_is_stateless!r}"
            )

        self._predict = predict
        self._prepare_input = prepare_input
        self._execute_actions = execute_actions
        self._decode_actions = decode_actions
        self._is_terminated = is_terminated
        self._is_truncated = is_truncated
        self._check_cancelled = check_cancelled
        self._chunk_context = chunk_context
        self._should_stop = should_stop
        self._tool_name = tool_name.strip()
        self._description = description.strip() if description is not None else None
        self._max_chunks_default = max_chunks_default
        self._max_chunks_cap = max_chunks_cap
        self._predict_is_stateless = predict_is_stateless
        self._tool_hook = tool_hook
        self._format_result = format_result

    def _resolve_max_chunks(self, max_chunks: int | None) -> int:
        if max_chunks is None:
            return self._max_chunks_default
        if type(max_chunks) is not int or not 1 <= max_chunks <= self._max_chunks_cap:
            raise ValueError(
                f"max_chunks must be an int in [1, {self._max_chunks_cap}], "
                f"got {max_chunks!r}"
            )
        return max_chunks

    def _with_chunk_bounds(self, decl: Tool) -> Tool:
        """Tailor ``max_chunks`` default and upper bound to provider config."""
        default_chunks = self._max_chunks_default
        max_cap = self._max_chunks_cap
        max_chunks_type = Annotated[
            int,
            Field(
                ge=1,
                le=max_cap,
                description=(
                    f"Maximum number of action-model chunks to predict and execute "
                    f"(default {default_chunks}, max {max_cap})."
                ),
            ),
        ]
        return decl.with_field_overrides(
            {"max_chunks": (max_chunks_type, default_chunks)},
            model_name=f"{decl.name}BoundedParameters",
        )

    def tools(self) -> Sequence[Tool]:
        """Return the configured action-model tool with bounds and optional hook applied."""
        decl: Tool = self.act
        decl = decl.wrap(name=self._tool_name, description=self._description)
        decl = self._with_chunk_bounds(decl)
        if self._tool_hook is None:
            return (decl,)
        hooked = self._tool_hook(decl)
        if not isinstance(hooked, Tool):
            raise TypeError(
                f"tool_hook must return a Tool, got {type(hooked).__name__}"
            )
        if hooked.name != self._tool_name:
            raise ValueError(
                f"tool_hook must preserve tool name {self._tool_name!r}, "
                f"got {hooked.name!r}"
            )
        if not hooked.requires_action_model:
            raise ValueError(
                f"tool_hook for {self._tool_name!r} must preserve requires_action_model=True"
            )
        return (hooked,)

    def _format_run_result(self, result: ActionModelRunResult) -> ToolResult:
        if result.stop_reason == "error":
            return tool_error(
                "action_model_predict_failed",
                result.error or "action model predict failed",
            )
        formatter = self._format_result or _default_format_result
        payload = formatter(result)
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"format_result must return a mapping, got {type(payload).__name__}"
            )
        return ToolResult(data=dict(payload))

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        requires_action_model=True,
        uncertain_on_error=True,
        exclude=("prompt",),
    )
    def act(
        self,
        max_chunks: Annotated[int, Field(ge=1, le=20)] | None = None,
        *,
        prompt: str | None = None,
    ) -> ToolResult:
        """Execute bounded action-model chunks, then inspect the observed state.

        Returns ``tool_result`` with ``chunks_executed``, ``steps_executed``,
        ``terminated``, ``truncated``, and ``stop_reason``. ``prompt`` is
        excluded from the default schema unless enabled via ``tool_hook``.

        Args:
            max_chunks: Maximum number of action-model chunks to predict and execute (default 1, max 20).
        """
        if self._tool_hook is None and prompt is not None:
            raise ValueError(
                "prompt is not enabled; configure tool_hook to accept prompt"
            )
        resolved_chunks = self._resolve_max_chunks(max_chunks)
        result = run_action_model(
            predict=self._predict,
            prepare_input=self._prepare_input,
            execute_actions=self._execute_actions,
            max_chunks=resolved_chunks,
            prompt=prompt,
            decode_actions=self._decode_actions,
            is_terminated=self._is_terminated,
            is_truncated=self._is_truncated,
            check_cancelled=self._check_cancelled,
            chunk_context=self._chunk_context,
            should_stop=self._should_stop,
            predict_is_stateless=self._predict_is_stateless,
        )
        return self._format_run_result(result)
