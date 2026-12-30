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
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, create_model

from rpent.tools.base import (
    Tool,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
    ToolSpec,
)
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
        if (
            not isinstance(self.steps_executed, int)
            or isinstance(self.steps_executed, bool)
            or self.steps_executed < 0
        ):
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
    stop_reason: Literal["max_chunks", "episode_ended", "empty_chunk", "stopped"]
    stop_detail: str | None = None
    chunk_details: tuple[Mapping[str, Any], ...] = ()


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
    return data


def step_actions_with_cancel(
    actions: Iterable[Any],
    step_action: Callable[[Any], Any],
    *,
    check_cancelled: Callable[[], None] | None = None,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    stop_when: Callable[[int, Any], bool | str | None] | None = None,
) -> ChunkOutcome:
    """Execute single-step actions sequentially, checking cancel and stop signals per step."""
    cancel = check_cancelled if check_cancelled is not None else _noop_cancel
    steps = 0
    terminated = _read_flag(is_terminated)
    truncated = _read_flag(is_truncated)
    if terminated or truncated:
        return ChunkOutcome(
            steps_executed=0,
            terminated=terminated,
            truncated=truncated,
        )

    for action in actions:
        cancel()
        step_result = step_action(action)
        steps += 1
        terminated = _read_flag(is_terminated)
        truncated = _read_flag(is_truncated)
        if terminated or truncated:
            return ChunkOutcome(
                steps_executed=steps,
                terminated=terminated,
                truncated=truncated,
            )
        if stop_when is not None:
            should_stop, stop_detail = _normalize_stop(stop_when(steps, step_result))
            if should_stop:
                return ChunkOutcome(
                    steps_executed=steps,
                    terminated=terminated,
                    truncated=truncated,
                    stopped=True,
                    stop_detail=stop_detail,
                )

    return ChunkOutcome(
        steps_executed=steps,
        terminated=terminated,
        truncated=truncated,
    )


def run_action_model(
    *,
    prepare_input: Callable[[], Any],
    predict: Callable[[Any], Any],
    execute_actions: Callable[[Any, Callable[[], None]], ChunkOutcome],
    max_chunks: int = 1,
    decode_actions: Callable[[Any, Any], Sequence[Any]] | None = None,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    should_stop: Callable[[ChunkOutcome], bool | str | None] | None = None,
    predict_is_stateless: bool = False,
) -> ActionModelRunResult:
    """Run a bounded closed-loop rollout over an action model (WAM/VLA) and robot/sim.

    Per-chunk execution order is strictly:
    1. ``check_cancelled()``
    2. On chunk 0, check ``is_terminated`` / ``is_truncated`` before ``prepare_input``
    3. ``prepare_input()``
    4. ``check_cancelled()``
    5. Re-check ``is_terminated`` / ``is_truncated`` before ``predict``
    6. ``predict(model_input)``, optional ``decode_actions(prediction, model_input)``,
       empty-chunk check, ``check_cancelled()``, ``execute_actions(actions, cancel)``
    7. Accumulate step/chunk counts (``chunks_executed`` increments only when
       ``outcome.steps_executed > 0``) and details
    8. Check ``outcome.terminated`` / ``outcome.truncated``, ``outcome.stopped``,
       ``should_stop(outcome)``, and (when ``outcome`` did not report episode end)
       poll ``is_terminated`` / ``is_truncated`` once.

    ``ToolCancelled``, ``ToolRefusedError``, and ``ToolPreExecutionError`` always
    propagate directly. When ``predict_is_stateless=True`` and ``predict(model_input)``
    fails before any chunk or step has executed, the failure is logged and raised
    as :class:`ToolPreExecutionError` with ``code="action_model_predict_failed"``.
    """
    if (
        not isinstance(max_chunks, int)
        or isinstance(max_chunks, bool)
        or max_chunks < 1
    ):
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
    if not isinstance(predict_is_stateless, bool):
        raise ValueError(
            f"predict_is_stateless must be a bool, got {predict_is_stateless!r}"
        )

    cancel = check_cancelled if check_cancelled is not None else _noop_cancel
    chunks_executed = 0
    steps_executed = 0
    terminated = False
    truncated = False
    stop_reason: Literal["max_chunks", "episode_ended", "empty_chunk", "stopped"] = (
        "max_chunks"
    )
    stop_detail: str | None = None
    chunk_details: list[Mapping[str, Any]] = []

    for chunk_idx in range(max_chunks):
        cancel()
        if chunk_idx == 0:
            term = _read_flag(is_terminated)
            trunc = _read_flag(is_truncated)
            if term or trunc:
                terminated = term
                truncated = trunc
                stop_reason = "episode_ended"
                break

        model_input = prepare_input()
        cancel()

        # Re-check termination/truncation after prepare_input (e.g. obs refresh).
        term = _read_flag(is_terminated)
        trunc = _read_flag(is_truncated)
        if term or trunc:
            terminated = term
            truncated = trunc
            stop_reason = "episode_ended"
            break

        try:
            prediction = predict(model_input)
        except (ToolCancelled, ToolRefusedError, ToolPreExecutionError):
            raise
        except Exception as exc:
            if predict_is_stateless and chunks_executed == 0 and steps_executed == 0:
                logger.warning(
                    "Stateless action-model prediction failed before any step: %s",
                    exc,
                )
                raise ToolPreExecutionError(
                    str(exc) or type(exc).__name__,
                    code="action_model_predict_failed",
                ) from exc
            raise

        if decode_actions is not None:
            actions = decode_actions(prediction, model_input)
        else:
            if isinstance(
                prediction, (Mapping, str, bytes, bytearray)
            ) or not isinstance(prediction, Sequence):
                raise TypeError(
                    "predict must return a non-string Sequence when decode_actions "
                    f"is None, got {type(prediction).__name__}"
                )
            actions = prediction

        if len(actions) == 0:
            stop_reason = "empty_chunk"
            break

        cancel()
        outcome = execute_actions(actions, cancel)
        if not isinstance(outcome, ChunkOutcome):
            raise TypeError(
                f"execute_actions must return ChunkOutcome, got {type(outcome).__name__}"
            )

        if outcome.steps_executed > 0:
            chunks_executed += 1
        steps_executed += outcome.steps_executed
        if outcome.details:
            chunk_details.append(dict(outcome.details))

        if outcome.terminated or outcome.truncated:
            terminated = outcome.terminated
            truncated = outcome.truncated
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
        if is_terminated is not None or is_truncated is not None:
            term = _read_flag(is_terminated)
            trunc = _read_flag(is_truncated)
            if term or trunc:
                terminated = term
                truncated = trunc
                stop_reason = "episode_ended"
                break

    return ActionModelRunResult(
        chunks_executed=chunks_executed,
        steps_executed=steps_executed,
        terminated=terminated,
        truncated=truncated,
        stop_reason=stop_reason,
        stop_detail=stop_detail,
        chunk_details=tuple(chunk_details),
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
        tool_name: str,
        description: str,
        predict: Callable[[Any], Any],
        build_input: Callable[[Mapping[str, Any]], Any],
        execute_actions: Callable[[Any, Callable[[], None]], ChunkOutcome],
        name: str | None = None,
        max_chunks_default: int = 1,
        max_chunks_cap: int = 20,
        decode_actions: Callable[[Any, Any], Sequence[Any]] | None = None,
        is_terminated: Callable[[], bool] | None = None,
        is_truncated: Callable[[], bool] | None = None,
        check_cancelled: Callable[[], None] | None = None,
        should_stop: Callable[[ChunkOutcome], bool | str | None] | None = None,
        format_result: Callable[[ActionModelRunResult], Mapping[str, Any]]
        | None = None,
        wrap_tool: Callable[[Tool], Tool] | None = None,
        predict_is_stateless: bool = False,
        namespace: str | None = None,
    ) -> None:
        resolved_namespace = (
            namespace
            if namespace is not None
            else (name if name is not None else "action_model")
        )
        if not isinstance(resolved_namespace, str) or not resolved_namespace.strip():
            raise ValueError(
                f"namespace must be a non-empty string, got {resolved_namespace!r}"
            )
        super().__init__(resolved_namespace.strip())
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(f"tool_name must be a non-empty string, got {tool_name!r}")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"description must be a non-empty string, got {description!r}"
            )
        if (
            not isinstance(max_chunks_cap, int)
            or isinstance(max_chunks_cap, bool)
            or max_chunks_cap < 1
        ):
            raise ValueError(
                f"max_chunks_cap must be a positive int, got {max_chunks_cap!r}"
            )
        if (
            not isinstance(max_chunks_default, int)
            or isinstance(max_chunks_default, bool)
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

        self._tool_name = tool_name.strip()
        self._description = description.strip()
        self._predict = predict
        self._build_input = build_input
        self._execute_actions = execute_actions
        self._max_chunks_default = max_chunks_default
        self._max_chunks_cap = max_chunks_cap
        self._decode_actions = decode_actions
        self._is_terminated = is_terminated
        self._is_truncated = is_truncated
        self._check_cancelled = check_cancelled
        self._should_stop = should_stop
        self._format_result = format_result
        self._wrap_tool = wrap_tool
        self._predict_is_stateless = predict_is_stateless

    def tools(self) -> tuple[Tool, ...]:
        """Return the configured action-model tool with bounds and optional hook applied."""
        args_model = create_model(
            f"{self._tool_name}_args",
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            max_chunks=(
                Annotated[
                    int,
                    Field(
                        ge=1,
                        le=self._max_chunks_cap,
                        description=(
                            f"Maximum number of action-model chunks to predict and execute "
                            f"(default {self._max_chunks_default}, max {self._max_chunks_cap})."
                        ),
                        json_schema_extra={"default": self._max_chunks_default},
                    ),
                ],
                self._max_chunks_default,
            ),
        )
        require_max_chunks = False

        def _entry(**kwargs: Any) -> ToolResult:
            return self._dispatch(require_max_chunks, **kwargs)

        base_tool = Tool(
            spec=ToolSpec(
                name=self._tool_name,
                description=self._description,
                _input_schema={"type": "object", "properties": {}},
                preserve_result=True,
                requires_action_model=True,
            ),
            handler=_entry,
        ).wrap(args_schema=args_model)

        if self._wrap_tool is None:
            return (base_tool,)

        hooked = self._wrap_tool(base_tool)
        if not isinstance(hooked, Tool):
            raise TypeError(
                f"wrap_tool must return a Tool, got {type(hooked).__name__}"
            )
        if hooked.name != self._tool_name:
            raise ValueError(
                f"wrap_tool must preserve tool name {self._tool_name!r}, "
                f"got {hooked.name!r}"
            )
        if not hooked.requires_action_model:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve requires_action_model=True"
            )
        if hooked.spec.readonly:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve readonly=False"
            )
        if hooked.spec.lock_group != "robot":
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve lock_group='robot'"
            )
        if not hooked.spec.is_exclusive:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve exclusive=True"
            )
        if hooked.spec.resolved_observation_mode not in ("auto", "full"):
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve observation_mode in ('auto', 'full')"
            )
        if not hooked.spec.preserve_result:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve preserve_result=True"
            )
        if not hooked.spec.may_have_side_effects_on_error:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve may_have_side_effects_on_error=True"
            )
        if hooked.args_schema is None:
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve a Pydantic "
                "args_schema with ConfigDict(extra='forbid')"
            )
        if hooked.args_schema.model_config.get("extra") != "forbid":
            raise ValueError(
                f"wrap_tool for {self._tool_name!r} must preserve extra='forbid' on args_schema"
            )
        if "max_chunks" not in hooked.args_schema.model_fields:
            if hooked.handler is base_tool.handler:
                raise ValueError(
                    "wrap_tool removed 'max_chunks' from args_schema without wrapping "
                    "handler via transform_args"
                )
            require_max_chunks = True
        return (hooked,)

    def _dispatch(self, require_max_chunks: bool, /, **kwargs: Any) -> ToolResult:
        if require_max_chunks and "max_chunks" not in kwargs:
            raise ToolRefusedError(
                "wrap_tool removed 'max_chunks' from args_schema without supplying "
                "'max_chunks' via transform_args",
                code="invalid_max_chunks",
            )
        max_chunks = kwargs.pop("max_chunks", self._max_chunks_default)
        if max_chunks is None:
            max_chunks = self._max_chunks_default
        if (
            not isinstance(max_chunks, int)
            or isinstance(max_chunks, bool)
            or not 1 <= max_chunks <= self._max_chunks_cap
        ):
            raise ToolRefusedError(
                f"max_chunks must be an integer in [1, {self._max_chunks_cap}], "
                f"got {max_chunks!r}",
                code="invalid_max_chunks",
            )
        params = dict(kwargs)
        result = run_action_model(
            prepare_input=lambda: self._build_input(dict(params)),
            predict=self._predict,
            execute_actions=self._execute_actions,
            max_chunks=max_chunks,
            decode_actions=self._decode_actions,
            is_terminated=self._is_terminated,
            is_truncated=self._is_truncated,
            check_cancelled=self._check_cancelled,
            should_stop=self._should_stop,
            predict_is_stateless=self._predict_is_stateless,
        )
        formatter = self._format_result or _default_format_result
        payload = formatter(result)
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"format_result must return a mapping, got {type(payload).__name__}"
            )
        return ToolResult(data=dict(payload))
