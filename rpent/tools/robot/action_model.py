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

import copy
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol, TypeVar, runtime_checkable

import numpy as np
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    create_model,
)

from rpent.tools.base import (
    Tool,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
    ToolSpec,
)
from rpent.tools.execution import ToolCancelled
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    ActionModelClient,
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)
from rpent.utils.logging import get_logger

logger = get_logger("action_model")

_ActionT = TypeVar("_ActionT")
_StepResultT = TypeVar("_StepResultT")
_InputT = TypeVar("_InputT")
_PredT = TypeVar("_PredT")

__all__ = [
    "ActionModelProvider",
    "ActionModelRunResult",
    "ChunkOutcome",
    "resolve_predict_is_stateless",
    "run_action_model",
    "step_actions_with_cancel",
]


@runtime_checkable
class _StatelessAwareClient(Protocol):
    """Optional client protocol declaring whether ``predict`` is stateless."""

    @property
    def is_stateless(self) -> bool:
        """Return whether prediction failures before any step leave no state."""
        ...


def _noop_cancel() -> None:
    """Default no-op cancellation hook."""


def _normalize_stop(value: bool | str | None) -> tuple[bool, str | None]:
    if not value:
        return False, None
    return True, value if isinstance(value, str) else None


def _require_pos_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _read_episode_state(
    episode_state: Callable[[], EpisodeState] | None,
) -> EpisodeState:
    if episode_state is None:
        return EpisodeState()
    state = episode_state()
    if not isinstance(state, EpisodeState):
        raise TypeError(
            f"episode_state must return EpisodeState, got {type(state).__name__}"
        )
    return state


def _validate_action_sequence(raw: Any) -> Sequence[Any] | np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim < 1:
            raise TypeError(
                f"Action ndarray must be at least 1D, got shape {raw.shape}"
            )
        return raw
    if isinstance(raw, (Mapping, str, bytes, bytearray)) or not isinstance(
        raw, Sequence
    ):
        raise TypeError(
            "Actions must be a 1D+ numpy ndarray or non-string Sequence, "
            f"got {type(raw).__name__}"
        )
    return raw


def _extract_actions(prediction: Any) -> Sequence[Any] | np.ndarray:
    if isinstance(prediction, Mapping):
        if "actions" not in prediction:
            raise TypeError(
                "Prediction mapping must contain an 'actions' key when "
                f"decode_actions is None, got keys {sorted(prediction, key=repr)!r}"
            )
        raw = prediction["actions"]
    else:
        raw = prediction
    return _validate_action_sequence(raw)


@dataclass(frozen=True)
class ActionModelRunResult:
    """Objective facts collected across one bounded action-model rollout."""

    chunks_executed: int
    steps_executed: int
    terminated: bool
    truncated: bool
    stop_reason: Literal["max_chunks", "episode_ended", "empty_actions", "stopped"]
    stop_detail: str | None = None


def _default_format_result(result: ActionModelRunResult) -> dict[str, Any]:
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
    actions: Sequence[_ActionT] | np.ndarray,
    step_action: Callable[[_ActionT], _StepResultT],
    *,
    check_cancelled: Callable[[], None] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    stop_when: Callable[[int, _StepResultT], bool | str | None] | None = None,
) -> ChunkOutcome:
    """Execute actions sequentially, checking episode state, cancel, and stop signals.

    Args:
        actions: Non-string sequence or 1D+ ndarray of actions to execute.
        step_action: Callback applying one action and returning a step result.
        check_cancelled: Optional hook called before each step to abort early.
        episode_state: Optional callback returning current episode termination flags.
        stop_when: Optional callback receiving ``(steps_executed, step_result)``;
            a truthy return (or non-empty string detail) stops execution.

    Returns:
        A :class:`ChunkOutcome` summarizing executed steps and stop state.

    Raises:
        ToolRefusedError: If raised before any step has executed.
        ToolPreExecutionError: If raised before any step has executed.
        RuntimeError: If a :class:`ToolRefusedError` or
            :class:`ToolPreExecutionError` is raised after at least one step has
            already executed (original exception chained as ``__cause__``).
    """
    validated = _validate_action_sequence(actions)
    if len(validated) == 0:
        state = _read_episode_state(episode_state)
        return ChunkOutcome(
            steps_executed=0,
            terminated=state.terminated,
            truncated=state.truncated,
        )

    cancel = check_cancelled if check_cancelled is not None else _noop_cancel
    steps = 0
    try:
        for action in validated:
            state = _read_episode_state(episode_state)
            if state.done:
                return ChunkOutcome(
                    steps_executed=steps,
                    terminated=state.terminated,
                    truncated=state.truncated,
                )
            cancel()
            step_out = step_action(action)
            steps += 1
            if stop_when is not None:
                stopped, detail = _normalize_stop(stop_when(steps, step_out))
                if stopped:
                    state = _read_episode_state(episode_state)
                    return ChunkOutcome(
                        steps_executed=steps,
                        terminated=state.terminated,
                        truncated=state.truncated,
                        stopped=True,
                        stop_detail=detail,
                    )

        state = _read_episode_state(episode_state)
    except (ToolRefusedError, ToolPreExecutionError) as exc:
        if steps > 0:
            raise RuntimeError(
                f"Action step failed after {steps} executed step(s): {exc}"
            ) from exc
        raise
    return ChunkOutcome(
        steps_executed=steps,
        terminated=state.terminated,
        truncated=state.truncated,
    )


def run_action_model(
    *,
    prepare_input: Callable[[], _InputT],
    predict: Callable[[_InputT], _PredT],
    execute_actions: Callable[[Any], ChunkOutcome],
    max_chunks: int = 1,
    decode_actions: Callable[[_PredT], Sequence[Any] | np.ndarray] | None = None,
    episode_state: Callable[[], EpisodeState] | None = None,
    check_cancelled: Callable[[], None] = _noop_cancel,
    chunk_context: Callable[[_InputT], AbstractContextManager[Any]] | None = None,
    predict_is_stateless: bool = False,
) -> ActionModelRunResult:
    """Run a bounded closed-loop rollout over an action model and robot/sim.

    Args:
        prepare_input: Callback producing the next model input observation.
        predict: Action-model inference callback consuming ``prepare_input()``.
        execute_actions: Callback executing one decoded action chunk.
        max_chunks: Maximum number of chunks to predict and execute (``>= 1``).
        decode_actions: Optional decoder converting ``prediction`` into an
            action sequence or 1D+ ndarray.
        episode_state: Optional callback returning current episode termination flags.
        check_cancelled: Hook called between rollout phases to abort early.
        chunk_context: Optional context manager factory invoked with
            ``model_input`` to wrap ``predict``, ``decode_actions``, and
            ``execute_actions`` for each live chunk.
        predict_is_stateless: When ``True``, prediction errors before any step
            raise :class:`ToolPreExecutionError` instead of propagating raw errors.

    Returns:
        An :class:`ActionModelRunResult` with executed counts and stop reason.

    Raises:
        ValueError: If ``max_chunks`` is not a positive ``int`` or
            ``predict_is_stateless`` is not a ``bool``.
        TypeError: If ``episode_state`` does not return an :class:`EpisodeState`,
            decoded actions are invalid, or ``execute_actions`` does not return a
            :class:`ChunkOutcome`.
        ToolCancelled: If ``check_cancelled`` or a callback aborts the rollout.
        ToolRefusedError: If raised before any step has executed.
        ToolPreExecutionError: If a stateless prediction fails before any step,
            or if raised before any step has executed.
        RuntimeError: If a :class:`ToolRefusedError` or
            :class:`ToolPreExecutionError` is raised after at least one step has
            already executed (original exception chained as ``__cause__``).
    """
    _require_pos_int(max_chunks, "max_chunks")
    if not isinstance(predict_is_stateless, bool):
        raise ValueError(
            f"predict_is_stateless must be a bool, got {predict_is_stateless!r}"
        )

    chunks_executed = 0
    steps_executed = 0
    terminated = False
    truncated = False
    stop_reason: Literal["max_chunks", "episode_ended", "empty_actions", "stopped"] = (
        "max_chunks"
    )
    stop_detail: str | None = None

    for _ in range(max_chunks):
        try:
            # 1. Pre-chunk cancel/episode check and observation.
            check_cancelled()
            state = _read_episode_state(episode_state)
            if state.done:
                terminated, truncated = state.terminated, state.truncated
                stop_reason = "episode_ended"
                break

            model_input = prepare_input()
            check_cancelled()
            state = _read_episode_state(episode_state)
            if state.done:
                terminated, truncated = state.terminated, state.truncated
                stop_reason = "episode_ended"
                break

            ctx = (
                chunk_context(model_input)
                if chunk_context is not None
                else nullcontext()
            )
            with ctx:
                # 2. Predict and classify pre-step stateless failures.
                try:
                    prediction = predict(model_input)
                except (ToolCancelled, ToolRefusedError, ToolPreExecutionError):
                    raise
                except Exception as exc:
                    if steps_executed == 0 and predict_is_stateless:
                        logger.warning(
                            "Stateless action-model prediction failed before any step: %s",
                            exc,
                        )
                        raise ToolPreExecutionError(
                            f"Action model prediction failed: {exc}",
                            code="action_model_predict_failed",
                        ) from exc
                    raise

                # 3. Decode prediction and guard empty chunks.
                actions = (
                    _validate_action_sequence(decode_actions(prediction))
                    if decode_actions is not None
                    else _extract_actions(prediction)
                )
                if len(actions) == 0:
                    stop_reason = "empty_actions"
                    break

                # 4. Execute chunk and update stop accounting.
                check_cancelled()
                outcome = execute_actions(actions)
                if not isinstance(outcome, ChunkOutcome):
                    raise TypeError(
                        f"execute_actions must return ChunkOutcome, got {type(outcome).__name__}"
                    )
                if outcome.steps_executed > 0:
                    chunks_executed += 1
                    steps_executed += outcome.steps_executed

                terminated, truncated = outcome.terminated, outcome.truncated
                if outcome.done:
                    stop_reason = "episode_ended"
                    break
                if outcome.stopped:
                    stop_reason = "stopped"
                    stop_detail = outcome.stop_detail
                    break
        except (ToolRefusedError, ToolPreExecutionError) as exc:
            if steps_executed > 0:
                raise RuntimeError(
                    f"Action model failed after {steps_executed} executed step(s): {exc}"
                ) from exc
            raise

    return ActionModelRunResult(
        chunks_executed=chunks_executed,
        steps_executed=steps_executed,
        terminated=terminated,
        truncated=truncated,
        stop_reason=stop_reason,
        stop_detail=stop_detail,
    )


def _alias_collides_with_max_chunks(
    alias: str | AliasPath | AliasChoices | None,
) -> bool:
    if isinstance(alias, str):
        return alias == "max_chunks"
    if isinstance(alias, AliasPath):
        return bool(alias.path) and alias.path[0] == "max_chunks"
    if isinstance(alias, AliasChoices):
        return any(_alias_collides_with_max_chunks(c) for c in alias.choices)
    return False


def _validate_extra_args(extra_args: type[BaseModel]) -> None:
    if not (isinstance(extra_args, type) and issubclass(extra_args, BaseModel)):
        raise TypeError(f"extra_args must be a BaseModel subclass, got {extra_args!r}")
    if (
        "max_chunks" in extra_args.model_fields
        or "max_chunks" in extra_args.model_computed_fields
        or any(
            _alias_collides_with_max_chunks(fi.alias)
            or _alias_collides_with_max_chunks(fi.validation_alias)
            for fi in extra_args.model_fields.values()
        )
    ):
        raise ValueError("extra_args must not define or alias 'max_chunks'")
    if extra_args.model_config.get("extra") == "allow":
        raise ValueError("extra_args must not configure extra='allow'")
    jse = extra_args.model_config.get("json_schema_extra")
    if callable(jse):
        raise ValueError("extra_args must not use a callable json_schema_extra")
    if isinstance(jse, Mapping):
        reserved = {
            "additionalProperties",
            "properties",
            "required",
            "type",
        } & jse.keys()
        if reserved:
            raise ValueError(
                f"extra_args json_schema_extra must not override {sorted(reserved)}"
            )


def resolve_predict_is_stateless(model: Any) -> bool:
    """Resolve whether ``model.predict`` is stateless before any step executes."""
    if isinstance(model, _StatelessAwareClient):
        raw = model.is_stateless
        if not isinstance(raw, bool):
            raise ValueError(f"model.is_stateless must be a bool, got {raw!r}")
        return raw
    return False


class ActionModelProvider(BaseToolProvider):
    """Expose a bounded action-model tool over a driver and model client."""

    def __init__(
        self,
        *,
        driver: ActionModelDriver,
        model: ActionModelClient,
        tool_name: str,
        check_cancelled: Callable[[], None] = _noop_cancel,
        namespace: str = "robot.action_model",
        description: str = (
            "Execute bounded action-model chunks, then inspect the observed state.\n\n"
            "Returns ``tool_result`` with ``chunks_executed``, ``steps_executed``, "
            "``terminated``, ``truncated``, and ``stop_reason``."
        ),
        max_chunks_default: int = 1,
        max_chunks_cap: int = 20,
        extra_args: type[BaseModel] | None = None,
        prepare_input: Callable[[ActionModelDriver, Mapping[str, Any]], Any]
        | None = None,
        decode_actions: Callable[[Any], Sequence[Any] | np.ndarray] | None = None,
        chunk_context: Callable[[Any], AbstractContextManager[Any]] | None = None,
        call_scope: Callable[[Mapping[str, Any]], AbstractContextManager[Any]]
        | None = None,
        format_result: Callable[[ActionModelRunResult], Mapping[str, Any]]
        | None = None,
        preserve_result: bool = True,
    ) -> None:
        """Configure a bounded action-model tool provider.

        Args:
            driver: Robot or simulator driver satisfying :class:`ActionModelDriver`.
            model: Action-model client satisfying :class:`ActionModelClient`.
            tool_name: Exposed tool name (non-empty string).
            check_cancelled: Optional hook called between rollout phases to abort early.
            namespace: Provider namespace for tool registration.
            description: Tool description exposed to the agent.
            max_chunks_default: Default ``max_chunks`` value (``>= 1``).
            max_chunks_cap: Maximum allowed ``max_chunks`` value (``>= max_chunks_default``).
            extra_args: Optional Pydantic model defining additional tool arguments;
                requires ``prepare_input``.
            prepare_input: Optional callback producing model inputs from
                ``(driver, extra_params)`` without ``max_chunks``.
            decode_actions: Optional decoder converting a prediction into an action
                sequence or 1D+ ndarray.
            chunk_context: Optional per-chunk context manager factory invoked with
                the prepared model input inside :func:`run_action_model`.
            call_scope: Optional per-call context manager factory invoked after
                ``max_chunks`` validation with ``{"max_chunks": max_chunks, **extra_params}``,
                wrapping both :func:`run_action_model` and ``format_result``.
                ``ToolRefusedError`` and ``ToolPreExecutionError`` raised by
                ``format_result`` or ``call_scope.__exit__`` after any step has
                executed are wrapped into ``RuntimeError``.
            format_result: Optional formatter turning :class:`ActionModelRunResult`
                into a mapping payload.
            preserve_result: Whether tool results set ``preserve_result=True``.
        """
        if not isinstance(driver, ActionModelDriver):
            raise TypeError(
                f"driver must satisfy ActionModelDriver, got {type(driver).__name__}"
            )
        if not isinstance(model, ActionModelClient):
            raise TypeError(
                f"model must satisfy ActionModelClient, got {type(model).__name__}"
            )
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError(f"namespace must be a non-empty string, got {namespace!r}")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(f"tool_name must be a non-empty string, got {tool_name!r}")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"description must be a non-empty string, got {description!r}"
            )
        _require_pos_int(max_chunks_cap, "max_chunks_cap")
        _require_pos_int(max_chunks_default, "max_chunks_default")
        if max_chunks_default > max_chunks_cap:
            raise ValueError(
                f"max_chunks_default must be in [1, {max_chunks_cap}], "
                f"got {max_chunks_default!r}"
            )
        if extra_args is not None:
            _validate_extra_args(extra_args)
            if prepare_input is None:
                raise ValueError(
                    f"extra_args={extra_args.__name__} requires prepare_input, got None"
                )

        if not isinstance(preserve_result, bool):
            raise ValueError(f"preserve_result must be a bool, got {preserve_result!r}")

        super().__init__(namespace.strip())
        self._driver = driver
        self._model = model
        self._check_cancelled = check_cancelled
        self._tool_name = tool_name.strip()
        self._description = description.strip()
        self._max_chunks_default = max_chunks_default
        self._max_chunks_cap = max_chunks_cap
        self._extra_args = extra_args
        self._prepare_input = prepare_input
        self._decode_actions = decode_actions
        self._chunk_context = chunk_context
        self._call_scope = call_scope
        self._format_result = format_result
        self._preserve_result = preserve_result
        self._predict_is_stateless = resolve_predict_is_stateless(model)

    def tools(self) -> tuple[Tool, ...]:
        """Return the configured bounded action-model tool."""
        max_chunks_type = Annotated[
            int,
            Field(
                strict=True,
                ge=1,
                le=self._max_chunks_cap,
                alias="max_chunks",
                alias_priority=2,
                description=(
                    "Maximum number of action-model chunks to predict and execute "
                    f"(default {self._max_chunks_default}, max {self._max_chunks_cap})."
                ),
                json_schema_extra={"default": self._max_chunks_default},
            ),
        ]
        if self._extra_args is not None:
            merged_config = ConfigDict(
                **{
                    **dict(self._extra_args.model_config),
                    "extra": "forbid",
                    "allow_inf_nan": False,
                }
            )
            # Pydantic v2 forbids passing both __base__ and __config__ to create_model.
            strict_base = type(
                f"{self._extra_args.__name__}_StrictBase",
                (self._extra_args,),
                {"model_config": merged_config},
            )
            args_model = create_model(
                f"{self._tool_name}_args",
                __base__=strict_base,
                max_chunks=(max_chunks_type, self._max_chunks_default),
            )
        else:
            args_model = create_model(
                f"{self._tool_name}_args",
                __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
                max_chunks=(max_chunks_type, self._max_chunks_default),
            )

        return (
            Tool(
                spec=ToolSpec.from_args_schema(
                    name=self._tool_name,
                    description=self._description,
                    args_schema=args_model,
                    preserve_result=self._preserve_result,
                    requires_action_model=True,
                ),
                handler=self._dispatch,
            ),
        )

    def _dispatch(self, **kwargs: Any) -> ToolResult:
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
        extra_params = dict(kwargs)
        scope_params = {"max_chunks": max_chunks, **extra_params}
        prepare_fn = (
            (
                lambda: self._prepare_input(
                    self._driver, copy.deepcopy(extra_params) if extra_params else {}
                )
            )
            if self._prepare_input is not None
            else self._driver.get_policy_observation
        )
        scope_cm = (
            self._call_scope(scope_params)
            if self._call_scope is not None
            else nullcontext()
        )
        steps_executed = 0
        try:
            with scope_cm:
                result = run_action_model(
                    prepare_input=prepare_fn,
                    predict=self._model.predict,
                    execute_actions=self._driver.execute_action_chunk,
                    max_chunks=max_chunks,
                    decode_actions=self._decode_actions,
                    episode_state=self._driver.episode_state,
                    check_cancelled=self._check_cancelled,
                    chunk_context=self._chunk_context,
                    predict_is_stateless=self._predict_is_stateless,
                )
                steps_executed = result.steps_executed
                formatter = self._format_result or _default_format_result
                payload = formatter(result)
                if not isinstance(payload, Mapping):
                    raise TypeError(
                        f"format_result must return a mapping, got {type(payload).__name__}"
                    )
        except (ToolRefusedError, ToolPreExecutionError) as exc:
            if steps_executed > 0:
                raise RuntimeError(
                    f"Action model failed after {steps_executed} executed step(s): {exc}"
                ) from exc
            raise
        return ToolResult(data=dict(payload))

    def close(self) -> None:
        """No-op: borrowed driver and model lifecycle is owned by the caller."""
