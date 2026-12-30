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

"""Unified action-model rollout primitive, prompt hooks, and :class:`ActionModelProvider`."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, StringConstraints, create_model

from rpent.tools.base import Tool, ToolResult, _ToolJsonSchema, tool
from rpent.tools.execution import ToolCancelled
from rpent.tools.protocol import BaseToolProvider

logger = logging.getLogger(__name__)

CheckCancelled = Callable[[], None]
PromptToolHook = Callable[[Tool], Tool]
ResultFormatter = Callable[["ActionModelRunResult"], Mapping[str, Any]]
ActionModelStopReason = Literal["completed", "episode_ended", "empty_chunk", "error"]

TOOLKIT_RESERVED_KEYS: frozenset[str] = frozenset(
    {
        "_finish",
        "action_contract",
        "code",
        "error",
        "exception",
        "interrupted",
        "state_capture_error",
        "timed_out",
        "tool_result",
        "traceback",
    }
)

__all__ = [
    "TOOLKIT_RESERVED_KEYS",
    "ActionModelProvider",
    "ActionModelRunResult",
    "ActionModelStopReason",
    "CheckCancelled",
    "ChunkOutcome",
    "PromptToolHook",
    "ResultFormatter",
    "default_format_result",
    "no_prompt",
    "optional_prompt",
    "required_prompt",
    "run_action_model",
    "step_actions_with_cancel",
]


def _noop_cancel() -> None:
    """Default no-op cancellation hook."""


@dataclass(frozen=True)
class ChunkOutcome:
    """Objective result of executing one predicted action chunk on the robot/sim."""

    steps_executed: int
    terminated: bool = False
    truncated: bool = False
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
    stop_reason: ActionModelStopReason
    chunk_details: tuple[Mapping[str, Any], ...] = ()
    model_id: str | None = None
    prompt_used: str | None = None
    error: str | None = None


def default_format_result(result: ActionModelRunResult) -> dict[str, Any]:
    """Format an :class:`ActionModelRunResult` into a lean, canonical tool payload."""
    data: dict[str, Any] = {
        "chunks_executed": result.chunks_executed,
        "steps_executed": result.steps_executed,
        "terminated": result.terminated,
        "truncated": result.truncated,
        "stop_reason": result.stop_reason,
    }
    if result.model_id is not None:
        data["model_id"] = result.model_id
    if result.prompt_used is not None:
        data["prompt_used"] = result.prompt_used
    if any(result.chunk_details):
        data["chunk_details"] = [dict(item) for item in result.chunk_details]
    return data


def step_actions_with_cancel(
    actions: Iterable[Any],
    *,
    step_action: Callable[[Any], Any],
    check_cancelled: CheckCancelled = _noop_cancel,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    is_done: Callable[[], bool] | None = None,
) -> ChunkOutcome:
    """Execute single-step actions sequentially, checking cancellation before every step."""
    terminated = bool(is_terminated()) if is_terminated is not None else False
    truncated = bool(is_truncated()) if is_truncated is not None else False
    if terminated or truncated or (is_done is not None and is_done()):
        return ChunkOutcome(
            steps_executed=0,
            terminated=terminated,
            truncated=truncated,
        )

    steps = 0
    for action in actions:
        check_cancelled()
        step_action(action)
        steps += 1
        terminated = bool(is_terminated()) if is_terminated is not None else False
        truncated = bool(is_truncated()) if is_truncated is not None else False
        if terminated or truncated or (is_done is not None and is_done()):
            break
    return ChunkOutcome(
        steps_executed=steps,
        terminated=terminated,
        truncated=truncated,
    )


def run_action_model(
    *,
    predict: Callable[[Any], Any],
    prepare_input: Callable[[str | None], Any],
    execute_actions: Callable[[Any, CheckCancelled], ChunkOutcome],
    decode_actions: Callable[[Any, Any], Any] | None = None,
    is_terminated: Callable[[], bool] | None = None,
    is_truncated: Callable[[], bool] | None = None,
    is_episode_over: Callable[[], bool] | None = None,
    check_cancelled: CheckCancelled = _noop_cancel,
    max_chunks: int = 1,
    prompt: str | None = None,
    model_id: str | None = None,
    predict_is_stateless: bool = False,
) -> ActionModelRunResult:
    """Run a bounded closed-loop rollout over an action model (WAM/VLA) and robot/sim.

    Per-chunk execution order is strictly:
    1. ``check_cancelled()``
    2. ``prepare_input(prompt)`` (refreshes observation & builds model input)
    3. Episode-end check (``is_terminated`` / ``is_truncated`` / ``is_episode_over``)
    4. ``check_cancelled()``
    5. ``predict(model_input)`` and optional ``decode_actions(prediction, model_input)``
    6. ``check_cancelled()``
    7. ``execute_actions(actions, check_cancelled) -> ChunkOutcome``

    ``ToolCancelled`` always propagates. When ``predict_is_stateless=True`` and
    prediction/decoding fails before any chunk or step has executed, the error
    is logged with traceback and returned with ``stop_reason="error"`` so the
    caller can surface ``execution_uncertain=False``. Stateful models
    (``predict_is_stateless=False``, the conservative default) and failures
    after any chunk executes propagate so the runtime marks execution uncertain.
    If ``execute_actions`` executes zero steps while the episode is still active,
    the loop stops immediately with ``stop_reason="empty_chunk"`` rather than
    spinning for ``max_chunks`` iterations.
    """
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError(f"max_chunks must be a positive int, got {max_chunks!r}")
    if prompt is not None and not isinstance(prompt, str):
        raise ValueError(f"prompt must be a str or None, got {type(prompt).__name__}")
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError(
            f"model_id must be a non-empty string or None, got {model_id!r}"
        )

    def _read_episode_ended() -> tuple[bool, bool, bool]:
        term = bool(is_terminated()) if is_terminated is not None else False
        trunc = bool(is_truncated()) if is_truncated is not None else False
        done = (
            term
            or trunc
            or (bool(is_episode_over()) if is_episode_over is not None else False)
        )
        return done, term, trunc

    chunks_executed = 0
    steps_executed = 0
    terminated = False
    truncated = False
    stop_reason: ActionModelStopReason = "completed"
    chunk_details: list[Mapping[str, Any]] = []

    for _ in range(max_chunks):
        check_cancelled()
        model_input = prepare_input(prompt)
        done, term, trunc = _read_episode_ended()
        if done:
            terminated = terminated or term
            truncated = truncated or trunc
            stop_reason = "episode_ended"
            break

        check_cancelled()
        try:
            prediction = predict(model_input)
            actions = (
                decode_actions(prediction, model_input)
                if decode_actions is not None
                else prediction
            )
        except ToolCancelled:
            raise
        except Exception as exc:
            if predict_is_stateless and chunks_executed == 0 and steps_executed == 0:
                logger.exception(
                    "Stateless action-model prediction failed before any step"
                )
                return ActionModelRunResult(
                    chunks_executed=0,
                    steps_executed=0,
                    terminated=False,
                    truncated=False,
                    stop_reason="error",
                    chunk_details=(),
                    model_id=model_id,
                    prompt_used=prompt,
                    error=str(exc) or type(exc).__name__,
                )
            raise

        check_cancelled()
        outcome = execute_actions(actions, check_cancelled)
        if not isinstance(outcome, ChunkOutcome):
            raise TypeError(
                f"execute_actions must return ChunkOutcome, got {type(outcome).__name__}"
            )
        chunks_executed += 1
        steps_executed += outcome.steps_executed
        done, term, trunc = _read_episode_ended()
        terminated = terminated or outcome.terminated or term
        truncated = truncated or outcome.truncated or trunc
        chunk_details.append(outcome.details)

        if terminated or truncated or done:
            stop_reason = "episode_ended"
            break
        if outcome.steps_executed == 0:
            stop_reason = "empty_chunk"
            break

    return ActionModelRunResult(
        chunks_executed=chunks_executed,
        steps_executed=steps_executed,
        terminated=terminated,
        truncated=truncated,
        stop_reason=stop_reason,
        chunk_details=tuple(chunk_details),
        model_id=model_id,
        prompt_used=prompt,
        error=None,
    )


def _rebuild_tool_args_schema(
    decl: Tool,
    *,
    suffix: str,
    field_overrides: Mapping[str, tuple[Any, Any]] | None = None,
    drop_fields: Iterable[str] = (),
    transform_args: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> Tool:
    """Rebuild a tool's Pydantic ``args_schema`` and JSON ``input_schema`` cleanly."""
    if decl.args_schema is None:
        raise ValueError(
            f"Tool {decl.name!r} does not have a Pydantic args_schema to transform"
        )
    dropped = set(drop_fields)
    overrides = dict(field_overrides) if field_overrides is not None else {}
    fields: dict[str, Any] = {}
    for fname, finfo in decl.args_schema.model_fields.items():
        if fname in dropped:
            continue
        if fname in overrides:
            fields[fname] = overrides[fname]
            continue
        ann = finfo.annotation
        meta = list(finfo.metadata)
        if finfo.description is not None:
            meta.append(Field(description=finfo.description))
        if meta:
            ann = Annotated[(ann, *meta)]  # type: ignore[valid-type]
        default_val = ... if finfo.is_required() else finfo.default
        fields[fname] = (ann, default_val)
    for fname, spec in overrides.items():
        if fname not in fields and fname not in dropped:
            fields[fname] = spec

    rebuilt_model = create_model(
        f"{decl.name}{suffix}",
        __module__=decl.args_schema.__module__,
        __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
        **fields,
    )
    rebuilt_schema = rebuilt_model.model_json_schema(schema_generator=_ToolJsonSchema)
    return decl.wrap(
        input_schema=rebuilt_schema,
        args_schema=rebuilt_model,
        transform_args=transform_args,
    )


def no_prompt(decl: Tool) -> Tool:
    """Prompt hook: strip ``prompt`` from the tool schema so callers cannot pass it."""
    return _rebuild_tool_args_schema(
        decl,
        suffix="NoPromptParameters",
        drop_fields=("prompt",),
    )


def optional_prompt(
    *,
    description: str = (
        "Optional natural-language subtask prompt; omit to use the default task instruction."
    ),
    default_prompt: str | None = None,
    min_length: int = 1,
    max_length: int | None = None,
) -> PromptToolHook:
    """Build a prompt hook exposing an optional non-empty ``prompt`` parameter."""
    if type(min_length) is not int or min_length < 1:
        raise ValueError(f"min_length must be a positive int, got {min_length!r}")
    if max_length is not None and (
        type(max_length) is not int or max_length < min_length
    ):
        raise ValueError(
            f"max_length must be an int >= min_length ({min_length}), got {max_length!r}"
        )
    resolved_default: str | None = None
    if default_prompt is not None:
        if not isinstance(default_prompt, str) or not default_prompt.strip():
            raise ValueError(
                f"default_prompt must be a non-empty string or None, got {default_prompt!r}"
            )
        resolved_default = default_prompt.strip()
        if len(resolved_default) < min_length:
            raise ValueError(
                f"default_prompt length {len(resolved_default)} is less than min_length={min_length}"
            )
        if max_length is not None and len(resolved_default) > max_length:
            raise ValueError(
                f"default_prompt length {len(resolved_default)} exceeds max_length={max_length}"
            )

    str_constraints = StringConstraints(
        strip_whitespace=True,
        min_length=min_length,
        max_length=max_length,
    )
    prompt_type = Annotated[
        Annotated[str, str_constraints] | None,
        Field(description=description),
    ]

    def _apply(decl: Tool) -> Tool:
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        if resolved_default is not None:

            def _fill_default(kwargs: dict[str, Any]) -> dict[str, Any]:
                if kwargs.get("prompt") is None:
                    return {**kwargs, "prompt": resolved_default}
                return kwargs

            transform = _fill_default
        return _rebuild_tool_args_schema(
            decl,
            suffix="OptionalPromptParameters",
            field_overrides={"prompt": (prompt_type, None)},
            transform_args=transform,
        )

    return _apply


def required_prompt(
    *,
    description: str = "Required natural-language instruction for the action model.",
    min_length: int = 1,
    max_length: int | None = None,
) -> PromptToolHook:
    """Build a prompt hook requiring a non-empty ``prompt`` parameter."""
    if type(min_length) is not int or min_length < 1:
        raise ValueError(f"min_length must be a positive int, got {min_length!r}")
    if max_length is not None and (
        type(max_length) is not int or max_length < min_length
    ):
        raise ValueError(
            f"max_length must be an int >= min_length ({min_length}), got {max_length!r}"
        )

    str_constraints = StringConstraints(
        strip_whitespace=True,
        min_length=min_length,
        max_length=max_length,
    )
    prompt_type = Annotated[
        str,
        str_constraints,
        Field(description=description),
    ]

    def _apply(decl: Tool) -> Tool:
        return _rebuild_tool_args_schema(
            decl,
            suffix="RequiredPromptParameters",
            field_overrides={"prompt": (prompt_type, ...)},
        )

    return _apply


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
        execute_actions: Callable[[Any, CheckCancelled], ChunkOutcome],
        decode_actions: Callable[[Any, Any], Any] | None = None,
        is_terminated: Callable[[], bool] | None = None,
        is_truncated: Callable[[], bool] | None = None,
        is_episode_over: Callable[[], bool] | None = None,
        check_cancelled: CheckCancelled = _noop_cancel,
        namespace: str = "robot.action_model",
        tool_name: str = "act",
        description: str | None = None,
        max_chunks_default: int = 1,
        max_chunks_cap: int = 20,
        model_id: str | None = None,
        predict_is_stateless: bool = False,
        prompt_tool_hook: PromptToolHook = no_prompt,
        format_result: ResultFormatter | None = None,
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
        if is_episode_over is not None and not callable(is_episode_over):
            raise TypeError("is_episode_over must be callable or None")
        if not callable(check_cancelled):
            raise TypeError("check_cancelled must be callable")
        if not callable(prompt_tool_hook):
            raise TypeError("prompt_tool_hook must be callable")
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
        if model_id is not None and (
            not isinstance(model_id, str) or not model_id.strip()
        ):
            raise ValueError(
                f"model_id must be a non-empty string or None, got {model_id!r}"
            )

        self._predict = predict
        self._prepare_input = prepare_input
        self._execute_actions = execute_actions
        self._decode_actions = decode_actions
        self._is_terminated = is_terminated
        self._is_truncated = is_truncated
        self._is_episode_over = is_episode_over
        self._check_cancelled = check_cancelled
        self._tool_name = tool_name.strip()
        self._description = description.strip() if description is not None else None
        self._max_chunks_default = max_chunks_default
        self._max_chunks_cap = max_chunks_cap
        self._model_id = model_id.strip() if model_id is not None else None
        self._predict_is_stateless = bool(predict_is_stateless)
        self._prompt_tool_hook = prompt_tool_hook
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
        return _rebuild_tool_args_schema(
            decl,
            suffix="BoundedParameters",
            field_overrides={"max_chunks": (max_chunks_type, default_chunks)},
        )

    def tools(self) -> Sequence[Tool]:
        """Return the configured action-model tool with bounds and prompt hook applied."""
        decl: Tool = self.act
        decl = decl.wrap(name=self._tool_name, description=self._description)
        decl = self._with_chunk_bounds(decl)
        hooked = self._prompt_tool_hook(decl)
        if not isinstance(hooked, Tool):
            raise TypeError(
                f"prompt_tool_hook must return a Tool, got {type(hooked).__name__}"
            )
        return (hooked,)

    def _format_run_result(self, result: ActionModelRunResult) -> ToolResult:
        if result.stop_reason == "error":
            error_payload: dict[str, Any] = {
                "error": result.error or "action model prediction failed",
                "code": "action_model_predict_failed",
                "chunks_executed": result.chunks_executed,
                "steps_executed": result.steps_executed,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "stop_reason": result.stop_reason,
            }
            if result.model_id is not None:
                error_payload["model_id"] = result.model_id
            if result.prompt_used is not None:
                error_payload["prompt_used"] = result.prompt_used
            return ToolResult(data=error_payload, execution_uncertain=False)

        if self._format_result is None:
            return ToolResult(data=default_format_result(result))

        try:
            raw = self._format_result(result)
            if not isinstance(raw, Mapping):
                raise TypeError(
                    f"format_result must return a mapping, got {type(raw).__name__}"
                )
            formatted = dict(raw)
            collisions = sorted(TOOLKIT_RESERVED_KEYS.intersection(formatted))
            if collisions:
                raise ValueError(
                    f"format_result returned reserved Toolkit key(s): {collisions}"
                )
        except Exception as exc:
            logger.exception("ActionModelProvider %r format_result failed", self.name)
            format_error_payload: dict[str, Any] = {
                "error": f"format_result failed: {exc}",
                "code": "result_format_failed",
                "chunks_executed": result.chunks_executed,
                "steps_executed": result.steps_executed,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "stop_reason": result.stop_reason,
            }
            if result.model_id is not None:
                format_error_payload["model_id"] = result.model_id
            if result.prompt_used is not None:
                format_error_payload["prompt_used"] = result.prompt_used
            return ToolResult(data=format_error_payload, execution_uncertain=False)
        return ToolResult(data=formatted)

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        requires_action_model=True,
        uncertain_on_error=True,
    )
    def act(
        self,
        max_chunks: Annotated[int, Field(ge=1, le=20)] = 1,
        prompt: str | None = None,
    ) -> ToolResult:
        """Execute bounded action-model chunks, then inspect the observed state.

        Returns ``tool_result`` with ``chunks_executed``, ``steps_executed``,
        ``terminated``, ``truncated``, and ``stop_reason``. Note that
        ``prompt_tool_hook`` transforms the tool schema exposed via
        :meth:`tools` and :class:`~rpent.tools.Toolkit`; direct Python calls
        to this method bypass hook-level argument validation.

        Args:
            max_chunks: Maximum number of action-model chunks to predict and execute (default 1, max 20).
            prompt: Optional natural-language prompt for the action model.
        """
        resolved_chunks = self._resolve_max_chunks(max_chunks)
        result = run_action_model(
            predict=self._predict,
            prepare_input=self._prepare_input,
            execute_actions=self._execute_actions,
            decode_actions=self._decode_actions,
            is_terminated=self._is_terminated,
            is_truncated=self._is_truncated,
            is_episode_over=self._is_episode_over,
            check_cancelled=self._check_cancelled,
            max_chunks=resolved_chunks,
            prompt=prompt,
            model_id=self._model_id,
            predict_is_stateless=self._predict_is_stateless,
        )
        return self._format_run_result(result)
