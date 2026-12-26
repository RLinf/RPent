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

"""Batch tool-call validation, tool guards, and structured episode-status inspection."""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from jsonschema import Draft202012Validator

if TYPE_CHECKING:
    from rpent.tools.base import ToolResult

DEFAULT_MAX_PARALLEL_READ_CALLS = 1


class ToolGuard(Protocol):
    """Stateful tool-domain validation hook for batched tool execution."""

    def on_opening(
        self,
        initial_observation_text: str,
        initial_image_cameras: Sequence[str],
        validators: Mapping[str, Draft202012Validator],
        readonly_tools: tuple[str, ...],
        *,
        max_parallel_read_calls: int,
    ) -> None: ...

    def validate_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        is_readonly: bool,
        batch_size: int,
    ) -> tuple[str, str] | None: ...

    def on_tool_result(
        self, tool_name: str, text: str, *, is_readonly: bool
    ) -> None: ...


@dataclass(frozen=True)
class EpisodeFault:
    """Infrastructure or external-service fault derived from episode state."""

    reason: str
    detail: str
    discard_scene: bool


@dataclass(frozen=True)
class EpisodeOutcome:
    """Structured terminal or fault classification from toolkit status and results."""

    stop_reason: str | None = None
    verdict: dict[str, Any] | None = None
    fault: EpisodeFault | None = None


def _argument_hint(name: str, schema: Mapping[str, Any]) -> str:
    if schema.get("properties") == {} and schema.get("additionalProperties") is False:
        return f"Call {name} alone with empty arguments ({{}})."
    return "Follow the declared required fields and value ranges."


def validate_schema(name: str, contract: Draft202012Validator, arguments: Any) -> None:
    """Report the same first failing path to the planner and the native tool."""
    error = next(contract.iter_errors(arguments), None)
    if error is not None:
        path = ".".join(str(key) for key in error.absolute_path)
        raise ValueError(f"{path or name}: {error.message}")


def validate_tool_calls_batch(
    calls: Sequence[dict[str, Any]],
    validators: Mapping[str, Draft202012Validator],
    *,
    readonly_tools: Sequence[str] = (),
    argument_hints: Mapping[str, str] | None = None,
    max_parallel_read_calls: int = DEFAULT_MAX_PARALLEL_READ_CALLS,
    tool_guard: ToolGuard | None = None,
    strict_validators: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
) -> tuple[str | None, str | None, list[dict[str, Any]] | None]:
    """Validate a complete batch of model tool calls before execution.

    Returns ``(error_kind, feedback, validated_args)`` for one model turn.
    """
    if not calls:
        return None, None, None
    names = [str(call.get("name") or "") for call in calls]
    available = tuple(name for name in readonly_tools if name in validators)
    if len(calls) > 1:
        if max_parallel_read_calls <= 1 or not available:
            return (
                "tool_parallel_violation",
                "Use one tool call per response. No tool executed.",
                None,
            )
        if not all(name in available for name in names):
            return (
                "tool_parallel_violation",
                f"Only read-only tools ({' and '.join(available)}) may be "
                "batched in one turn; call other tools alone. No tool executed.",
                None,
            )
        if len(calls) > max_parallel_read_calls:
            return (
                "tool_parallel_violation",
                f"At most {max_parallel_read_calls} parallel read-only calls are "
                f"allowed per turn (got {len(calls)}). No tool executed.",
                None,
            )

    validated_list: list[dict[str, Any]] = []
    for name, call in zip(names, calls, strict=True):
        if not name or name not in validators:
            return "tool_name", f"Unknown tool name: {name}. No tool executed.", None
        raw_args = call.get("arguments")
        try:
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            # Reject NaN / Infinity which Python json.loads accepts by default.
            json.dumps(arguments, allow_nan=False)
            validate_schema(name, validators[name], arguments)
            if strict_validators is not None and name in strict_validators:
                strict_validators[name](arguments)
        except (ValueError, TypeError) as exc:
            hint = (argument_hints or {}).get(name) or _argument_hint(
                name, validators[name].schema
            )
            return (
                "tool_arguments",
                f"Invalid tool arguments: {exc}. {hint} No tool executed.",
                None,
            )

        if tool_guard is not None:
            guard_err = tool_guard.validate_call(
                name,
                arguments,
                is_readonly=name in available,
                batch_size=len(calls),
            )
            if guard_err is not None:
                return guard_err[0], guard_err[1], None

        validated_list.append(arguments)
    return None, None, validated_list


def inspect_episode_status(
    status: Mapping[str, Any] | None,
    results: Sequence[ToolResult] = (),
    *,
    init: bool = False,
) -> EpisodeOutcome:
    """Classify faults or native episode completion from status and tool results."""
    infra = status.get("infrastructure_error") if status else None
    if infra or any(r.execution_uncertain for r in results):
        uncertain = any(r.execution_uncertain for r in results) or bool(
            (infra or {}).get("execution_uncertain", True)
        )
        reason = "execution_state_unknown" if uncertain else "tool_infrastructure"
        if init:
            detail = "Simulator initialization failed."
        elif uncertain:
            detail = "Native action outcome unknown. Discard this episode."
        else:
            detail = "Simulator or perception failed. Discard this episode."
        return EpisodeOutcome(
            fault=EpisodeFault(reason=reason, detail=detail, discard_scene=True)
        )

    if status and status.get("service_errors"):
        return EpisodeOutcome(
            fault=EpisodeFault(
                reason="service_error",
                detail="External service failed.",
                discard_scene=False,
            )
        )

    if not status or not status.get("done"):
        return EpisodeOutcome()

    completion = status.get("completion") or {}
    if completion.get("status") == "error":
        return EpisodeOutcome(
            fault=EpisodeFault(
                reason="tool_infrastructure",
                detail=str(
                    completion.get("error") or "Simulator returned error status."
                ),
                discard_scene=True,
            )
        )
    if "reward" in completion:
        value = completion["reward"]
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
        ):
            return EpisodeOutcome(
                fault=EpisodeFault(
                    reason="tool_infrastructure",
                    detail="Non-finite terminal reward.",
                    discard_scene=True,
                )
            )

    solved = bool(status.get("success", False))
    truncated = bool(status.get("truncated", False))
    reason = (
        "success"
        if solved
        else ("environment_step_limit" if truncated else "terminated")
    )
    verdict = {
        **completion,
        "success": solved,
        "truncated": truncated,
        "progress_score": status.get("progress"),
    }
    return EpisodeOutcome(stop_reason=reason, verdict=verdict)


__all__ = [
    "DEFAULT_MAX_PARALLEL_READ_CALLS",
    "EpisodeFault",
    "EpisodeOutcome",
    "ToolGuard",
    "inspect_episode_status",
    "validate_schema",
    "validate_tool_calls_batch",
]
