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

"""Validate a complete batch of model tool calls before rollout execution."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from jsonschema import Draft202012Validator

DEFAULT_MAX_PARALLEL_READ_CALLS = 1


class ToolGuard(Protocol):
    """Stateful tool-domain validation hook for :class:`RolloutPlanner`."""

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


def _argument_hint(name: str, schema: Mapping[str, Any]) -> str:
    if schema.get("properties") == {} and schema.get("additionalProperties") is False:
        return f"Call {name} alone with empty arguments ({{}})."
    return "Follow the declared required fields and value ranges."


def _format_validation_error(exc: ValueError | TypeError) -> str:
    if "rpent.tools.base" in sys.modules:
        from rpent.tools.base import ToolValidationError

        if isinstance(exc, ToolValidationError) and exc.errors:
            first = exc.errors[0]
            msg = str(first.get("msg") or exc).removeprefix("Value error, ")
            loc = ".".join(str(part) for part in first.get("loc") or ())
            return f"{loc}: {msg}" if loc else msg
    return str(exc)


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
    """Return ``(error_kind, feedback, validated_args)`` for one model turn."""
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
                f"Invalid tool arguments: {_format_validation_error(exc)}. {hint} "
                "No tool executed.",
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
