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


"""Validate a complete model turn before any tool reaches the simulator."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator

READONLY_MEASUREMENT_TOOLS: frozenset[str] = frozenset({"segment", "back_project"})


def rejected_response(finish_reason: str | None) -> str | None:
    """Stop before executing any calls from a partial or filtered response."""
    if finish_reason == "length":
        return "response_truncated"
    if finish_reason in ("content_filter", "error"):
        return finish_reason
    return None


def validate_relations(arguments: dict[str, Any]) -> None:
    """Validate cross-field box/z-range invariants not expressible in JSON Schema."""
    box = arguments.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [row_min, col_min, row_max, col_max]")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("box must have row_min < row_max and col_min < col_max")
    z_key = "z_range_cm" if "z_range_cm" in arguments else "z_range_m"
    z = arguments.get(z_key)
    if z is not None:
        if not isinstance(z, list) or len(z) != 2:
            raise ValueError(f"{z_key} must have 2 elements [low, high]")
        if z[0] > z[1]:
            raise ValueError(f"{z_key} must be [low,high] with low <= high")


def _argument_hint(name: str, schema: Mapping[str, Any]) -> str:
    if name == "execute_actions":
        limit = schema.get("properties", {}).get("actions", {}).get("maxItems")
        size = f"1..{limit}" if limit else "one or more"
        return (
            f"Supply {size} actions using only the declared action fields and cameras."
        )
    return {
        "segment": "Supply exactly one non-empty prompt or point [row,col].",
        "back_project": "Supply exactly one pixel, box or mask_id from a displayed view.",
        "submit_painting": "Call submit_painting alone with empty arguments ({}).",
    }.get(name, "Follow the declared required fields and value ranges.")


_TOOL_SYNTAX_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)


def classify_empty_tool_calls(
    raw_text: str, parse_diag: str | None = None
) -> tuple[str, str]:
    """Return the stop reason and, for offline repair only, the original feedback."""
    if parse_diag == "missing_think_end":
        return (
            "tool_syntax_malformed",
            "Malformed response (missing_think_end): close your reasoning with </think> and emit valid <tool_call><function=...>...</function></tool_call> blocks.",
        )
    body = raw_text.split("</think>", 1)[-1]
    if not parse_diag:
        if not any(marker in body for marker in _TOOL_SYNTAX_MARKERS):
            return (
                "plain_text_early_exit",
                "The episode has not ended natively. Do not reply with plain text; call an appropriate tool to continue or verify.",
            )
        if "<tool_call>" not in body and "</tool_call>" not in body:
            parse_diag = (
                "malformed_function_tag"
                if "<function=" in body or "</function>" in body
                else "malformed_parameter_tag"
            )
        elif (
            "<function=" in body
            and "</function>" not in body
            and "</tool_call>" in body
        ):
            parse_diag = "malformed_function_tag"
        elif (
            "<parameter=" in body
            and "</parameter>" not in body
            and "</function>" in body
        ):
            parse_diag = "malformed_parameter_tag"
        else:
            parse_diag = "unclosed_tool_call"
    return (
        "tool_syntax_malformed",
        f"Malformed tool call syntax ({parse_diag}). Emit valid <tool_call><function=...>...</function></tool_call> blocks.",
    )


def validate_schema(name: str, contract: Draft202012Validator, arguments: Any) -> None:
    """Report the same first failing path to the agent and the native tool."""
    error = next(contract.iter_errors(arguments), None)
    if error is not None:
        path = ".".join(str(key) for key in error.absolute_path)
        raise ValueError(f"{path or name}: {error.message}")


def validate_tool_calls_batch(
    calls: Sequence[dict[str, Any]],
    validators: Mapping[str, Draft202012Validator],
    *,
    max_parallel_read_calls: int = 8,
    seen_views: set[tuple[int, str]] | None = None,
    known_mask_ids: Mapping[str, tuple[int, str]] | None = None,
    latest_step: int = 0,
    default_camera: str | None = None,
) -> tuple[str | None, str | None, list[dict[str, Any]] | None]:
    """Atomically validate 1..K tool calls under the 3-tier parallel tool protocol.

    Returns ``(error_kind, error_message, validated_args_list)``. If any call in
    ``calls`` fails tier, schema, relational, ``seen_views``, or ``known_mask_ids``
    validation, the entire batch fails with ``validated_args_list = None`` without
    mutating any conversation state.
    """
    if not calls:
        return None, None, None
    if len(calls) > 1:
        if max_parallel_read_calls <= 1:
            return (
                "tool_parallel_violation",
                "Use one tool call per response. No tool executed.",
                None,
            )
        names = [str(call.get("name") or "") for call in calls]
        if not all(name in READONLY_MEASUREMENT_TOOLS for name in names):
            return (
                "tool_parallel_violation",
                "Only read-only measurement tools (segment and back_project) may be "
                "batched in one turn; call view_env, execute_actions, or termination "
                "tools alone. No tool executed.",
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
    for call in calls:
        name = str(call.get("name") or "")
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
            validate_relations(arguments)
        except (AssertionError, ValueError, TypeError, IndexError) as exc:
            hint = _argument_hint(name, validators[name].schema)
            return (
                "tool_arguments",
                f"Invalid tool arguments: {exc}. {hint} No tool executed.",
                None,
            )

        if name in READONLY_MEASUREMENT_TOOLS:
            step, camera = arguments.get("step"), arguments.get("camera")
            mid = arguments.get("mask_id") if name == "back_project" else None
            if mid is not None and known_mask_ids is not None:
                if mid not in known_mask_ids:
                    return (
                        "tool_unknown_mask_id",
                        f"Unknown mask_id {mid!r}. Only reference a mask_id returned "
                        "by segment in an earlier turn (never guess a mask_id in the same turn). "
                        "No tool executed.",
                        None,
                    )
                bound_step, bound_cam = known_mask_ids[mid]
                for field, actual, expected in (
                    ("camera", camera, bound_cam),
                    ("step", step, bound_step),
                ):
                    if actual is not None and actual != expected:
                        return (
                            "tool_arguments",
                            f"Invalid tool arguments: mask_id {mid!r} belongs to {field} "
                            f"{expected!r}, got {actual!r}. No tool executed.",
                            None,
                        )
            elif mid is None and seen_views is not None:
                step = latest_step if step is None else step
                camera = default_camera if camera is None else camera
                # A text query may ask for a new camera at the latest step.
                latest_text_only = (
                    name == "segment"
                    and arguments.get("prompt") is not None
                    and arguments.get("point") is None
                    and step == latest_step
                )
                if (
                    not latest_text_only
                    and camera is not None
                    and (step, camera) not in seen_views
                ):
                    return (
                        "tool_unseen_view",
                        f"View (step={step}, camera={camera!r}) has not been "
                        "displayed yet. Request it with view_env or execute_actions(..., observe=...) "
                        "before measuring. No tool executed.",
                        None,
                    )

        validated_list.append(arguments)
    return None, None, validated_list
