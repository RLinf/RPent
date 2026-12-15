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


_TOOL_SYNTAX_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)


def classify_empty_tool_calls(text: str) -> str:
    """Separate malformed tool markup from a plain text exit."""
    if any(marker in text for marker in _TOOL_SYNTAX_MARKERS):
        return "tool_syntax_malformed"
    return "plain_text_early_exit"


def validate_tool_calls_batch(
    calls: Sequence[dict[str, Any]],
    validators: Mapping[str, Draft202012Validator],
    *,
    max_parallel_read_calls: int,
    seen_views: set[tuple[int, str]] | None,
    known_mask_ids: Mapping[str, tuple[int, str]] | None,
    latest_step: int,
    default_camera: str | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Validate every argument against the state at the start of this turn."""
    if len(calls) > 1 and (
        len(calls) > max_parallel_read_calls
        or any(call["name"] not in READONLY_MEASUREMENT_TOOLS for call in calls)
    ):
        return "tool_parallel_violation", []

    validated = []
    for call in calls:
        name = call["name"]
        if name not in validators:
            return "tool_name", []
        raw = call["arguments"]
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(args, dict) or not validators[name].is_valid(args):
                return "tool_arguments", []
            # The JSON decoder accepts non-finite values by default.
            json.dumps(args, allow_nan=False)
            validate_relations(args)
            if name in READONLY_MEASUREMENT_TOOLS:
                step = args.get("step")
                camera = args.get("camera")
                mask = args.get("mask_id") if name == "back_project" else None
                if mask is not None and known_mask_ids is not None:
                    if mask not in known_mask_ids:
                        return "tool_unknown_mask_id", []
                    bound_step, bound_camera = known_mask_ids[mask]
                    if (step is not None and int(step) != bound_step) or (
                        camera is not None and str(camera) != bound_camera
                    ):
                        return "tool_arguments", []
                elif mask is None and seen_views is not None:
                    step = latest_step if step is None else int(step)
                    camera = default_camera if camera is None else str(camera)
                    latest_text_query = (
                        name == "segment"
                        and args.get("prompt") is not None
                        and args.get("point") is None
                        and step == latest_step
                    )
                    if (
                        not latest_text_query
                        and camera is not None
                        and (step, camera) not in seen_views
                    ):
                        return "tool_unseen_view", []
        except (ValueError, TypeError, OverflowError):
            return "tool_arguments", []
        validated.append(args)
    return None, validated
