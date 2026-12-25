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

"""Planner tools built from structured native environment action specs."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import Field, create_model

from rpent.components.env.action_spec import validate_action_spec
from rpent.tools import Tool, ToolResult, ToolSpec

_UNIT_LABELS: dict[str, str] = {
    "m": "metres",
    "rad": "radians",
    "m/s": "metres/second",
    "rad/s": "radians/second",
}


def _unit_label(unit: str) -> str:
    return _UNIT_LABELS.get(unit, unit)


def _format_slice(start: int, end: int) -> str:
    return f"values[{start}]" if end - start == 1 else f"values[{start}:{end}]"


def _format_units(units: Any) -> str:
    if units is None:
        return ""
    if isinstance(units, str):
        return _unit_label(units.strip()) if units.strip() else ""
    if isinstance(units, Mapping):
        items = [
            f"{axis} in {_unit_label(str(unit).strip())}"
            for axis, unit in units.items()
            if unit is not None and str(unit).strip()
        ]
        return ", ".join(items)
    return str(units)


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _format_gripper(segment: Mapping[str, Any]) -> str:
    open_val = segment.get("open")
    close_val = segment.get("close")
    hold_val = segment.get("hold")
    parts: list[str] = []
    if open_val is not None and close_val is not None:
        if _is_number(open_val) and _is_number(close_val) and open_val < 0 < close_val:
            parts.append(f"{open_val} opens, +{close_val} closes")
        else:
            parts.append(f"{open_val} opens, {close_val} closes")
    elif open_val is not None:
        parts.append(f"{open_val} opens")
    elif close_val is not None:
        parts.append(f"{close_val} closes")
    if hold_val is not None:
        parts.append(f"{hold_val} keeps current command")
    unit_text = _format_units(segment.get("units"))
    if unit_text:
        parts.append(unit_text)
    return ", ".join(parts)


def _format_scaling(segment: Mapping[str, Any], unit_text: str) -> str | None:
    if not all(
        segment.get(key) is not None
        for key in ("input_min", "input_max", "output_min", "output_max")
    ):
        return None
    mapping = (
        f"normalized inputs {segment['input_min']} to {segment['input_max']} "
        f"map linearly to {segment['output_min']} to {segment['output_max']}"
    )
    return f"{mapping} ({unit_text})" if unit_text else mapping


def _render_segment(segment: Mapping[str, Any], note: str | None = None) -> str:
    """Render one validated action segment into concise model-facing prose."""
    name = str(segment["name"])
    kind = str(segment["kind"])
    start = int(segment["start"])
    end = int(segment["end"])
    prefix = f"{_format_slice(start, end)}: {name}"
    clean_note = note.strip() if note and note.strip() else None

    if kind == "pose":
        controller = segment.get("controller")
        header = f"{prefix} ({controller})" if controller else prefix
        axes_list = segment.get("axes")
        axes = f" [{', '.join(axes_list)}]" if axes_list else ""
        mode = segment.get("control_mode")
        frame = segment.get("frame")
        mode_parts: list[str] = []
        if mode:
            mode_parts.append(f"{mode} control")
        if frame:
            mode_parts.append(f"in the {frame} reference frame")
        head = f"{header}{axes}"
        if mode_parts:
            head = f"{head}, {' '.join(mode_parts)}"

        clauses: list[str] = []
        rotation = segment.get("rotation")
        if rotation == "axis_angle":
            clauses.append("rotation is axis-angle, not Euler angles")
        elif rotation == "quaternion_wxyz":
            clauses.append("rotation is quaternion wxyz")
        elif rotation:
            clauses.append(f"rotation is {rotation}")

        unit_text = _format_units(segment.get("units"))
        scaling = _format_scaling(segment, unit_text)
        if scaling:
            clauses.append(scaling)
        elif unit_text:
            clauses.append(unit_text)
        body = f"{head}; {'; '.join(clauses)}" if clauses else head
    elif kind == "joints":
        count = end - start
        controller = segment.get("controller")
        header = f"{prefix} ({controller})" if controller else prefix
        axes_list = segment.get("axes")
        axes = f" [{', '.join(axes_list)}]" if axes_list else ""
        mode = segment.get("control_mode")
        noun = "joint" if count == 1 else "joints"
        clauses = [f"{count} {mode} {noun}" if mode else f"{count} {noun}"]
        unit_text = _format_units(segment.get("units"))
        scaling = _format_scaling(segment, unit_text)
        if scaling:
            clauses.append(scaling)
        elif unit_text:
            clauses.append(unit_text)
        direction = segment.get("positive_direction")
        if direction:
            clauses.append(f"positive moves {direction}")
        body = f"{header}{axes}: {'; '.join(clauses)}"
    elif kind == "gripper":
        detail = _format_gripper(segment)
        if detail:
            body = f"{prefix}: {detail}"
        elif clean_note:
            return f"{prefix}: {clean_note}"
        else:
            body = f"{prefix}: gripper command"
    elif kind == "base_velocity":
        axes_list = segment.get("axes")
        axes = f" [{', '.join(axes_list)}]" if axes_list else ""
        frame = segment.get("frame")
        head = (
            f"{prefix}{axes} in the {frame} reference frame"
            if frame
            else f"{prefix}{axes}"
        )
        clauses = []
        unit_text = _format_units(segment.get("units"))
        scaling = _format_scaling(segment, unit_text)
        if scaling:
            clauses.append(scaling)
        elif unit_text:
            clauses.append(unit_text)
        yaw = segment.get("yaw_positive")
        if yaw == "ccw":
            clauses.append("positive yaw counterclockwise")
        elif yaw == "cw":
            clauses.append("positive yaw clockwise")
        elif yaw:
            clauses.append(f"positive yaw {yaw}")
        body = f"{head}; {'; '.join(clauses)}" if clauses else head
    elif kind == "gains":
        count = end - start
        body = f"{prefix} ({count} {'value' if count == 1 else 'values'})"
    else:
        extra = {
            k: v
            for k, v in segment.items()
            if k not in {"name", "kind", "start", "end"} and v is not None
        }
        body = f"{prefix} ({json.dumps(extra, allow_nan=False)})" if extra else prefix

    if clean_note:
        return f"{body}; {clean_note}"
    return body


def _render_action_spec(
    specs: Mapping[str, Mapping[str, Any]],
    *,
    segment_notes: Mapping[str, str] | None = None,
) -> str:
    """Render validated environment action specs into the ``execute_action`` description."""
    notes = segment_notes or {}
    lines = [
        "Execute one native environment action alongside VLA and scripted primitives. "
        "Bounds use null for unbounded coordinates."
    ]
    for layout_name, spec in specs.items():
        low = spec["low"]
        high = spec["high"]
        dim = len(low)
        unit = "value" if dim == 1 else "values"
        controller = spec.get("controller")
        header = (
            f"Layout {layout_name!r} ({controller}, {dim} {unit}):"
            if controller
            else f"Layout {layout_name!r} ({dim} {unit}):"
        )
        parts = [header]
        segments = spec.get("segments")
        if segments:
            rendered_segments = []
            for segment in segments:
                rendered = _render_segment(segment, notes.get(str(segment["name"])))
                rendered_segments.append(
                    rendered if rendered.endswith(".") else f"{rendered}."
                )
            parts.append(" ".join(rendered_segments))
        bounds = json.dumps({"low": low, "high": high}, allow_nan=False)
        parts.append(f"Bounds: {bounds}.")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def direct_action_tool(
    specs: Mapping[str, Mapping[str, Any]],
    handler: Callable[..., ToolResult],
    *,
    segment_notes: Mapping[str, str] | None = None,
) -> Tool:
    """Build a native tool and validator from structured environment action layouts.

    The ``default`` layout has no ``action_type`` argument. Typed environments
    advertise their supported modes as keys, with the first mode the default.
    Optional ``segment_notes`` attach robot-specific operational guidance by
    segment name on the agent side without changing the environment server.
    """
    if not isinstance(specs, Mapping) or not specs:
        raise ValueError("action specs must be a non-empty mapping")
    validated: dict[str, dict[str, Any]] = {}
    for layout_name, raw_spec in specs.items():
        if not isinstance(layout_name, str) or not layout_name.strip():
            raise ValueError(
                f"action layout name must be a non-empty string, got {layout_name!r}"
            )
        validated[layout_name] = validate_action_spec(raw_spec)

    declared_segments = {
        str(seg["name"])
        for spec in validated.values()
        for seg in (spec.get("segments") or ())
    }
    if segment_notes and declared_segments:
        unknown = sorted(set(segment_notes) - declared_segments)
        if unknown:
            raise ValueError(f"unknown action segment_notes keys: {unknown!r}")

    sizes = [len(spec["low"]) for spec in validated.values()]
    fields: dict[str, Any] = {
        "values": (list[float], Field(min_length=min(sizes), max_length=max(sizes)))
    }
    if list(validated) != ["default"]:
        fields["action_type"] = (Literal[tuple(validated)], next(iter(validated)))
    args_schema = create_model("DirectActionArgs", **fields)
    return ToolSpec(
        name="execute_action",
        description=_render_action_spec(validated, segment_notes=segment_notes),
        args_schema=args_schema,
        _input_schema=args_schema.model_json_schema(),
        action_source="direct",
        _validate_json_schema=False,
    ).bind(handler)
