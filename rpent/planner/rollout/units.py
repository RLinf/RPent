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

"""Outer centimetre compatibility decorator (``CentimetersToolkit``) for SI-metre toolkits.

Keeps ``rpent/tools/`` strictly in SI metres while allowing checkpoints trained
in centimetres to translate tool declarations, inputs, outputs, and incremental
``coordinates`` headers at the outermost planner boundary.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from copy import deepcopy
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from pydantic import create_model, model_validator

from rpent.planner.rollout.validation import validate_schema

if TYPE_CHECKING:
    from rpent.spatial.calibration import Coordinates
    from rpent.tools.base import Tool, ToolResult
    from rpent.tools.toolkit import Toolkit

__all__ = [
    "CENTIMETERS",
    "Centimeters",
    "CentimetersToolkit",
    "coordinate_description",
    "publish_tool_schema",
    "validate_relations",
]


def coordinate_description(coords: Coordinates) -> dict[str, Any]:
    """Serialize mounting-frame :class:`Coordinates` in SI metres."""
    from rpent.tools.robot.observation import (
        coordinate_description as _serialize_coordinates,
    )

    return _serialize_coordinates(coords)


def validate_relations(arguments: dict[str, Any]) -> None:
    """Validate cross-field box/z-range invariants not expressible in JSON Schema."""
    box = arguments.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [row_min, col_min, row_max, col_max]")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("box must have row_min < row_max and col_min < col_max")
    for z_key in ("z_range_cm", "z_range_m"):
        z = arguments.get(z_key)
        if z is not None:
            if not isinstance(z, list) or len(z) != 2:
                raise ValueError(f"{z_key} must have 2 elements [low, high]")
            if z[0] > z[1]:
                raise ValueError(f"{z_key} must be [low,high] with low <= high")


_CORE_LENGTH_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz"})
_LINEAR_BOUNDS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
)
_SCALE_FACTOR = Decimal(100)
_LEAKED_METRIC_RE = re.compile(r"\b(?:[a-zA-Z_]\w*_m|metres?|meters?)\b", re.I)


def _assert_centimetre_schema(tool_name: str, node: Any, description: str) -> None:
    """Fail fast if a published model-facing schema still contains metric keys or text."""
    if _LEAKED_METRIC_RE.search(description):
        raise ValueError(f"Tool {tool_name!r} leaked metric text in description")
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, list):
            stack.extend(current)
        elif isinstance(current, dict):
            props = current.get("properties")
            if isinstance(props, dict):
                leaked = [k for k in props if k.endswith("_m")]
                if leaked:
                    raise ValueError(f"Tool {tool_name!r} leaked metric keys: {leaked}")
            desc = current.get("description")
            if isinstance(desc, str) and _LEAKED_METRIC_RE.search(desc):
                raise ValueError(
                    f"Tool {tool_name!r} leaked metric text in schema description"
                )
            stack.extend(current.values())


def _scale(value: Any, to_model: bool) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [_scale(item, to_model) for item in value]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("A linear quantity must contain finite numbers")
    dec = Decimal(str(float(value)))
    scaled = dec * _SCALE_FACTOR if to_model else dec / _SCALE_FACTOR
    return 0.0 if scaled == 0 else float(scaled)


class Centimeters:
    """Translate model-facing centimetres and native SI metres."""

    def __init__(self, extra_length_fields: Collection[str] = ()) -> None:
        self.length_fields: frozenset[str] = _CORE_LENGTH_FIELDS | frozenset(
            extra_length_fields
        )

    def field(self, name: str, *, to_model: bool = True) -> str:
        old, new = ("_m", "_cm") if to_model else ("_cm", "_m")
        return name[: -len(old)] + new if name.endswith(old) else name

    def payload(self, value: Any, *, to_model: bool = True) -> Any:
        """Convert structured feedback/arguments without touching image bytes."""
        if isinstance(value, list):
            return [self.payload(item, to_model=to_model) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            output_key = self.field(key, to_model=to_model)
            if key in self.length_fields or output_key != key:
                result[output_key] = _scale(item, to_model)
            elif key == "units" and isinstance(item, dict):
                result[key] = {
                    **item,
                    "position": "centimetres" if to_model else "metres",
                }
            else:
                result[output_key] = self.payload(item, to_model=to_model)
        return result

    def description(self, text: str, *, strip_examples: bool = True) -> str:
        text = re.sub(r"\b([a-zA-Z_][a-zA-Z_0-9]*)_m\b", r"\1_cm", text)
        if strip_examples:
            text = re.sub(r"\s*Example:.*", "", text, flags=re.S)
        text = re.sub(
            r"(?<![\w.])([+-]?(?:\d+\.?\d*|\.\d+))\s*(?:metres?|meters?|m)(?=/s|\b)",
            lambda m: f"{float(m[1]) * 100:g} cm",
            text,
            flags=re.I,
        )
        text = re.sub(
            r"\b(metres?|meters?)\b",
            lambda m: ("Centi" if m[1][0].isupper() else "centi") + m[1].lower(),
            text,
            flags=re.I,
        )
        return re.sub(r"\bm/s\b", "cm/s", text)


CENTIMETERS = Centimeters()


def _publish_object(obj: dict[str, Any], units: Centimeters) -> None:
    """Rewrite a Pydantic object schema (and any expanded branches) to centimetres."""
    obj["additionalProperties"] = False
    if isinstance(obj.get("description"), str):
        obj["description"] = units.description(obj["description"])
    obj["properties"] = {units.field(k): v for k, v in obj["properties"].items()}
    if "required" in obj:
        obj["required"] = [units.field(k) for k in obj["required"]]
    for key, spec in obj["properties"].items():
        if "description" in spec:
            spec["description"] = units.description(spec["description"])
        if key in units.length_fields or key.endswith("_cm"):
            for bound in _LINEAR_BOUNDS.intersection(spec):
                spec[bound] = _scale(spec[bound], True)
    for branch in (*obj.get("anyOf", ()), *obj.get("oneOf", ())):
        if "properties" not in branch:
            continue
        if branch.get("type") == "object":
            _publish_object(branch, units)
            continue
        props = deepcopy(obj["properties"])
        for name, override in branch["properties"].items():
            props[units.field(name)].update(override)
        required = [units.field(k) for k in branch.get("required", ())]
        branch.update(
            properties=props,
            type="object",
            required=[*obj.get("required", ()), *required],
            additionalProperties=False,
        )


def publish_tool_schema(
    declaration: Tool,
    *,
    cameras: tuple[str, ...],
    max_actions: int | None = None,
    units: Centimeters = CENTIMETERS,
) -> Tool:
    """Rewrite a compact SI-metre ``Tool`` declaration to centimetres."""
    schema = declaration.input_schema
    props = schema["properties"]
    description = declaration.description
    name = declaration.name
    if (
        name in {"move_to", "move_delta"}
        or (
            name == "segment"
            and (
                "prompt" not in props or "point" not in props or "image_shape" in props
            )
        )
        or (name == "back_project" and ("pixel" not in props or "box" not in props))
    ):
        raise ValueError(
            "CentimetersToolkit requires compact perception/batch-motion tools "
            f"(preset='compact_batch'); got incompatible {name!r} schema"
        )
    if name == "execute_actions":
        if max_actions is not None:
            if isinstance(max_actions, bool) or max_actions < 1:
                raise ValueError(f"max_actions must be positive, got {max_actions!r}")
            inner_max = props["actions"].get("maxItems")
            if isinstance(inner_max, int) and max_actions > inner_max:
                raise ValueError(
                    f"max_actions ({max_actions}) exceeds wrapped execute_actions "
                    f"maxItems ({inner_max})"
                )
            props["actions"]["maxItems"] = max_actions
            description = re.sub(
                r"\b1\.\.(?:K|\d+)\b", f"1..{max_actions}", description
            )
        if cameras:
            props["observe"]["enum"] = ["none", "all", *cameras]
    if cameras and "camera" in props:
        camera_enum = [*cameras, "all" if name == "view_env" else None]
        props["camera"]["enum"] = camera_enum
        for branch in schema.get("oneOf", ()):
            branch_cam = branch.get("properties", {}).get("camera")
            if isinstance(branch_cam, dict):
                branch_cam["enum"] = list(camera_enum)
    for obj in (schema, *schema.get("$defs", {}).values()):
        if "properties" in obj:
            _publish_object(obj, units)

    contract = Draft202012Validator(schema)

    def normalize(raw: Any) -> dict[str, Any]:
        validate_schema(name, contract, raw)
        validate_relations(raw)
        return units.payload(raw, to_model=False)

    assert declaration.args_schema is not None
    model = create_model(
        declaration.args_schema.__name__ + "Interface",
        __base__=declaration.args_schema,
        __validators__={"check_input": model_validator(mode="before")(normalize)},
    )
    published_description = units.description(description)
    _assert_centimetre_schema(name, schema, published_description)
    return declaration.wrap(
        args_schema=model,
        input_schema=schema,
        description=published_description,
    )


class CentimetersToolkit:
    """Outer compatibility decorator translating an SI-metre ``preset="compact_batch"`` :class:`Toolkit` to centimetres."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        cameras: Sequence[str] = (),
        depth_cameras: Sequence[str] | None = None,
        max_actions_per_call: int | None = None,
        units: Centimeters = CENTIMETERS,
        coordinates: Callable[[], Coordinates | None] | None = None,
        argument_hints: Mapping[str, str] | None = None,
    ) -> None:
        self._inner = toolkit
        self._cameras = tuple(cameras)
        self._depth_cameras = (
            self._cameras if depth_cameras is None else tuple(depth_cameras)
        )
        self._max_actions = (
            None if max_actions_per_call is None else int(max_actions_per_call)
        )
        self._units = units
        self._coordinates = coordinates
        self._argument_hints = dict(argument_hints or {})
        self._lock = threading.Lock()
        self._last_sent_frame_version: int | None = None
        self._published: dict[str, Tool] = {}
        for decl in toolkit.list_tools():
            cam_prop = decl.input_schema.get("properties", {}).get("camera")
            keep_bound_depth = (
                decl.name == "back_project"
                and depth_cameras is None
                and isinstance(cam_prop, dict)
                and "enum" in cam_prop
            )
            cams = (
                ()
                if keep_bound_depth
                else (
                    self._depth_cameras
                    if decl.name == "back_project"
                    else self._cameras
                )
            )
            self._published[decl.name] = publish_tool_schema(
                decl, cameras=cams, max_actions=self._max_actions, units=self._units
            )

    @property
    def inner(self) -> Toolkit:
        """Underlying SI-metre toolkit."""
        return self._inner

    def __getattr__(self, name: str) -> Any:
        """Delegate unmodified Toolkit lifecycle and status attributes to ``inner``."""
        return getattr(self._inner, name)

    @property
    def argument_hints(self) -> dict[str, str]:
        if self._argument_hints:
            return {
                k: v for k, v in self._argument_hints.items() if k in self._published
            }
        has_segment = "segment" in self._published
        action_tool = self._published.get("execute_actions")
        is_dual = bool(
            action_tool is not None
            and any(
                "arm" in defn.get("properties", {})
                for defn in action_tool.input_schema.get("$defs", {}).values()
                if isinstance(defn, dict)
            )
        )
        defaults = {
            "execute_actions": (
                "Follow the declared native action fields and orientation "
                "convention; include the selected arm where required and use "
                "none, all, or a declared camera for observe."
                if is_dual
                else "Supply a non-empty actions list within K; each item must be "
                "move_to with a target or set_gripper with opening 0..1, and "
                "optional observe must be none, all, or a declared camera."
            ),
            "segment": (
                "Supply exactly one non-empty prompt or point [row,col]; "
                "follow the tool's camera/step requirements."
            ),
            "back_project": (
                "Supply exactly one pixel, box or mask_id; "
                "pixel/box must match the displayed camera and frame."
                if has_segment
                else "Supply exactly one pixel or box from a displayed view."
            ),
        }
        return {k: v for k, v in defaults.items() if k in self._published}

    def list_tools(self) -> tuple[Tool, ...]:
        return tuple(self._published.values())

    def get_tool(self, name: str) -> Tool | None:
        return self._published.get(name)

    def freeze(self) -> tuple[Tool, ...]:
        self._inner.freeze()
        return self.list_tools()

    def _convert_feedback(self, result: ToolResult) -> ToolResult:
        with self._lock:
            had_coords = "coordinates" in result.data
            data = self._units.payload(result.data, to_model=True)
            next_version = self._last_sent_frame_version
            if had_coords:
                data["position_unit"] = "cm"
                coords_block = data.get("coordinates")
                if isinstance(coords_block, Mapping) and isinstance(
                    coords_block.get("frame_version"), int
                ):
                    next_version = coords_block["frame_version"]
            else:
                data.pop("position_unit", None)
                if (
                    not result.execution_uncertain
                    and self._inner.infrastructure_error is None
                    and self._coordinates is not None
                ):
                    coords = self._coordinates()
                    if (
                        coords is not None
                        and self._last_sent_frame_version != coords.version
                    ):
                        data["coordinates"] = self._units.payload(
                            coordinate_description(coords), to_model=True
                        )
                        data["position_unit"] = "cm"
                        next_version = coords.version
            json.dumps(data, allow_nan=False)
            result.data = data
            self._last_sent_frame_version = next_version
            return result

    @staticmethod
    def _skip_scaling(tool: Tool, result: ToolResult) -> bool:
        if result.data.get("code") in {
            "tool_limit",
            "tool_cancelled",
            "tool_result_serialization_failed",
        }:
            return True
        err = result.data.get("error")
        return isinstance(err, str) and err.startswith(f"bad arguments for {tool.name}")

    def initial_observation(self) -> ToolResult | None:
        obs = self._inner.initial_observation()
        return None if obs is None else self._convert_feedback(obs)

    def _to_metric_input(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        self._published[name].validated_kwargs(input_dict)
        return self._units.payload(input_dict, to_model=False)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        from rpent.tools.base import ToolResult, ToolValidationError

        published = self._published.get(name)
        if published is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            metric_args = self._to_metric_input(name, input_dict)
        except ToolValidationError as exc:
            return exc.to_result()
        result = self._inner.execute_tool(name, metric_args)
        return (
            result
            if self._skip_scaling(published, result)
            else self._convert_feedback(result)
        )

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        from rpent.tools.base import ToolResult, ToolValidationError

        allowed = self._inner.parallel_readonly_tools
        if any(name not in allowed for name, _ in calls):
            raise ValueError(
                f"Only registered read-only tools ({', '.join(allowed) or 'none'}) may share a turn"
            )
        if not calls:
            return []
        try:
            metric_calls = [(n, self._to_metric_input(n, a)) for n, a in calls]
        except ToolValidationError as exc:
            return [
                ToolResult(
                    data={
                        "error": "Invalid measurement batch. No tool executed.",
                        "errors": list(exc.errors),
                    }
                )
                for _ in calls
            ]
        raw_results = self._inner.execute_readonly_batch(metric_calls)
        return [
            res
            if self._skip_scaling(self._published[name], res)
            else self._convert_feedback(res)
            for (name, _), res in zip(calls, raw_results, strict=True)
        ]
