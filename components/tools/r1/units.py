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

"""Centimetre model interface, tool schema normalization, and input validation."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from pydantic import create_model, model_validator

from rpent.r1.validation import validate_relations, validate_schema

if TYPE_CHECKING:
    from rpent.tools import Tool

EPISODE_CONTRACT_VERSION = 3


_LENGTH_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz", "vx", "vy"})
_LINEAR_BOUNDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    }
)


_SCALE_FACTOR = Decimal(100)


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
    decimal_value = Decimal(str(float(value)))
    scaled = (
        decimal_value * _SCALE_FACTOR if to_model else decimal_value / _SCALE_FACTOR
    )
    return 0.0 if scaled == 0 else float(scaled)


class Centimeters:
    """Translate model-facing centimetres and native metres."""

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
            native_key = key if to_model else self.field(key, to_model=False)
            output_key = self.field(key, to_model=to_model)
            if native_key in _LENGTH_FIELDS or native_key.endswith("_m"):
                result[output_key] = _scale(item, to_model)
            elif key == "commanded_local_velocity":
                result[key] = [
                    _scale(item[0], to_model),
                    _scale(item[1], to_model),
                    item[2],
                ]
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
            lambda match: f"{float(match[1]) * 100:g} cm",
            text,
        )
        text = re.sub(r"\b(metres?|meters?)\b", r"centi\1", text)
        return re.sub(r"\bm/s\b", "cm/s", text)


CENTIMETERS = Centimeters()


def _measurement_branches(selectors: tuple[str, ...]) -> list[dict[str, Any]]:
    """Select one measurement input. Image coordinates always require their step."""
    branches = []
    for selected in selectors:
        required = [selected]
        fields = {name: {"type": "null"} for name in selectors}
        if selected in {"point", "pixel", "box"}:
            required.append("step")
            fields[selected] = {"type": "array"}
            fields["step"] = {"type": "integer"}
        else:
            fields[selected] = {"type": "string"}
        if selected == "pixel":
            fields["z_range_m"] = {"type": "null"}
        branches.append({"required": required, "properties": fields})
    return branches


def _publish_object(obj: dict[str, Any], *, centimeters: bool) -> None:
    """Complete the alternatives in a Pydantic tool or action object."""

    def field(name: str) -> str:
        return CENTIMETERS.field(name) if centimeters else name

    obj["additionalProperties"] = False
    if centimeters:
        obj["properties"] = {field(k): v for k, v in obj["properties"].items()}
        if "required" in obj:
            obj["required"] = [field(k) for k in obj["required"]]
        for key, spec in obj["properties"].items():
            if "description" in spec:
                spec["description"] = CENTIMETERS.description(spec["description"])
            if key in _LENGTH_FIELDS or key.endswith("_cm"):
                for bound in _LINEAR_BOUNDS.intersection(spec):
                    spec[bound] = _scale(spec[bound], True)

    for branch in (*obj.get("anyOf", ()), *obj.get("oneOf", ())):
        props = deepcopy(obj["properties"])
        for name, override in branch["properties"].items():
            props[field(name)].update(override)
        required = [field(k) for k in branch["required"]]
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
    max_actions: int,
    centimeters: bool = True,
) -> Tool:
    """Bind an episode's cameras, action limit and units to its native tool."""
    # @tool already normalizes nullable fields and returns a private schema copy.
    schema = declaration.input_schema
    props = schema["properties"]
    description = declaration.description
    name = declaration.name
    if name == "execute_actions":
        props["actions"]["maxItems"] = max_actions
        description = description.replace("1..K", f"1..{max_actions}")
        if cameras:
            props["observe"]["enum"] = ["none", "all", *cameras]
    if cameras and "camera" in props:
        props["camera"]["enum"] = [*cameras, "all" if name == "view_env" else None]
    for key in ("prompt", "mask_id"):
        if key in props:
            props[key].update(minLength=1, pattern=r"^[\s\S]*\S[\s\S]*$")
    for key in ("point", "pixel", "box"):
        if key in props:
            props[key]["items"]["minimum"] = 0
    schema["additionalProperties"] = False
    if name == "segment":
        schema["oneOf"] = _measurement_branches(("prompt", "point"))
    elif name == "back_project":
        schema["oneOf"] = _measurement_branches(("pixel", "box", "mask_id"))
    for obj in (schema, *schema.get("$defs", {}).values()):
        _publish_object(obj, centimeters=centimeters)

    contract = Draft202012Validator(schema)

    def normalize(raw: Any) -> dict[str, Any]:
        validate_schema(name, contract, raw)
        values = CENTIMETERS.payload(raw, to_model=False) if centimeters else raw
        validate_relations(values)
        return values

    model = create_model(
        declaration.args_schema.__name__ + "Interface",
        __base__=declaration.args_schema,
        __validators__={"check_input": model_validator(mode="before")(normalize)},
    )
    return replace(
        declaration,
        args_schema=model,
        _input_schema=schema,
        description=CENTIMETERS.description(description)
        if centimeters
        else description,
    )
