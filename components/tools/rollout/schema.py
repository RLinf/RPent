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

"""Rollout tool JSON Schema binding, centimetre conversion, and input checks."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from copy import deepcopy
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from pydantic import create_model, model_validator

from components.tools.rollout.guard import validate_relations

if TYPE_CHECKING:
    from rpent.tools import Tool

__all__ = ["CENTIMETERS", "Centimeters", "publish_tool_schema"]

_CORE_LENGTH_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz"})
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
_LEAKED_METRIC_RE = re.compile(r"\b(?:[a-zA-Z_]\w*_m|metres?|meters?)\b", re.I)


def _validate_schema(name: str, contract: Draft202012Validator, arguments: Any) -> None:
    """Raise ``ValueError`` with the first JSON Schema violation path."""
    error = next(contract.iter_errors(arguments), None)
    if error is not None:
        path = ".".join(str(key) for key in error.absolute_path)
        raise ValueError(f"{path or name}: {error.message}")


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
    decimal_value = Decimal(str(float(value)))
    scaled = (
        decimal_value * _SCALE_FACTOR if to_model else decimal_value / _SCALE_FACTOR
    )
    return 0.0 if scaled == 0 else float(scaled)


class Centimeters:
    """Translate model-facing centimetres and native metres.

    Args:
        extra_length_fields: Additional adapter-specific unsuffixed field names
            (for example mobile-base ``vx``/``vy``) whose linear values scale
            between metres and centimetres.
    """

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
            lambda match: f"{float(match[1]) * 100:g} cm",
            text,
            flags=re.I,
        )
        text = re.sub(
            r"\b(metres?|meters?)\b",
            lambda match: (
                ("Centi" if match[1][0].isupper() else "centi") + match[1].lower()
            ),
            text,
            flags=re.I,
        )
        return re.sub(r"\bm/s\b", "cm/s", text)


CENTIMETERS = Centimeters()


def _measurement_branches(selectors: tuple[str, ...]) -> list[dict[str, Any]]:
    """Select one measurement input. Image coordinates always require their step."""
    branches = []
    for selected in selectors:
        required = [selected]
        fields: dict[str, dict[str, str]] = {
            name: {"type": "null"} for name in selectors
        }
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


def _publish_object(obj: dict[str, Any], units: Centimeters) -> None:
    """Complete the alternatives in a Pydantic tool or action object."""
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
        props = deepcopy(obj["properties"])
        for name, override in branch["properties"].items():
            props[units.field(name)].update(override)
        required = [units.field(k) for k in branch["required"]]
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
    units: Centimeters = CENTIMETERS,
) -> Tool:
    """Bind an episode's cameras, action limit, and centimetre units to its tool."""
    schema = declaration.input_schema
    props = schema["properties"]
    description = declaration.description
    name = declaration.name
    if name == "execute_actions":
        props["actions"]["maxItems"] = max_actions
        description = description.replace("1..K", f"1..{max_actions}")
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
        selectors = (
            ("pixel", "box", "mask_id") if "mask_id" in props else ("pixel", "box")
        )
        schema["oneOf"] = _measurement_branches(selectors)
    for obj in (schema, *schema.get("$defs", {}).values()):
        _publish_object(obj, units)

    contract = Draft202012Validator(schema)

    def normalize(raw: Any) -> dict[str, Any]:
        _validate_schema(name, contract, raw)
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
