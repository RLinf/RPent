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

"""RoboTwin method parameters shared by standalone and composed actions."""

import json
from types import SimpleNamespace
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
)

from components.tools.lento.state_format import (
    MOLMO_DIRECT_XYZ_ERROR,
    FiniteFloat,
    is_unit_quaternion,
)

PRIMITIVES = ("move_pose", "move_delta", "set_gripper", "finish", "ground")
Arm = Literal["left", "right"]
Camera = Literal["head", "left_wrist", "right_wrist"]
Grip = FiniteFloat | Literal["hold"]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Steps = PositiveInt


def _vector(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


Vector = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat], BeforeValidator(_vector)
]
Quaternion = Annotated[
    Annotated[
        tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat],
        BeforeValidator(_vector),
    ]
    | None,
    Field(
        description="Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target."
    ),
]
RotationVector = Annotated[
    Vector | None,
    Field(
        description="Relative world-axis rotation vector, radians; left multiplied onto execution-start native TCP orientation."
    ),
]
Query = Annotated[str, Field(min_length=1)]


class Surface(BaseModel):
    """A visible surface and an optional world-frame offset in meters."""

    model_config = ConfigDict(extra="forbid")
    query: Query
    camera: Camera = "head"
    offset_xyz: Vector = (0.0, 0.0, 0.0)


def validate_grip(command: Grip) -> None:
    """Reject targets outside the public actuator range before planning."""
    if command != "hold" and not -1 <= command <= 1:
        raise ValueError("gripper must be -1..1 or hold")


def motion_action(primitive: str, **values: Any) -> SimpleNamespace:
    """Enforce cross-field constraints before planning either arm."""
    act = SimpleNamespace(primitive=primitive, **values)
    if primitive == "move_pose":
        if act.target is None and act.quaternion_xyzw is None:
            raise ValueError("provide position or quaternion_xyzw")
        if act.quaternion_xyzw is not None and not is_unit_quaternion(
            act.quaternion_xyzw
        ):
            raise ValueError("quaternion_xyzw must be unit length")
    elif (
        primitive == "move_delta"
        and act.ori_tol is not None
        and act.rotation_vector_world is None
    ):
        raise ValueError("ori_tol requires rotation_vector_world")
    return act


# The student sees the original discriminated-union title in ACT errors.
_ACT_TITLE = (
    "tagged-union[function-after[position_source(), BenchMove],"
    "function-after[position_source(), BenchMove],"
    "function-after[native_rotation(), function-after[rotation_options(), BenchDelta]],"
    "BenchGripper,BenchGround,Finish]"
)
_CAMERA_CHOICES = (
    "agentview",
    "wrist",
    "navview",
    "head",
    "front",
    "left_wrist",
    "right_wrist",
    "left",
    "right",
)


def argument_message(
    name: str,
    args: dict[str, Any],
    schema: type[BaseModel],
    *,
    message: str | None = None,
) -> str:
    """Render validation failures with the submitted JSON and original ACT location."""
    if "primitive" in args:
        return (
            "only enabled ACT parameters are callable; primitive is fixed by the method"
        )
    if name == "move_pose" and "xyz" in args:
        return MOLMO_DIRECT_XYZ_ERROR
    raw = {**args, "primitive": name}
    if name == "ground":
        raw.setdefault("camera", "head")
    if isinstance(raw.get("target"), dict):
        raw["target"] = dict(raw["target"])
        raw["target"].setdefault("camera", "head")
    if message is not None:
        errors = [
            {
                "type": "value_error",
                "loc": (name,),
                "input": raw,
                "ctx": {"error": ValueError(message)},
            }
        ]
    else:
        # Toolkit omits input and context from its public validation errors.
        try:
            schema.model_validate_json(json.dumps(args, allow_nan=False), strict=True)
        except ValidationError as exc:
            if name == "parallel":
                return str(
                    ValidationError.from_exception_data(
                        "ParallelRequest", exc.errors(include_url=False)
                    )
                )
            errors = []
            for error in exc.errors(include_url=False):
                loc = error["loc"]
                if error["type"] == "missing":
                    parent = raw
                    for key in loc[:-1]:
                        parent = parent[key]
                    error["input"] = parent
                if loc[-1:] == ("camera",) and error["type"] == "literal_error":
                    if error["input"] in _CAMERA_CHOICES:
                        continue
                    error["ctx"]["expected"] = (
                        ", ".join(map(repr, _CAMERA_CHOICES[:-1])) + " or 'right'"
                    )
                error["loc"] = (name, *loc)
                errors.append(error)
            if not errors:
                return "camera is not available on this benchmark"
        except ValueError as exc:
            return str(exc)
        else:
            raise RuntimeError("expected invalid ACT arguments")
    return str(
        ValidationError.from_exception_data(_ACT_TITLE, errors, input_type="json")
    )
