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

"""Pydantic action contracts for RoboDojo ARX X5 primitives."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from components.tools.lento.state_format import (
    FiniteFloat,
    is_unit_quaternion,
)


def _coerce_vec3(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) and len(value) == 3 else value


def unitize_near_unit_quaternion(value: Any) -> Any:
    """Normalize a 4-element quaternion whose norm lies in ``[0.85, 1.15]``."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return value
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        return value
    vals = [float(x) for x in value]
    if not all(math.isfinite(x) for x in vals):
        return value
    norm = math.sqrt(sum(x * x for x in vals))
    if 0.85 <= norm <= 1.15:
        return [x / norm for x in vals]
    return vals


PositiveFiniteFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
CameraName = Literal["head", "left_wrist", "right_wrist"]
ArmName = Literal["left", "right"]
Vector3 = Annotated[
    list[FiniteFloat],
    BeforeValidator(_coerce_vec3),
    Field(min_length=3, max_length=3),
]
Quat4 = Annotated[
    list[FiniteFloat],
    BeforeValidator(unitize_near_unit_quaternion),
    Field(min_length=4, max_length=4),
]
StrictGripFloat = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
# Lento advertises the numeric spelling and accepts "hold" as a motion alias.
StrictGripCommand = StrictGripFloat | SkipJsonSchema[Literal["hold"]]
MaxSteps = Annotated[int, Field(gt=0, le=1000, strict=True)]

DEFAULT_MOVE_POSE_MAX_STEPS = 150
DEFAULT_MOVE_POSE_TOL = 0.012
DEFAULT_MOVE_DELTA_MAX_STEPS = 120
DEFAULT_MOVE_DELTA_TOL = 0.003
DEFAULT_GRIPPER_STEPS = 5


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DojoSurface(_StrictModel):
    """Molmo-grounded visible surface target in a RoboDojo camera image."""

    query: str = Field(
        min_length=1,
        description="Precise visual description of the visible target surface point.",
    )
    camera: CameraName = "head"
    offset_xyz: Vector3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class DojoMove(_StrictModel):
    """Move an X5 arm to an absolute WORLD pose grounded through Molmo."""

    primitive: Literal["move_pose"] = "move_pose"
    target: DojoSurface | None = None
    arm: ArmName | None = None
    quaternion_xyzw: Quat4 | None = Field(
        default=None,
        description="World-from-nominal-TCP quaternion [x,y,z,w]; +Z approaches and the jaws open along Y.",
    )
    gripper: StrictGripCommand = 0.0
    max_steps: MaxSteps = DEFAULT_MOVE_POSE_MAX_STEPS
    tol: PositiveFiniteFloat = DEFAULT_MOVE_POSE_TOL
    ori_tol: PositiveFiniteFloat = 0.05

    @model_validator(mode="after")
    def _check_quat(self) -> DojoMove:
        if self.target is None and self.quaternion_xyzw is None:
            raise ValueError("provide target or quaternion_xyzw")
        if self.quaternion_xyzw is not None and not is_unit_quaternion(
            self.quaternion_xyzw
        ):
            raise ValueError("quaternion_xyzw must be unit length")
        return self


class DojoDelta(_StrictModel):
    """Relative WORLD translation and/or rotation from the execution-start TCP pose."""

    primitive: Literal["move_delta"] = "move_delta"
    dxyz: Vector3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    arm: ArmName | None = None
    rotation_vector_world: Vector3 | None = Field(
        default=None,
        description=(
            "Relative world-axis rotation vector, radians; left multiplied onto "
            "execution-start native TCP orientation."
        ),
    )
    ori_tol: PositiveFiniteFloat = 0.05
    gripper: StrictGripCommand = 0.0
    max_steps: MaxSteps = DEFAULT_MOVE_DELTA_MAX_STEPS
    tol: PositiveFiniteFloat = DEFAULT_MOVE_DELTA_TOL


class DojoGripper(_StrictModel):
    """Hold arm joints and drive one X5 gripper."""

    primitive: Literal["set_gripper"] = "set_gripper"
    gripper: StrictGripFloat
    steps: MaxSteps = DEFAULT_GRIPPER_STEPS
    arm: ArmName | None = None


PARALLEL_CHILD = TypeAdapter(
    Annotated[DojoMove | DojoDelta | DojoGripper, Field(discriminator="primitive")]
)

# Errors from the public ACT union include the discriminator and all benchmark cameras.
_ACT_TITLE = (
    "tagged-union[function-after[position_source(), BenchMove],"
    "function-after[position_source(), BenchMove],"
    "function-after[native_rotation(), function-after[rotation_options(), BenchDelta]],"
    "BenchGripper,BenchGround,Finish]"
)
_CAMERAS = (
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


def argument_message(name: str, args: dict[str, Any], schema: type[BaseModel]) -> str:
    """Restore ACT field paths and JSON inputs omitted by Toolkit on rejection."""
    if "primitive" in args:
        return (
            "only enabled ACT parameters are callable; primitive is fixed by the method"
        )
    raw = {**args, "primitive": name}
    if name == "ground":
        raw.setdefault("camera", "head")
    try:
        schema.model_validate_json(json.dumps(args, allow_nan=False), strict=True)
    except ValidationError as exc:
        errors = []
        for error in exc.errors(include_url=False):
            if error["type"] == "missing":
                error["input"] = raw
            if error["loc"] == ("camera",) and error["type"] == "literal_error":
                if error["input"] in _CAMERAS:
                    continue
                error["ctx"]["expected"] = (
                    ", ".join(map(repr, _CAMERAS[:-1])) + " or 'right'"
                )
            error["loc"] = (name, *error["loc"])
            errors.append(error)
        if not errors:
            return "camera is not available on this benchmark"
        return str(
            ValidationError.from_exception_data(_ACT_TITLE, errors, input_type="json")
        )
    except (TypeError, ValueError) as exc:
        return str(exc)
    raise RuntimeError(f"expected invalid arguments for {name}")
