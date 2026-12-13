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

"""Strict fields used by the five registered RoboLab tools."""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

from components.tools.lento.state_format import (
    MOLMO_DIRECT_XYZ_ERROR,
    FiniteFloat,
    is_unit_quaternion,
)

Camera = Literal["agentview", "wrist"]
Arm = Literal["right"]
Steps = Annotated[int, Field(gt=0, le=1000)]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Gripper = Annotated[FiniteFloat, Field(ge=-1, le=1)]
Grip = Gripper | Literal["hold"]
Query = Annotated[str, Field(min_length=1)]


def _tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _unit(value: tuple) -> tuple:
    if not is_unit_quaternion(value, tol=1e-3):
        raise ValueError("quaternion_xyzw must be unit length")
    return value


Vector = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat], BeforeValidator(_tuple)
]
Quaternion = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat],
    BeforeValidator(_tuple),
    AfterValidator(_unit),
]


class RoboLabSurface(BaseModel):
    """A visible surface and world-frame offset in meters."""

    model_config = ConfigDict(extra="forbid", strict=True)
    query: Query
    camera: Camera = "agentview"
    offset_xyz: Vector = (0.0, 0.0, 0.0)


def argument_message(name: str, args: dict, errors: list[dict]) -> str:
    """Keep argument paths from the registered Pydantic tool schema."""
    if name == "move_pose" and "xyz" in args:
        return MOLMO_DIRECT_XYZ_ERROR
    return "\n".join(
        f"{name}.{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in errors
    )
