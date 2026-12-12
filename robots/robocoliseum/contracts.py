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

"""Pydantic action contracts for RoboColiseum Genie Sim G2 primitives."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from components.tools.lento.state_format import (
    ExplanationText,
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
StrictGripCommand = StrictGripFloat | Literal["hold"]
MaxSteps = Annotated[int, Field(gt=0, le=1000, strict=True)]
TorsoMaxSteps = Annotated[int, Field(gt=0, strict=True)]

DEFAULT_MOVE_POSE_MAX_STEPS = 120
DEFAULT_MOVE_POSE_TOL = 0.012
DEFAULT_MOVE_DELTA_MAX_STEPS = 120
DEFAULT_MOVE_DELTA_STEP_CLIP = 0.008
DEFAULT_MOVE_DELTA_TOL = 0.008
DEFAULT_GRIPPER_STEPS = 30
DEFAULT_TORSO_TOL = 0.01
DEFAULT_TORSO_MAX_STEPS = 180


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ColiseumSurface(_StrictModel):
    """Molmo-grounded visible surface target in a RoboColiseum camera image."""

    query: str = Field(
        min_length=1,
        description="Precise visual description of the visible target surface point.",
    )
    camera: CameraName = "head"
    offset_xyz: Vector3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class ColiseumActionBase(_StrictModel):
    """Common optional explanation annotation on RoboColiseum action contracts."""

    explanation: ExplanationText | None = Field(
        default=None,
        description=(
            "Brief user-facing action intent and expected effect, not private reasoning. "
            "For motion state target/offset and grip; for rotation state absolute vs "
            "relative, axis/sign, radians and intended physical change. This is logged "
            "only, never a controller argument."
        ),
    )


class ColiseumMove(ColiseumActionBase):
    """Move a G2 arm to an absolute WORLD pose grounded through Molmo."""

    primitive: Literal["move_pose"] = "move_pose"
    target: ColiseumSurface | None = None
    arm: ArmName | None = None
    quaternion_xyzw: Quat4 | None = Field(
        default=None,
        description="Absolute WORLD-from-gripper-center unit quaternion [x,y,z,w].",
    )
    gripper: StrictGripCommand = 0.0
    max_steps: MaxSteps = DEFAULT_MOVE_POSE_MAX_STEPS
    tol: PositiveFiniteFloat = DEFAULT_MOVE_POSE_TOL
    step_clip: PositiveFiniteFloat | None = None
    ori_tol: PositiveFiniteFloat | None = None

    @model_validator(mode="after")
    def _check_quat(self) -> ColiseumMove:
        if self.target is None and self.quaternion_xyzw is None:
            raise ValueError("move_pose requires target, quaternion_xyzw, or both")
        if self.quaternion_xyzw is not None and not is_unit_quaternion(
            self.quaternion_xyzw
        ):
            raise ValueError("quaternion_xyzw must be unit length")
        return self


class ColiseumDelta(ColiseumActionBase):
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
    ori_tol: PositiveFiniteFloat | None = None
    gripper: StrictGripCommand = 0.0
    max_steps: MaxSteps = DEFAULT_MOVE_DELTA_MAX_STEPS
    step_clip: PositiveFiniteFloat = DEFAULT_MOVE_DELTA_STEP_CLIP
    tol: PositiveFiniteFloat = DEFAULT_MOVE_DELTA_TOL


class ColiseumGripper(ColiseumActionBase):
    """Hold arm joints and drive one G2 OmniPicker gripper."""

    primitive: Literal["set_gripper"] = "set_gripper"
    gripper: StrictGripFloat
    steps: MaxSteps = DEFAULT_GRIPPER_STEPS
    arm: ArmName | None = None


class ColiseumTorso(ColiseumActionBase):
    """Rotate the G2 waist yaw joint while retaining arm and gripper targets."""

    primitive: Literal["move_torso"] = "move_torso"
    yaw_rad: Annotated[float, Field(ge=-3.05, le=3.05, allow_inf_nan=False)] | None = (
        None
    )
    delta_yaw_rad: FiniteFloat | None = None
    tol: PositiveFiniteFloat = DEFAULT_TORSO_TOL
    max_steps: TorsoMaxSteps = DEFAULT_TORSO_MAX_STEPS

    @model_validator(mode="after")
    def _check_source(self) -> ColiseumTorso:
        if (self.yaw_rad is None) == (self.delta_yaw_rad is None):
            raise ValueError("supply exactly one of yaw_rad or delta_yaw_rad")
        return self


class ParallelColiseumMove(ColiseumMove):
    """One arm's ``move_pose`` action inside a ``parallel`` group."""

    primitive: Literal["move_pose"]
    arm: ArmName


class ParallelColiseumDelta(ColiseumDelta):
    """One arm's ``move_delta`` action inside a ``parallel`` group."""

    primitive: Literal["move_delta"]
    arm: ArmName


class ParallelColiseumGripper(ColiseumGripper):
    """One arm's ``set_gripper`` action inside a ``parallel`` group."""

    primitive: Literal["set_gripper"]
    arm: ArmName


ParallelColiseumAction = Annotated[
    ParallelColiseumMove | ParallelColiseumDelta | ParallelColiseumGripper,
    Field(discriminator="primitive"),
]
