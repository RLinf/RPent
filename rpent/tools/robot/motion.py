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

"""Standard 3-DoF/6-DoF/bimanual motion tools via ``MotionToolProvider``."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    create_model,
    model_validator,
)

from rpent.spatial.orientation import (
    normalize_rotmat,
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    rpy_to_rotmat,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from rpent.spatial.transforms import validate_xyz
from rpent.tools.base import Tool, ToolRefusedError, ToolResult, _ToolJsonSchema, tool
from rpent.tools.motion.move_to import ServoConvergence, servo_move_to
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    ArmDriver,
    BoundedMotionDriver,
    CoordinatedArmDriver,
    GripperDriver,
    PoseArmDriver,
)

if TYPE_CHECKING:
    from rpent.spatial.calibration import Coordinates

__all__ = [
    "MOTION_ACTION_CONTRACT",
    "ArmTarget",
    "MotionToolProvider",
]

MOTION_ACTION_CONTRACT = "rpent.motion.v2"


class _SixDofMoveBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_target_present(self) -> Any:
        if self.target_xyz is None and self.target_rpy is None:  # type: ignore[attr-defined]
            raise ValueError("Supply target_xyz, target_rpy, or both for 6-DoF move_to")
        return self


class ArmTarget(BaseModel):
    """Target pose and optional gripper opening for one arm in a coordinated multi-arm move."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    arm: Annotated[str, Field(min_length=1, max_length=64)]
    target_xyz: Annotated[list[float], Field(min_length=3, max_length=3)]
    target_rpy: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None
    gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None


class MotionToolProvider(BaseToolProvider):
    """Build canonical SI-metre ``move_to``, ``move_delta``, and ``set_gripper`` tools.

    Adapts its published schema to ``arm.spec``:
    - Single-arm ``3dof``: ``move_to(target_xyz, gripper?, max_steps)``.
    - Single-arm ``yaw_only``: ``move_to(target_xyz, target_yaw?, gripper?, max_steps)``.
    - Single-arm ``6dof``: ``move_to(target_xyz?, target_rpy?, gripper?, max_steps)``.
    - Multi-arm (``len(spec.arms) > 1`` and ``arm_name is None``): coordinated
      ``move_to(targets=[{arm, target_xyz, target_rpy?, gripper?}], max_steps)``
      and ``set_gripper(gripper, arm, steps)`` under the single ``"robot"`` lock.
    """

    def __init__(
        self,
        *,
        arm: ArmDriver | None = None,
        gripper: GripperDriver | None = None,
        arm_name: str | None = None,
        include_move_delta: bool = False,
        coordinates: Callable[[], Coordinates | None] | None = None,
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        super().__init__("robot.motion")
        if arm is not None and arm_name is not None and arm_name not in arm.spec.arms:
            raise ValueError(
                f"Unknown arm {arm_name!r}; expected one of {arm.spec.arms}"
            )
        is_multi_arm = arm is not None and arm_name is None and len(arm.spec.arms) > 1
        if is_multi_arm:
            assert arm is not None
            if not isinstance(arm, CoordinatedArmDriver):
                raise TypeError(
                    f"Multi-arm driver {type(arm).__name__} declares arms={arm.spec.arms!r} "
                    "but does not implement CoordinatedArmDriver"
                )
            if arm.spec.dof_mode == "yaw_only":
                raise TypeError(
                    f"Multi-arm driver {type(arm).__name__} declares dof_mode='yaw_only', "
                    "but coordinated multi-arm motion supports only '3dof' or '6dof'"
                )
            if include_move_delta:
                raise ValueError(
                    "include_move_delta=True is not supported in coordinated multi-arm mode"
                )
        elif arm is not None:
            if arm.spec.dof_mode == "yaw_only" and not isinstance(arm, PoseArmDriver):
                raise TypeError(
                    f"Arm driver {type(arm).__name__} declares dof_mode='yaw_only' "
                    "but does not implement PoseArmDriver"
                )
            if arm.spec.dof_mode == "6dof" and not isinstance(
                arm, (PoseArmDriver, BoundedMotionDriver)
            ):
                raise TypeError(
                    f"Arm driver {type(arm).__name__} declares dof_mode='6dof' "
                    "but does not implement PoseArmDriver or BoundedMotionDriver"
                )
        self._arm = arm
        self._gripper = gripper
        self._arm_name = arm_name
        self._include_move_delta = bool(include_move_delta)
        self._coordinates = coordinates
        self._check_cancelled = check_cancelled

    def _current_coordinates(self) -> Coordinates | None:
        return None if self._coordinates is None else self._coordinates()

    @property
    def _is_multi_arm(self) -> bool:
        return (
            self._arm is not None
            and self._arm_name is None
            and len(self._arm.spec.arms) > 1
        )

    def _resolved_arm_name(self, arm: str | None = None) -> str:
        if arm is not None:
            if self._arm is not None and arm not in self._arm.spec.arms:
                raise ToolRefusedError(
                    f"Unknown arm {arm!r}; expected one of {self._arm.spec.arms}"
                )
            return arm
        if self._arm_name is not None:
            if self._arm is not None and self._arm_name not in self._arm.spec.arms:
                raise ToolRefusedError(
                    f"Unknown arm {self._arm_name!r}; expected one of {self._arm.spec.arms}"
                )
            return self._arm_name
        return self._arm.spec.arms[0] if self._arm is not None else "default"

    def _move_to_description(
        self,
        base_desc: str,
        *,
        multi_arm: bool = False,
        dof_mode_override: Literal["3dof", "yaw_only", "6dof"] | None = None,
    ) -> str:
        if self._arm is None:
            return base_desc
        spec = self._arm.spec
        dof_mode = spec.dof_mode if dof_mode_override is None else dof_mode_override
        mode_labels = {
            "3dof": "3-DoF Cartesian position control",
            "yaw_only": "4-DoF Cartesian position + yaw control",
            "6dof": "6-DoF Cartesian pose (position + RPY orientation) control",
        }
        if multi_arm:
            result_note = (
                "Returns tool_result with status ('reached' | 'not_reached' | "
                "'episode_ended'), reached (bool), arms (per-arm final_xyz and "
                "distance_m), steps, stop_reason, and action_contract."
            )
        elif dof_mode == "6dof":
            result_note = (
                "Returns tool_result with status ('reached' | 'not_reached' | "
                "'episode_ended'), reached (bool), distance_m, steps, "
                "stop_reason, final_xyz, rotation_error_rad, final_quat_wxyz, "
                "and action_contract."
            )
        elif dof_mode == "yaw_only":
            result_note = (
                "Returns tool_result with status ('reached' | 'not_reached' | "
                "'episode_ended' | 'degenerate_orientation'), reached (bool), "
                "distance_m, steps, stop_reason, final_xyz, yaw_error_rad, "
                "and action_contract."
            )
        else:
            result_note = (
                "Returns tool_result with status ('reached' | 'not_reached' | "
                "'episode_ended'), reached (bool), distance_m, steps, "
                "stop_reason, final_xyz, and action_contract."
            )
        parts = [
            f"{mode_labels[dof_mode]} in frame {spec.control_frame}.",
            f"Arms: {', '.join(spec.arms)}.",
            "Gripper convention: 0.0=closed, 1.0=open (omit to hold).",
            result_note,
        ]
        if spec.grasp_site_description:
            parts.append(spec.grasp_site_description)
        return f"{base_desc}\n\n{' '.join(parts)}"

    def _resolve_max_steps(self, max_steps: int | None) -> int:
        assert self._arm is not None
        spec = self._arm.spec
        if max_steps is None:
            return spec.resolved_default_max_steps
        if type(max_steps) is not int or not 1 <= max_steps <= spec.max_steps_per_move:
            raise ValueError(
                f"max_steps must be an int in [1, {spec.max_steps_per_move}], got {max_steps!r}"
            )
        return max_steps

    def _with_step_bounds(
        self, decl: Tool, *, base_model: type[BaseModel] | None = None
    ) -> Tool:
        """Tailor ``max_steps`` default and upper bound to ``ArmSpec``."""
        assert self._arm is not None
        spec = self._arm.spec
        default_steps = spec.resolved_default_max_steps
        max_cap = spec.max_steps_per_move
        assert decl.args_schema is not None
        fields: dict[str, Any] = {}
        for fname, finfo in decl.args_schema.model_fields.items():
            if fname == "max_steps":
                fields[fname] = (
                    Annotated[
                        int,
                        Field(
                            ge=1,
                            le=max_cap,
                            description=(
                                f"Maximum control steps (default {default_steps}, "
                                f"max {max_cap})."
                            ),
                        ),
                    ],
                    default_steps,
                )
            else:
                ann = finfo.annotation
                meta = list(finfo.metadata)
                if finfo.description is not None:
                    meta.append(Field(description=finfo.description))
                if meta:
                    ann = Annotated[(ann, *meta)]  # type: ignore[valid-type]
                default_val = ... if finfo.is_required() else finfo.default
                fields[fname] = (ann, default_val)
        if base_model is not None:
            bounded_model = create_model(
                f"{decl.name}BoundedParameters",
                __base__=base_model,
                __module__=decl.args_schema.__module__,
                **fields,
            )
        else:
            bounded_model = create_model(
                f"{decl.name}BoundedParameters",
                __module__=decl.args_schema.__module__,
                __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
                **fields,
            )
        bounded_schema = bounded_model.model_json_schema(
            schema_generator=_ToolJsonSchema
        )
        return decl.wrap(
            input_schema=bounded_schema,
            args_schema=bounded_model,
        )

    def _with_multi_arm_schema(self, decl: Tool) -> Tool:
        """Tailor coordinated multi-arm schema to ``ArmSpec.arms`` and ``dof_mode``."""
        assert self._arm is not None
        spec = self._arm.spec
        arm_literal = Literal[spec.arms]  # type: ignore[valid-type]
        target_fields: dict[str, Any] = {
            "arm": (arm_literal, ...),
            "target_xyz": (
                Annotated[list[float], Field(min_length=3, max_length=3)],
                ...,
            ),
            "gripper": (Annotated[float, Field(ge=0.0, le=1.0)] | None, None),
        }
        if spec.dof_mode == "6dof":
            target_fields["target_rpy"] = (
                Annotated[list[float], Field(min_length=3, max_length=3)] | None,
                None,
            )
        arm_target_model = create_model(
            "ArmTarget",
            __module__=ArmTarget.__module__,
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            **target_fields,
        )
        default_steps = spec.resolved_default_max_steps
        max_cap = spec.max_steps_per_move

        class _MultiMoveBase(BaseModel):
            model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

            @model_validator(mode="after")
            def _check_unique_arms(self) -> Any:
                seen: set[str] = set()
                for item in self.targets:  # type: ignore[attr-defined]
                    if item.arm in seen:
                        raise ValueError(
                            f"Duplicate arm {item.arm!r} in coordinated move_to targets"
                        )
                    seen.add(item.arm)
                return self

        bounded_model = create_model(
            "move_toMultiParameters",
            __base__=_MultiMoveBase,
            __module__=__name__,
            targets=(
                Annotated[
                    list[arm_target_model],  # type: ignore[valid-type]
                    Field(
                        min_length=1,
                        max_length=len(spec.arms),
                        description=(
                            "List of per-arm targets "
                            + (
                                "{arm, target_xyz, target_rpy?, gripper?}."
                                if spec.dof_mode == "6dof"
                                else "{arm, target_xyz, gripper?}."
                            )
                        ),
                    ),
                ],
                ...,
            ),
            max_steps=(
                Annotated[
                    int,
                    Field(
                        ge=1,
                        le=max_cap,
                        description=(
                            f"Maximum control steps (default {default_steps}, "
                            f"max {max_cap})."
                        ),
                    ),
                ],
                default_steps,
            ),
        )
        bounded_schema = bounded_model.model_json_schema(
            schema_generator=_ToolJsonSchema
        )
        return decl.wrap(
            input_schema=bounded_schema,
            args_schema=bounded_model,
        )

    def _with_multi_gripper_schema(self, decl: Tool) -> Tool:
        """Tailor multi-arm ``set_gripper`` arm parameter to concrete ``ArmSpec.arms``."""
        assert self._arm is not None
        spec = self._arm.spec
        arm_literal = Literal[spec.arms]  # type: ignore[valid-type]
        arm_list = ", ".join(spec.arms)
        bounded_model = create_model(
            "set_gripperMultiParameters",
            __module__=__name__,
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            gripper=(
                Annotated[
                    float,
                    Field(
                        ge=0.0,
                        le=1.0,
                        description="Normalized gripper opening in ``[0.0, 1.0]`` (0.0 closed, 1.0 open).",
                    ),
                ],
                ...,
            ),
            arm=(
                Annotated[
                    arm_literal,  # type: ignore[valid-type]
                    Field(description=f"Target arm name ({arm_list})."),
                ],
                ...,
            ),
            steps=(
                Annotated[
                    int,
                    Field(
                        ge=1,
                        le=50,
                        description="Control steps to apply the command (default 10).",
                    ),
                ],
                10,
            ),
        )
        bounded_schema = bounded_model.model_json_schema(
            schema_generator=_ToolJsonSchema
        )
        return decl.wrap(
            name="set_gripper",
            input_schema=bounded_schema,
            args_schema=bounded_model,
        )

    def _actuate_gripper_at_rest(
        self,
        *,
        arm_name: str,
        gripper: float,
        max_steps: int,
    ) -> int:
        """Apply explicit gripper actuation when the arm is already at target at step 0."""
        assert self._arm is not None
        if self._arm.is_done() or max_steps <= 0:
            return 0
        self._check_cancelled()
        if self._gripper is not None:
            res = self._gripper.set_gripper(
                gripper, arm=arm_name, steps=min(10, max_steps)
            )
            return int(res.get("steps", 1))
        if isinstance(self._arm, PoseArmDriver):
            self._arm.step_pose(
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                arm=arm_name,
                gripper=gripper,
            )
        else:
            self._arm.step_cartesian(
                np.zeros(3, dtype=np.float64), arm=arm_name, gripper=gripper
            )
        return 1

    def _resolved_convergence(self, *, use_rotation: bool) -> ServoConvergence:
        """Return the active ``ServoConvergence`` from ``ArmSpec`` or safe defaults."""
        assert self._arm is not None
        configured = self._arm.spec.convergence
        if configured is not None:
            if not use_rotation and configured.settle_rot_speed is not None:
                return ServoConvergence(
                    settle_pos_speed=configured.settle_pos_speed,
                    settle_rot_speed=None,
                    stall_steps=configured.stall_steps,
                    stall_pos_progress=configured.stall_pos_progress,
                    stall_rot_progress=configured.stall_rot_progress,
                )
            return configured
        if use_rotation:
            return ServoConvergence(
                stall_steps=8, stall_pos_progress=1e-4, stall_rot_progress=1e-3
            )
        return ServoConvergence(stall_steps=8, stall_pos_progress=1e-4)

    def _run_arm_move(
        self,
        target_xyz: np.ndarray | None,
        *,
        arm_name: str,
        target_rotmat: np.ndarray | None = None,
        target_yaw: float | None = None,
        gripper: float | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        assert self._arm is not None
        if target_xyz is None and target_rotmat is None:
            raise ToolRefusedError(
                "Supply target_xyz, target_rpy, or both for 6-DoF move_to"
            )
        spec = self._arm.spec
        bounded_steps = self._resolve_max_steps(max_steps)
        coords = self._current_coordinates()
        world_xyz = (
            None
            if target_xyz is None
            else (target_xyz if coords is None else coords.world_position(target_xyz))
        )
        world_rotmat = (
            target_rotmat
            if target_rotmat is None or coords is None
            else coords.world_orientation(target_rotmat)
        )
        world_yaw = target_yaw
        if target_yaw is not None and coords is not None:
            if isinstance(target_yaw, (bool, np.bool_)) or not isinstance(
                target_yaw, (int, float, np.number)
            ):
                raise ValueError(
                    f"target_yaw must be a finite number, got {target_yaw!r}"
                )
            if not np.isfinite(float(target_yaw)):
                raise ValueError(
                    f"target_yaw must be a finite number, got {target_yaw!r}"
                )
            base_yaw = float(np.arctan2(coords.rotation[1, 0], coords.rotation[0, 0]))
            world_yaw = wrap_angle_rad(float(target_yaw) + base_yaw)

        # Prefer a single bounded server-side motion intent when the driver supports it.
        if isinstance(self._arm, BoundedMotionDriver) and world_yaw is None:
            self._check_cancelled()
            if world_xyz is None:
                cur_pos, _ = self._arm.get_eef_pose(arm_name)
                resolved_xyz = validate_xyz(cur_pos)
                self._check_cancelled()
            else:
                resolved_xyz = world_xyz
            raw = dict(
                self._arm.execute_move_to(
                    resolved_xyz,
                    arm=arm_name,
                    target_rotmat=world_rotmat,
                    gripper=gripper,
                    max_steps=bounded_steps,
                    position_tol_m=spec.position_tol_m,
                    rotation_tol_rad=spec.rotation_tol_rad,
                    convergence=self._resolved_convergence(
                        use_rotation=world_rotmat is not None
                    ),
                )
            )
            if coords is not None:
                if "final_xyz" in raw and raw["final_xyz"] is not None:
                    raw["final_xyz"] = coords.points(
                        np.asarray(raw["final_xyz"], dtype=np.float64)
                    ).tolist()
                if "final_quat_wxyz" in raw and raw["final_quat_wxyz"] is not None:
                    raw["final_quat_wxyz"] = rotmat_to_wxyz(
                        coords.orientation(quat_to_rotmat(raw["final_quat_wxyz"]))
                    ).tolist()
                raw["frame_version"] = coords.version
            raw.setdefault("action_contract", MOTION_ACTION_CONTRACT)
            return raw

        convergence = self._resolved_convergence(
            use_rotation=world_rotmat is not None or world_yaw is not None
        )
        # Cache last measured rotation so step-0 gripper settling checks avoid extra RPCs.
        last_rot: list[np.ndarray | None] = [None]

        if world_rotmat is not None:
            if not isinstance(self._arm, PoseArmDriver):
                raise TypeError(
                    f"Arm driver {type(self._arm).__name__} declares orientation control "
                    "but does not implement PoseArmDriver.step_pose()"
                )
            pose_driver = self._arm

            def _read_pose() -> tuple[np.ndarray, np.ndarray]:
                pos, rot = pose_driver.get_eef_pose(arm_name)
                if rot is None:
                    raise RuntimeError(
                        f"6-DoF arm {arm_name!r} returned rotation=None from get_eef_pose()"
                    )
                last_rot[0] = rot
                return np.asarray(pos, dtype=np.float64), np.asarray(
                    rot, dtype=np.float64
                )

            def _step_pose(error: np.ndarray, rotvec: np.ndarray) -> None:
                self._check_cancelled()
                pose_driver.step_pose(error, rotvec, arm=arm_name, gripper=gripper)

            servo = servo_move_to(
                world_xyz,
                read_pose=_read_pose,
                rotation=world_rotmat,
                step_towards=_step_pose,
                max_steps=bounded_steps,
                pos_tol=spec.position_tol_m,
                rot_tol=spec.rotation_tol_rad,
                is_done=pose_driver.is_done,
                convergence=convergence,
            )
        elif world_yaw is not None:
            assert world_xyz is not None
            if not isinstance(self._arm, PoseArmDriver):
                raise TypeError(
                    f"Arm driver {type(self._arm).__name__} declares yaw control "
                    "but does not implement PoseArmDriver.step_pose()"
                )
            pose_driver = self._arm
            if isinstance(world_yaw, (bool, np.bool_)) or not isinstance(
                world_yaw, (int, float, np.number)
            ):
                raise ValueError(
                    f"target_yaw must be a finite number, got {target_yaw!r}"
                )
            goal_yaw = float(world_yaw)
            if not np.isfinite(goal_yaw):
                raise ValueError(
                    f"target_yaw must be a finite number, got {target_yaw!r}"
                )

            def _read_pos() -> np.ndarray:
                pos, rot = pose_driver.get_eef_pose(arm_name)
                last_rot[0] = rot
                return np.asarray(pos, dtype=np.float64)

            def _read_yaw_error() -> float | None:
                rot = last_rot[0]
                if rot is None:
                    return None
                cur_yaw = yaw_from_quat_wxyz(rotmat_to_wxyz(rot))
                if cur_yaw is None:
                    return None
                return wrap_angle_rad(goal_yaw - cur_yaw)

            def _step_yaw(error: np.ndarray, yaw_err: float | None) -> None:
                self._check_cancelled()
                rotvec = np.array(
                    [0.0, 0.0, 0.0 if yaw_err is None else float(yaw_err)],
                    dtype=np.float64,
                )
                pose_driver.step_pose(error, rotvec, arm=arm_name, gripper=gripper)

            servo = servo_move_to(
                world_xyz,
                read_position=_read_pos,
                read_yaw_error=_read_yaw_error,
                step_towards=_step_yaw,
                max_steps=bounded_steps,
                pos_tol=spec.position_tol_m,
                yaw_tol=spec.rotation_tol_rad,
                is_done=pose_driver.is_done,
                convergence=convergence,
            )
        else:
            assert world_xyz is not None

            def _read_position() -> np.ndarray:
                pos, _ = self._arm.get_eef_pose(arm_name)
                return np.asarray(pos, dtype=np.float64)

            def _step_towards(error: np.ndarray, _yaw: float | None) -> None:
                self._check_cancelled()
                self._arm.step_cartesian(error, arm=arm_name, gripper=gripper)

            servo = servo_move_to(
                world_xyz,
                read_position=_read_position,
                step_towards=_step_towards,
                max_steps=bounded_steps,
                pos_tol=spec.position_tol_m,
                is_done=self._arm.is_done,
                convergence=convergence,
            )

        steps_used = servo.steps_used
        final_xyz = servo.final_xyz
        distance_m = servo.position_error_m
        status: str = servo.status
        reached = servo.reached
        stop_reason: str | None = servo.stop_reason
        rotation_error_rad = servo.rotation_error_rad
        final_quat_wxyz = servo.final_quat_wxyz
        yaw_error_rad = servo.yaw_error_rad
        # Apply explicit gripper actuation even when already within tolerance at step 0.
        if reached and steps_used == 0 and gripper is not None:
            if self._arm.is_done():
                status = stop_reason = "episode_ended"
                reached = False
            else:
                prev_pos = np.asarray(final_xyz, dtype=np.float64)
                prev_rot = (
                    normalize_rotmat(last_rot[0])
                    if world_rotmat is not None and last_rot[0] is not None
                    else None
                )
                prev_yaw_err = yaw_error_rad
                effective_target_xyz = prev_pos if world_xyz is None else world_xyz
                extra_steps = self._actuate_gripper_at_rest(
                    arm_name=arm_name, gripper=gripper, max_steps=bounded_steps
                )
                if extra_steps > 0:
                    steps_used += extra_steps
                    pos, raw_rot = self._arm.get_eef_pose(arm_name)
                    pos_arr = validate_xyz(pos)
                    final_xyz = pos_arr.tolist()
                    distance_m = float(np.linalg.norm(effective_target_xyz - pos_arr))
                    orient_ok = True
                    cur_rot: np.ndarray | None = None
                    if world_rotmat is not None:
                        if raw_rot is None:
                            raise RuntimeError(
                                f"6-DoF arm {arm_name!r} returned rotation=None from get_eef_pose()"
                            )
                        cur_rot = normalize_rotmat(raw_rot)
                        rotation_error_rad = float(
                            np.linalg.norm(rotmat_to_rotvec(world_rotmat @ cur_rot.T))
                        )
                        final_quat_wxyz = rotmat_to_wxyz(cur_rot).tolist()
                        orient_ok = rotation_error_rad < spec.rotation_tol_rad
                    elif world_yaw is not None:
                        if raw_rot is None:
                            yaw_error_rad = None
                            orient_ok = False
                        else:
                            cur_yaw = yaw_from_quat_wxyz(rotmat_to_wxyz(raw_rot))
                            if cur_yaw is None:
                                yaw_error_rad = None
                                orient_ok = False
                            else:
                                yaw_error_rad = wrap_angle_rad(
                                    float(world_yaw) - cur_yaw
                                )
                                orient_ok = abs(yaw_error_rad) < spec.rotation_tol_rad
                    pos_settled = (
                        convergence.settle_pos_speed is None
                        or (float(np.linalg.norm(pos_arr - prev_pos)) / extra_steps)
                        < convergence.settle_pos_speed
                    )
                    rot_settled = True
                    if convergence.settle_rot_speed is not None:
                        if (
                            world_rotmat is not None
                            and prev_rot is not None
                            and cur_rot is not None
                        ):
                            rot_delta = float(
                                np.linalg.norm(rotmat_to_rotvec(cur_rot @ prev_rot.T))
                            )
                            rot_settled = (
                                rot_delta / extra_steps
                            ) < convergence.settle_rot_speed
                        elif (
                            world_yaw is not None
                            and prev_yaw_err is not None
                            and yaw_error_rad is not None
                        ):
                            yaw_delta = abs(
                                wrap_angle_rad(yaw_error_rad - prev_yaw_err)
                            )
                            rot_settled = (
                                yaw_delta / extra_steps
                            ) < convergence.settle_rot_speed
                    reached = (
                        distance_m < spec.position_tol_m
                        and orient_ok
                        and pos_settled
                        and rot_settled
                    )
                    if not reached:
                        if world_yaw is not None and yaw_error_rad is None:
                            status = stop_reason = "degenerate_orientation"
                        elif self._arm.is_done():
                            status = stop_reason = "episode_ended"
                        else:
                            status = "not_reached"
                            stop_reason = (
                                "max_steps"
                                if steps_used >= bounded_steps
                                else "gripper_drift"
                            )
                else:
                    reached = False
                    if self._arm.is_done():
                        status = stop_reason = "episode_ended"
                    else:
                        status = "not_reached"
                        stop_reason = "gripper_not_actuated"

        if coords is not None:
            final_xyz = coords.points(np.asarray(final_xyz, dtype=np.float64)).tolist()
            if final_quat_wxyz is not None:
                final_quat_wxyz = rotmat_to_wxyz(
                    coords.orientation(quat_to_rotmat(final_quat_wxyz))
                ).tolist()

        payload: dict[str, Any] = {
            "status": status,
            "reached": reached,
            "final_xyz": final_xyz,
            "distance_m": round(distance_m, 5),
            "steps": steps_used,
            "stop_reason": stop_reason,
            "action_contract": MOTION_ACTION_CONTRACT,
        }
        if coords is not None:
            payload["frame_version"] = coords.version
        if rotation_error_rad is not None:
            payload["rotation_error_rad"] = round(rotation_error_rad, 5)
        if final_quat_wxyz is not None:
            payload["final_quat_wxyz"] = final_quat_wxyz
        if yaw_error_rad is not None:
            payload["yaw_error_rad"] = round(yaw_error_rad, 5)
        return payload

    def _run_coordinated_move(
        self,
        targets: Sequence[ArmTarget],
        *,
        max_steps: int | None,
    ) -> dict[str, Any]:
        assert self._arm is not None
        assert isinstance(self._arm, CoordinatedArmDriver)
        if not targets:
            raise ValueError("targets must contain at least one arm target")
        spec = self._arm.spec
        bounded_steps = self._resolve_max_steps(max_steps)
        coords = self._current_coordinates()
        seen_arms: set[str] = set()
        parsed: dict[str, tuple[np.ndarray, np.ndarray | None, float | None]] = {}
        for item in targets:
            arm_name = self._resolved_arm_name(item.arm)
            if arm_name in seen_arms:
                raise ToolRefusedError(
                    f"Duplicate arm {arm_name!r} in coordinated move_to targets"
                )
            seen_arms.add(arm_name)
            goal_xyz = validate_xyz(item.target_xyz)
            if coords is not None:
                goal_xyz = coords.world_position(goal_xyz)
            goal_rot: np.ndarray | None = None
            if item.target_rpy is not None:
                if spec.dof_mode != "6dof":
                    raise ToolRefusedError(
                        f"target_rpy is only supported when dof_mode='6dof', got {spec.dof_mode!r}"
                    )
                goal_rot = rpy_to_rotmat(item.target_rpy)
                if coords is not None:
                    goal_rot = coords.world_orientation(goal_rot)
            parsed[arm_name] = (goal_xyz, goal_rot, item.gripper)

        coordinated: CoordinatedArmDriver = self._arm

        has_rotation = any(goal_rot is not None for _, goal_rot, _ in parsed.values())
        convergence = self._resolved_convergence(use_rotation=has_rotation)
        stall_window = convergence.stall_steps
        arm_history: dict[str, deque[tuple[float, float]]] | None = (
            {arm_name: deque(maxlen=stall_window) for arm_name in parsed}
            if stall_window is not None
            else None
        )
        prev_poses: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        steps_used = 0
        stop_reason: str | None = None
        status = "reached"
        arm_errors: dict[str, tuple[np.ndarray, float, float, np.ndarray | None]] = {}

        while True:
            all_reached = True
            arm_reached: dict[str, bool] = {}
            step_cmds: dict[
                str, tuple[np.ndarray, np.ndarray | None, float | None]
            ] = {}
            for arm_name, (goal_xyz, goal_rot, grip) in parsed.items():
                raw_pos, raw_rot = self._arm.get_eef_pose(arm_name)
                pos = validate_xyz(raw_pos)
                pos_err = goal_xyz - pos
                dist = float(np.linalg.norm(pos_err))
                rotvec: np.ndarray | None = None
                rot_err = 0.0
                cur_rot: np.ndarray | None = None
                if goal_rot is not None:
                    if raw_rot is None:
                        raise RuntimeError(
                            f"6-DoF arm {arm_name!r} returned rotation=None from get_eef_pose()"
                        )
                    cur_rot = normalize_rotmat(raw_rot)
                    rotvec = rotmat_to_rotvec(goal_rot @ cur_rot.T)
                    rot_err = float(np.linalg.norm(rotvec))
                arm_errors[arm_name] = (pos, dist, rot_err, cur_rot)
                prev_pos, prev_rot = prev_poses.get(arm_name, (None, None))
                pos_settled = (
                    convergence.settle_pos_speed is None
                    or prev_pos is None
                    or float(np.linalg.norm(pos - prev_pos))
                    < convergence.settle_pos_speed
                )
                rot_settled = (
                    convergence.settle_rot_speed is None
                    or goal_rot is None
                    or prev_rot is None
                    or cur_rot is None
                    or float(np.linalg.norm(rotmat_to_rotvec(cur_rot @ prev_rot.T)))
                    < convergence.settle_rot_speed
                )
                reached_this = (
                    dist < spec.position_tol_m
                    and (goal_rot is None or rot_err < spec.rotation_tol_rad)
                    and pos_settled
                    and rot_settled
                )
                arm_reached[arm_name] = reached_this
                if not reached_this:
                    all_reached = False
                step_cmds[arm_name] = (pos_err, rotvec, grip)

            if all_reached:
                status = "reached"
                break
            if self._arm.is_done():
                status = stop_reason = "episode_ended"
                break
            if steps_used >= bounded_steps:
                status, stop_reason = "not_reached", "max_steps"
                break
            # Track per-arm stall windows independently and clear whenever an arm
            # is within tolerance so an already-reached arm that drifts later gets
            # a full recovery window instead of comparing against an old 0.0 error.
            if arm_history is not None:
                assert stall_window is not None
                unreached_arms: list[tuple[str, float, float]] = []
                for arm_name, (_, dist, rot_err, _) in arm_errors.items():
                    if arm_reached[arm_name]:
                        arm_history[arm_name].clear()
                    else:
                        unreached_arms.append((arm_name, dist, rot_err))
                all_unreached_stalled = bool(unreached_arms)
                for arm_name, dist, rot_err in unreached_arms:
                    hist = arm_history[arm_name]
                    if len(hist) < stall_window:
                        all_unreached_stalled = False
                        break
                    old_dist, old_rot = hist[0]
                    if (
                        old_dist - dist > convergence.stall_pos_progress
                        or old_rot - rot_err > convergence.stall_rot_progress
                    ):
                        all_unreached_stalled = False
                        break
                if all_unreached_stalled:
                    status, stop_reason = "not_reached", "stalled"
                    break
                for arm_name, dist, rot_err in unreached_arms:
                    arm_history[arm_name].append((dist, rot_err))

            if (
                convergence.settle_pos_speed is not None
                or convergence.settle_rot_speed is not None
            ):
                for arm_name, (pos, _, _, cur_rot) in arm_errors.items():
                    prev_poses[arm_name] = (pos.copy(), cur_rot)

            self._check_cancelled()
            coordinated.step_arms(step_cmds)
            steps_used += 1

        # Apply explicit grippers if all participating arms were already at target at step 0.
        if (
            status == "reached"
            and steps_used == 0
            and any(g is not None for _, _, g in parsed.values())
        ):
            if self._arm.is_done():
                status = stop_reason = "episode_ended"
            elif bounded_steps > 0:
                pre_gripper_poses = {
                    arm_name: (pos.copy(), cur_rot)
                    for arm_name, (pos, _, _, cur_rot) in arm_errors.items()
                }
                self._check_cancelled()
                coordinated.step_arms(
                    {
                        arm_name: (
                            np.zeros(3, dtype=np.float64),
                            np.zeros(3, dtype=np.float64)
                            if goal_rot is not None
                            else None,
                            grip,
                        )
                        for arm_name, (_, goal_rot, grip) in parsed.items()
                    }
                )
                steps_used += 1
                still_reached = True
                for arm_name, (goal_xyz, goal_rot, _) in parsed.items():
                    raw_pos, raw_rot = self._arm.get_eef_pose(arm_name)
                    pos = validate_xyz(raw_pos)
                    dist = float(np.linalg.norm(goal_xyz - pos))
                    rot_err = 0.0
                    cur_rot = None
                    if goal_rot is not None:
                        if raw_rot is None:
                            raise RuntimeError(
                                f"6-DoF arm {arm_name!r} returned rotation=None from get_eef_pose()"
                            )
                        cur_rot = normalize_rotmat(raw_rot)
                        rot_err = float(
                            np.linalg.norm(rotmat_to_rotvec(goal_rot @ cur_rot.T))
                        )
                    arm_errors[arm_name] = (pos, dist, rot_err, cur_rot)
                    prev_pos, prev_rot = pre_gripper_poses[arm_name]
                    pos_settled = (
                        convergence.settle_pos_speed is None
                        or float(np.linalg.norm(pos - prev_pos))
                        < convergence.settle_pos_speed
                    )
                    rot_settled = (
                        convergence.settle_rot_speed is None
                        or goal_rot is None
                        or prev_rot is None
                        or cur_rot is None
                        or float(np.linalg.norm(rotmat_to_rotvec(cur_rot @ prev_rot.T)))
                        < convergence.settle_rot_speed
                    )
                    if (
                        dist >= spec.position_tol_m
                        or (goal_rot is not None and rot_err >= spec.rotation_tol_rad)
                        or not pos_settled
                        or not rot_settled
                    ):
                        still_reached = False
                if not still_reached:
                    if self._arm.is_done():
                        status = stop_reason = "episode_ended"
                    else:
                        status = "not_reached"
                        stop_reason = (
                            "max_steps"
                            if steps_used >= bounded_steps
                            else "gripper_drift"
                        )

        arms_summary: dict[str, dict[str, Any]] = {}
        for arm_name, (pos, dist, rot_err, cur_rot) in arm_errors.items():
            out_pos = pos if coords is None else coords.points(pos)
            entry: dict[str, Any] = {
                "final_xyz": out_pos.tolist(),
                "distance_m": round(dist, 5),
            }
            if cur_rot is not None:
                out_rot = cur_rot if coords is None else coords.orientation(cur_rot)
                entry["rotation_error_rad"] = round(rot_err, 5)
                entry["final_quat_wxyz"] = rotmat_to_wxyz(out_rot).tolist()
            arms_summary[arm_name] = entry

        out_payload: dict[str, Any] = {
            "status": status,
            "reached": status == "reached",
            "arms": arms_summary,
            "steps": steps_used,
            "stop_reason": stop_reason,
            "action_contract": MOTION_ACTION_CONTRACT,
        }
        if coords is not None:
            out_payload["frame_version"] = coords.version
        return out_payload

    def tools(self) -> Sequence[Tool]:
        """Return motion tools matching the supplied capability drivers and ``ArmSpec``."""
        items: list[Tool] = []
        if self._arm is not None:
            if self._is_multi_arm:
                items.append(
                    self._with_multi_arm_schema(
                        self.move_to_multi.wrap(
                            name="move_to",
                            description=self._move_to_description(
                                self.move_to_multi.description, multi_arm=True
                            ),
                        )
                    )
                )
            elif self._arm.spec.dof_mode == "6dof":
                items.append(
                    self._with_step_bounds(
                        self.move_to_6dof.wrap(
                            name="move_to",
                            description=self._move_to_description(
                                self.move_to_6dof.description
                            ),
                        ),
                        base_model=_SixDofMoveBase,
                    )
                )
                if self._include_move_delta:
                    items.append(
                        self._with_step_bounds(
                            self.move_delta_6dof.wrap(
                                name="move_delta",
                                description=self._move_to_description(
                                    self.move_delta_6dof.description
                                ),
                            )
                        )
                    )
            elif self._arm.spec.dof_mode == "yaw_only":
                items.append(
                    self._with_step_bounds(
                        self.move_to_yaw.wrap(
                            name="move_to",
                            description=self._move_to_description(
                                self.move_to_yaw.description
                            ),
                        )
                    )
                )
                if self._include_move_delta:
                    items.append(
                        self._with_step_bounds(
                            self.move_delta.wrap(
                                description=self._move_to_description(
                                    self.move_delta.description,
                                    dof_mode_override="3dof",
                                )
                            )
                        )
                    )
            else:
                items.append(
                    self._with_step_bounds(
                        self.move_to.wrap(
                            description=self._move_to_description(
                                self.move_to.description
                            )
                        )
                    )
                )
                if self._include_move_delta:
                    items.append(
                        self._with_step_bounds(
                            self.move_delta.wrap(
                                description=self._move_to_description(
                                    self.move_delta.description,
                                    dof_mode_override="3dof",
                                )
                            )
                        )
                    )
        if self._gripper is not None:
            if self._is_multi_arm:
                items.append(self._with_multi_gripper_schema(self.set_gripper_multi))
            else:
                items.append(self.set_gripper)
        return tuple(items)

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_to(
        self,
        target_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None,
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Move the end effector to world position ``target_xyz`` in metres via closed-loop servo.

        Args:
            target_xyz: Target world ``[x, y, z]`` coordinates in SI metres.
            gripper: Optional normalized gripper target in ``[0.0, 1.0]`` (0.0 closed, 1.0 open); omit to hold current grip.
            max_steps: Maximum servo steps (default 100).
        """
        assert self._arm is not None
        arm_name = self._resolved_arm_name()
        target = validate_xyz(target_xyz)
        return ToolResult(
            data=self._run_arm_move(
                target, arm_name=arm_name, gripper=gripper, max_steps=max_steps
            )
        )

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_to_6dof(
        self,
        target_xyz: Annotated[list[float], Field(min_length=3, max_length=3)]
        | None = None,
        target_rpy: Annotated[list[float], Field(min_length=3, max_length=3)]
        | None = None,
        gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None,
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Move the end effector to world pose ``(target_xyz, target_rpy)`` in SI metres and radians.

        Supply ``target_xyz``, ``target_rpy``, or both; omitting ``target_xyz``
        holds the current world position while rotating to ``target_rpy``.

        Args:
            target_xyz: Optional target world ``[x, y, z]`` coordinates in SI metres; omit to hold current position.
            target_rpy: Optional fixed-axis ``[roll, pitch, yaw]`` orientation in radians; omit for position-only move.
            gripper: Optional normalized gripper target in ``[0.0, 1.0]`` (0.0 closed, 1.0 open); omit to hold current grip.
            max_steps: Maximum servo steps (default 100).
        """
        assert self._arm is not None
        if target_xyz is None and target_rpy is None:
            raise ToolRefusedError(
                "Supply target_xyz, target_rpy, or both for 6-DoF move_to"
            )
        arm_name = self._resolved_arm_name()
        target = None if target_xyz is None else validate_xyz(target_xyz)
        goal_rot = None if target_rpy is None else rpy_to_rotmat(target_rpy)
        return ToolResult(
            data=self._run_arm_move(
                target,
                arm_name=arm_name,
                target_rotmat=goal_rot,
                gripper=gripper,
                max_steps=max_steps,
            )
        )

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_to_yaw(
        self,
        target_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        target_yaw: FiniteFloat | None = None,
        gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None,
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Move the end effector to world position ``target_xyz`` and optional ``target_yaw`` radians.

        Args:
            target_xyz: Target world ``[x, y, z]`` coordinates in SI metres.
            target_yaw: Optional world yaw angle in radians; omit for position-only move.
            gripper: Optional normalized gripper target in ``[0.0, 1.0]`` (0.0 closed, 1.0 open); omit to hold current grip.
            max_steps: Maximum servo steps (default 100).
        """
        assert self._arm is not None
        arm_name = self._resolved_arm_name()
        target = validate_xyz(target_xyz)
        return ToolResult(
            data=self._run_arm_move(
                target,
                arm_name=arm_name,
                target_yaw=target_yaw,
                gripper=gripper,
                max_steps=max_steps,
            )
        )

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_to_multi(
        self,
        targets: Annotated[list[ArmTarget], Field(min_length=1)],
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Move one or more arms synchronously on the same control timeline under one robot lock.

        Args:
            targets: List of per-arm targets ``{arm, target_xyz, target_rpy?, gripper?}``.
            max_steps: Maximum synchronized control steps (default 100).
        """
        parsed = [
            item
            if isinstance(item, ArmTarget)
            else ArmTarget.model_validate(
                item.model_dump() if isinstance(item, BaseModel) else item
            )
            for item in targets
        ]
        return ToolResult(data=self._run_coordinated_move(parsed, max_steps=max_steps))

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_delta(
        self,
        delta_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None,
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Apply a relative Cartesian end-effector displacement ``delta_xyz`` in metres via closed-loop servo.

        Args:
            delta_xyz: Relative ``[dx, dy, dz]`` displacement in SI metres.
            gripper: Optional normalized gripper target in ``[0.0, 1.0]`` (0.0 closed, 1.0 open); omit to hold current grip.
            max_steps: Maximum servo steps (default 100).
        """
        assert self._arm is not None
        arm_name = self._resolved_arm_name()
        delta = validate_xyz(delta_xyz)
        current_pos, _ = self._arm.get_eef_pose(arm_name)
        coords = self._current_coordinates()
        base_pos = (
            validate_xyz(current_pos)
            if coords is None
            else coords.points(validate_xyz(current_pos))
        )
        target = base_pos + delta
        data = self._run_arm_move(
            target, arm_name=arm_name, gripper=gripper, max_steps=max_steps
        )
        data["delta_xyz"] = delta.tolist()
        return ToolResult(data=data)

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def move_delta_6dof(
        self,
        delta_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        delta_rpy: Annotated[list[float], Field(min_length=3, max_length=3)]
        | None = None,
        gripper: Annotated[float, Field(ge=0.0, le=1.0)] | None = None,
        max_steps: Annotated[int, Field(ge=1, le=200)] | None = None,
    ) -> ToolResult:
        """Apply a relative 6-DoF Cartesian pose displacement in SI metres and radians.

        Args:
            delta_xyz: Relative ``[dx, dy, dz]`` displacement in SI metres.
            delta_rpy: Optional relative ``[droll, dpitch, dyaw]`` rotation in radians.
            gripper: Optional normalized gripper target in ``[0.0, 1.0]`` (0.0 closed, 1.0 open); omit to hold current grip.
            max_steps: Maximum servo steps (default 100).
        """
        assert self._arm is not None
        arm_name = self._resolved_arm_name()
        delta = validate_xyz(delta_xyz)
        current_pos, current_rot = self._arm.get_eef_pose(arm_name)
        coords = self._current_coordinates()
        base_pos = (
            validate_xyz(current_pos)
            if coords is None
            else coords.points(validate_xyz(current_pos))
        )
        target = base_pos + delta
        goal_rot: np.ndarray | None = None
        if delta_rpy is not None:
            if current_rot is None:
                raise RuntimeError(
                    f"6-DoF arm {arm_name!r} returned rotation=None from get_eef_pose()"
                )
            base_rot = (
                normalize_rotmat(current_rot)
                if coords is None
                else coords.orientation(normalize_rotmat(current_rot))
            )
            goal_rot = rpy_to_rotmat(delta_rpy) @ base_rot
        data = self._run_arm_move(
            target,
            arm_name=arm_name,
            target_rotmat=goal_rot,
            gripper=gripper,
            max_steps=max_steps,
        )
        data["delta_xyz"] = delta.tolist()
        if delta_rpy is not None:
            data["delta_rpy"] = [float(v) for v in delta_rpy]
        return ToolResult(data=data)

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def set_gripper(
        self,
        gripper: Annotated[float, Field(ge=0.0, le=1.0)],
        steps: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> ToolResult:
        """Command the gripper opening and hold for ``steps`` control steps.

        Returns ``tool_result`` with ``steps``, ``gripper_opening``, and ``action_contract``.

        Args:
            gripper: Normalized gripper opening in ``[0.0, 1.0]`` (0.0 closed, 1.0 open).
            steps: Control steps to apply the command (default 10).
        """
        assert self._gripper is not None
        self._check_cancelled()
        arm_name = self._resolved_arm_name()
        data = dict(self._gripper.set_gripper(gripper, arm=arm_name, steps=steps))
        data.setdefault("action_contract", MOTION_ACTION_CONTRACT)
        return ToolResult(data=data)

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract=MOTION_ACTION_CONTRACT,
    )
    def set_gripper_multi(
        self,
        gripper: Annotated[float, Field(ge=0.0, le=1.0)],
        arm: Annotated[str, Field(min_length=1, max_length=64)],
        steps: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> ToolResult:
        """Command one arm's gripper opening and hold for ``steps`` control steps.

        Returns ``tool_result`` with ``arm``, ``steps``, ``gripper_opening``, and ``action_contract``.

        Args:
            gripper: Normalized gripper opening in ``[0.0, 1.0]`` (0.0 closed, 1.0 open).
            arm: Target arm name from ``ArmSpec.arms``.
            steps: Control steps to apply the command (default 10).
        """
        assert self._gripper is not None
        self._check_cancelled()
        arm_name = self._resolved_arm_name(arm)
        data = dict(self._gripper.set_gripper(gripper, arm=arm_name, steps=steps))
        data["arm"] = arm_name
        data.setdefault("action_contract", MOTION_ACTION_CONTRACT)
        return ToolResult(data=data)
