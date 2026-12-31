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

"""Composable multi-step batch action provider (``execute_actions``) over ``ArmDriver``."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from rpent.spatial.orientation import rotmat_to_rpy, rpy_to_rotmat
from rpent.tools.base import Tool, ToolResult, _ToolJsonSchema, tool
from rpent.tools.execution import ToolCancelled
from rpent.tools.motion import ServoConvergence, servo_move_to
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    ArmDriver,
    BoundedMotionDriver,
    GripperDriver,
    PoseArmDriver,
    RobotSnapshot,
)
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.spatial.calibration import Coordinates
    from rpent.tools.robot.observation import ObservationToolProvider

logger = get_logger(__name__)

__all__ = [
    "DEFAULT_BATCH_CONVERGENCE",
    "ArmGripper",
    "ArmMove",
    "BatchMotionToolProvider",
    "GripperAction",
    "MoveAction",
    "PositionMoveAction",
]

DEFAULT_BATCH_CONVERGENCE = ServoConvergence(
    settle_pos_speed=0.001,
    settle_rot_speed=0.005,
    stall_steps=15,
    stall_pos_progress=0.002,
    stall_rot_progress=0.01,
)

_GRIPPER_CONTINUE_REASONS = frozenset({"blocked", "opening_differs", "binary_gripper"})


class PositionMoveAction(BaseModel):
    """Cartesian 3-DoF position move in SI metres."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    action: Literal["move_to"] = Field(description="Move the end effector.")
    xyz: Annotated[list[float], Field(min_length=3, max_length=3)] = Field(
        description="Target grasp TCP [x, y, z] in metres."
    )


class MoveAction(BaseModel):
    """One absolute grasp TCP target; omitted parts keep measured values."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "anyOf": [
                {"required": ["xyz"], "properties": {"xyz": {"type": "array"}}},
                {
                    "required": ["orientation_rpy"],
                    "properties": {"orientation_rpy": {"type": "array"}},
                },
            ]
        },
    )

    action: Literal["move_to"]
    xyz: Annotated[list[float], Field(min_length=3, max_length=3)] | None = Field(
        default=None,
        description="Absolute grasp TCP xyz in the selected general frame, metres.",
    )
    orientation_rpy: (
        Annotated[list[float], Field(min_length=3, max_length=3)] | None
    ) = Field(
        default=None,
        description="Absolute grasp TCP fixed-axis XYZ roll,pitch,yaw, radians; Rz@Ry@Rx.",
    )

    @model_validator(mode="after")
    def _require_target(self) -> MoveAction:
        if self.xyz is None and self.orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        return self


class GripperAction(BaseModel):
    """One normalized gripper target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    action: Literal["set_gripper"]
    opening: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="0 closed, 1 fully open; contact is not proof of grasp.",
        ),
    ]


class ArmMove(MoveAction):
    arm: Literal["left", "right"]


class ArmGripper(GripperAction):
    arm: Literal["left", "right"]


def _clean_round(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded


def _stop_reason(action_name: str, data: Mapping[str, Any]) -> str | None:
    if data.get("terminated"):
        return "terminated"
    if data.get("truncated"):
        return "truncated"
    reason = data.get("reason")
    if data.get("status") == "error":
        return str(data.get("error") or reason or "error")
    if data.get("status") != "reached":
        if action_name == "set_gripper" and reason in _GRIPPER_CONTINUE_REASONS:
            return None
        return str(reason or data.get("error") or data.get("status") or "not_reached")
    return None


def _measured_opening(
    command: Mapping[str, Any], data: Mapping[str, Any]
) -> float | None:
    """Resolve the measured gripper opening from action/state feedback (never the command)."""
    for key in ("opening", "gripper_opening"):
        val = data.get(key)
        if val is not None:
            return float(val)
    arm_name = command.get("arm")
    if isinstance(arm_name, str):
        arm_state = data.get(arm_name)
        if isinstance(arm_state, Mapping):
            for key in ("opening", "gripper_opening"):
                val = arm_state.get(key)
                if val is not None:
                    return float(val)
    return None


def _compact_item_result(
    index: int,
    action_name: str,
    command: Mapping[str, Any],
    data: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "index": index,
        "action": action_name,
        "status": data.get("status", "ok"),
        "step": step,
    }
    if "arm" in command:
        out["arm"] = command["arm"]
    for key in (
        "reason",
        "error",
        "state_stale",
        "position_error_m",
        "rotation_error_rad",
        "opening_error",
        "steps",
        "env_steps",
        "grasp_status",
    ):
        if key in data and data[key] is not None:
            out[key] = data[key]
    if action_name == "set_gripper" or "grasp_status" in data:
        measured = _measured_opening(command, data)
        if measured is not None:
            out["opening"] = measured
    return out


class BatchMotionToolProvider(BaseToolProvider):
    """Expose ordered 1..K multi-step ``execute_actions`` over ``ArmDriver`` / ``GripperDriver``.

    Operates strictly in SI metres with ``observation_mode="none"`` so camera
    frames are only rendered when ``observe`` explicitly requests ``"all"`` or
    a camera name at the end of the batch.
    """

    def __init__(
        self,
        *,
        arm: ArmDriver,
        gripper: GripperDriver | None = None,
        observation: ObservationToolProvider | None = None,
        coordinates: Callable[[], Coordinates | None] | None = None,
        convergence: ServoConvergence | None = None,
        max_actions: int = 4,
        max_steps: int | None = None,
        gripper_steps: int = 10,
        cameras: Sequence[str] = (),
        check_cancelled: Callable[[], None] = lambda: None,
        state_fn: Callable[[], Mapping[str, Any]] | None = None,
        extra_actions: Sequence[
            tuple[type[BaseModel], Callable[[BaseModel], dict[str, Any] | ToolResult]]
        ] = (),
    ) -> None:
        super().__init__("robot.batch_motion")
        if isinstance(max_actions, bool) or max_actions < 1:
            raise ValueError(f"max_actions must be positive, got {max_actions!r}")
        if arm.spec.dof_mode == "yaw_only":
            raise TypeError(
                f"Arm driver {type(arm).__name__} declares dof_mode='yaw_only', "
                "which BatchMotionToolProvider does not support"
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
        self._observation = observation
        self._coordinates = coordinates
        self._convergence = (
            convergence
            if convergence is not None
            else (
                arm.spec.convergence
                if arm.spec.convergence is not None
                else DEFAULT_BATCH_CONVERGENCE
            )
        )
        self._max_actions = int(max_actions)
        self._max_steps = (
            arm.spec.resolved_default_max_steps if max_steps is None else int(max_steps)
        )
        self._gripper_steps = int(gripper_steps)
        self._cameras = tuple(cameras)
        self._check_cancelled = check_cancelled
        self._state_fn = state_fn
        self._extra_handlers: dict[
            str, Callable[[BaseModel], dict[str, Any] | ToolResult]
        ] = {}
        self._action_models = self._resolve_action_models(extra_actions)

    def _resolve_action_models(
        self,
        extra_actions: Sequence[
            tuple[type[BaseModel], Callable[[BaseModel], dict[str, Any] | ToolResult]]
        ],
    ) -> tuple[type[BaseModel], ...]:
        arms = self._arm.spec.arms
        multi_arm = len(arms) > 1
        models: list[type[BaseModel]] = []
        if multi_arm and set(arms) == {"left", "right"}:
            if self._arm.spec.dof_mode == "3dof":
                models.append(
                    create_model(
                        "ArmPositionMove",
                        __base__=PositionMoveAction,
                        arm=(Literal["left", "right"], ...),
                    )
                )
            else:
                models.append(ArmMove)
            if self._gripper is not None:
                models.append(ArmGripper)
        elif multi_arm:
            arm_literal = Literal[arms]  # type: ignore[valid-type]
            move_base = (
                PositionMoveAction if self._arm.spec.dof_mode == "3dof" else MoveAction
            )
            models.append(
                create_model(
                    "MultiArmMove",
                    __base__=move_base,
                    arm=(arm_literal, Field(description="Target arm name.")),
                )
            )
            if self._gripper is not None:
                models.append(
                    create_model(
                        "MultiArmGripper",
                        __base__=GripperAction,
                        arm=(arm_literal, Field(description="Target arm name.")),
                    )
                )
        else:
            models.append(
                PositionMoveAction if self._arm.spec.dof_mode == "3dof" else MoveAction
            )
            if self._gripper is not None:
                models.append(GripperAction)

        for model_cls, handler in extra_actions:
            action_field = model_cls.model_fields.get("action")
            if action_field is None or action_field.annotation is None:
                raise ValueError(
                    f"Extra action model {model_cls.__name__} must declare a Literal action field"
                )
            literals = get_args(action_field.annotation)
            if len(literals) != 1 or not isinstance(literals[0], str):
                raise ValueError(
                    f"Extra action model {model_cls.__name__}.action must be a single string Literal"
                )
            self._extra_handlers[literals[0]] = handler
            models.append(model_cls)
        return tuple(models)

    def _current_coordinates(self) -> Coordinates | None:
        return None if self._coordinates is None else self._coordinates()

    def _resolved_convergence(self, *, use_rotation: bool) -> ServoConvergence:
        if not use_rotation and self._convergence.settle_rot_speed is not None:
            return ServoConvergence(
                settle_pos_speed=self._convergence.settle_pos_speed,
                settle_rot_speed=None,
                stall_steps=self._convergence.stall_steps,
                stall_pos_progress=self._convergence.stall_pos_progress,
                stall_rot_progress=self._convergence.stall_rot_progress,
            )
        return self._convergence

    def _run_move(self, command: Mapping[str, Any]) -> dict[str, Any]:
        if self._arm.is_done():
            return {"status": "error", "error": "episode_ended"}
        arm_name = str(command.get("arm") or self._arm.spec.arms[0])
        raw_xyz = command.get("xyz")
        raw_rpy = command.get("orientation_rpy")
        coords = self._current_coordinates()

        if self._arm.spec.dof_mode == "3dof":
            if raw_rpy is not None:
                return {
                    "status": "error",
                    "error": "Arm does not support 6-DoF orientation_rpy",
                }
            if raw_xyz is None:
                return {"status": "error", "error": "3-DoF move_to requires xyz"}
            target_xyz = (
                np.asarray(raw_xyz, dtype=np.float64)
                if coords is None
                else coords.world_position(raw_xyz)
            )
            pos_conv = self._resolved_convergence(use_rotation=False)
            if isinstance(self._arm, BoundedMotionDriver):
                self._check_cancelled()
                bounded = self._arm.execute_move_to(
                    target_xyz,
                    arm=arm_name,
                    max_steps=self._max_steps,
                    position_tol_m=self._arm.spec.position_tol_m,
                    convergence=pos_conv,
                )
                return self._normalize_bounded_result(bounded)

            def read_pos() -> np.ndarray:
                pos, _ = self._arm.get_eef_pose(arm_name)
                return np.asarray(pos, dtype=np.float64)

            def step_pos(error: np.ndarray, _yaw: float | None) -> None:
                self._check_cancelled()
                self._arm.step_cartesian(error, arm=arm_name)

            outcome = servo_move_to(
                target_xyz,
                read_position=read_pos,
                step_towards=step_pos,
                max_steps=self._max_steps,
                pos_tol=self._arm.spec.position_tol_m,
                is_done=self._arm.is_done,
                convergence=pos_conv,
            )
            return self._servo_outcome_to_dict(outcome)

        target_xyz = (
            None
            if raw_xyz is None
            else (
                np.asarray(raw_xyz, dtype=np.float64)
                if coords is None
                else coords.world_position(raw_xyz)
            )
        )
        target_rot = (
            None
            if raw_rpy is None
            else (
                rpy_to_rotmat(raw_rpy)
                if coords is None
                else coords.world_orientation(rpy_to_rotmat(raw_rpy))
            )
        )
        if isinstance(self._arm, BoundedMotionDriver):
            self._check_cancelled()
            if target_xyz is None:
                resolved_xyz = np.asarray(
                    self._arm.get_eef_pose(arm_name)[0], dtype=np.float64
                )
                self._check_cancelled()
            else:
                resolved_xyz = target_xyz
            bounded = self._arm.execute_move_to(
                resolved_xyz,
                arm=arm_name,
                target_rotmat=target_rot,
                max_steps=self._max_steps,
                position_tol_m=self._arm.spec.position_tol_m,
                rotation_tol_rad=self._arm.spec.rotation_tol_rad,
                convergence=self._resolved_convergence(
                    use_rotation=target_rot is not None
                ),
            )
            return self._normalize_bounded_result(bounded)

        if not isinstance(self._arm, PoseArmDriver):
            raise TypeError(
                f"Arm driver {type(self._arm).__name__} declares {self._arm.spec.dof_mode} "
                "but does not implement PoseArmDriver"
            )
        pose_driver = self._arm

        def read_pose() -> tuple[np.ndarray, np.ndarray]:
            pos, rot = pose_driver.get_eef_pose(arm_name)
            if rot is None:
                raise RuntimeError(
                    f"PoseArmDriver {arm_name!r} returned rotation=None from get_eef_pose()"
                )
            return np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)

        def step_pose(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
            self._check_cancelled()
            pose_driver.step_pose(pos_err, rot_err, arm=arm_name)

        outcome = servo_move_to(
            target_xyz,
            read_pose=read_pose,
            rotation=target_rot,
            step_towards=step_pose,
            max_steps=self._max_steps,
            pos_tol=pose_driver.spec.position_tol_m,
            rot_tol=pose_driver.spec.rotation_tol_rad,
            is_done=pose_driver.is_done,
            convergence=self._convergence,
        )
        return self._servo_outcome_to_dict(outcome)

    def _servo_outcome_to_dict(self, outcome: Any) -> dict[str, Any]:
        spec = self._arm.spec
        within = outcome.position_error_m < spec.position_tol_m and (
            outcome.rotation_error_rad is None
            or outcome.rotation_error_rad < spec.rotation_tol_rad
        )
        if outcome.reached or (
            within and outcome.stop_reason in ("stalled", "max_steps")
        ):
            status = "reached"
            reason = None
        else:
            status = "partial"
            reason = outcome.stop_reason or "not_reached"
        data: dict[str, Any] = {
            "status": status,
            "env_steps": outcome.steps_used,
            "position_error_m": round(float(outcome.position_error_m), 4),
        }
        if reason is not None:
            data["reason"] = reason
        if outcome.rotation_error_rad is not None:
            data["rotation_error_rad"] = round(float(outcome.rotation_error_rad), 3)
        return data

    @staticmethod
    def _normalize_bounded_result(bounded: Mapping[str, Any]) -> dict[str, Any]:
        if "error" in bounded:
            return {"status": "error", "error": str(bounded["error"])}
        reached = bool(bounded.get("reached", bounded.get("status") == "reached"))
        data: dict[str, Any] = {
            "status": "reached" if reached else "partial",
        }
        if not reached:
            data["reason"] = str(
                bounded.get("stop_reason") or bounded.get("reason") or "not_reached"
            )
        if "steps" in bounded:
            data["env_steps"] = int(bounded["steps"])
        if "distance_m" in bounded:
            data["position_error_m"] = round(float(bounded["distance_m"]), 4)
        elif "position_error_m" in bounded:
            data["position_error_m"] = round(float(bounded["position_error_m"]), 4)
        if (
            "rotation_error_rad" in bounded
            and bounded["rotation_error_rad"] is not None
        ):
            data["rotation_error_rad"] = round(float(bounded["rotation_error_rad"]), 3)
        return data

    def _run_gripper(self, command: Mapping[str, Any]) -> dict[str, Any]:
        if self._arm.is_done():
            return {"status": "error", "error": "episode_ended"}
        if self._gripper is None:
            return {"status": "error", "error": "gripper driver is not configured"}
        arm_name = str(command.get("arm") or self._arm.spec.arms[0])
        raw = self._gripper.set_gripper(
            float(command["opening"]),
            arm=arm_name,
            steps=self._gripper_steps,
        )
        if "error" in raw:
            return {"status": "error", "error": str(raw["error"])}
        data = dict(raw)
        data.setdefault("status", "reached")
        return data

    def _measure_public_state(
        self,
        *,
        record: bool = True,
        fallback_step: int = 0,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
    ) -> tuple[dict[str, Any], int]:
        coords = self._current_coordinates()
        arms = self._arm.spec.arms
        raw_state: dict[str, Any] = (
            dict(self._state_fn()) if self._state_fn is not None else {}
        )
        state_success = raw_state.pop("success", None)
        explicit_terminated = raw_state.pop("terminated", None)
        explicit_truncated = raw_state.pop("truncated", None)
        proprio: dict[str, Any] = raw_state
        if not proprio:
            if len(arms) == 1:
                pos, rot = self._arm.get_eef_pose(arms[0])
                xyz = (
                    np.asarray(pos, dtype=np.float64)
                    if coords is None
                    else coords.points(np.asarray(pos, dtype=np.float64))
                )
                pose_dict: dict[str, Any] = {"xyz": [_clean_round(v, 4) for v in xyz]}
                if rot is not None:
                    oriented = (
                        np.asarray(rot, dtype=np.float64)
                        if coords is None
                        else coords.orientation(np.asarray(rot, dtype=np.float64))
                    )
                    pose_dict["orientation_rpy"] = [
                        _clean_round(v, 3) for v in rotmat_to_rpy(oriented)
                    ]
                proprio["pose"] = pose_dict
            else:
                for arm_name in arms:
                    pos, rot = self._arm.get_eef_pose(arm_name)
                    xyz = (
                        np.asarray(pos, dtype=np.float64)
                        if coords is None
                        else coords.points(np.asarray(pos, dtype=np.float64))
                    )
                    pose_dict = {"xyz": [_clean_round(v, 4) for v in xyz]}
                    if rot is not None:
                        oriented = (
                            np.asarray(rot, dtype=np.float64)
                            if coords is None
                            else coords.orientation(np.asarray(rot, dtype=np.float64))
                        )
                        pose_dict["orientation_rpy"] = [
                            _clean_round(v, 3) for v in rotmat_to_rpy(oriented)
                        ]
                    proprio[arm_name] = {"pose": pose_dict}

        frame_version = 0 if coords is None else coords.version
        done = bool(self._arm.is_done())
        solved_known = False
        if self._observation is not None and self._observation.has_solved_hook():
            solved = bool(self._observation.solved())
            solved_known = True
        elif state_success is not None:
            solved = bool(state_success)
            solved_known = True
        else:
            solved = False

        terminal_snap: RobotSnapshot | None = None
        if (
            record
            and done
            and explicit_terminated is None
            and explicit_truncated is None
            and not solved
            and self._observation is not None
        ):
            terminal_snap = self._observation.capture_terminal_snapshot()
            if not solved_known and terminal_snap is not None:
                solved = bool(terminal_snap.success)

        if explicit_terminated is not None or explicit_truncated is not None:
            terminated = (
                bool(explicit_terminated) if explicit_terminated is not None else solved
            )
            truncated = (
                bool(explicit_truncated)
                if explicit_truncated is not None
                else (done and not terminated)
            )
        elif terminal_snap is not None:
            terminated = bool(terminal_snap.terminated or solved)
            truncated = (bool(terminal_snap.truncated) or done) and not terminated
        elif not record and done and self._observation is not None:
            prev_latest = self._observation.latest_state()
            if prev_latest is not None and (
                prev_latest[0].get("terminated") or prev_latest[0].get("truncated")
            ):
                terminated = bool(prev_latest[0].get("terminated")) or solved
                truncated = bool(prev_latest[0].get("truncated")) and not terminated
            else:
                terminated = solved
                truncated = done and not terminated
        else:
            terminated = solved
            truncated = done and not terminated
        proprio["terminated"] = terminated
        proprio["truncated"] = truncated
        proprio["frame_version"] = frame_version

        step_idx = fallback_step
        if record and self._observation is not None:
            snapshot = RobotSnapshot(
                step=0,
                proprio=proprio,
                frames=dict(terminal_snap.frames) if terminal_snap is not None else {},
                terminated=terminated,
                truncated=truncated,
                success=solved,
                extras={"frame_version": frame_version},
            )
            step_idx = self._observation.record_lazy_state(
                snapshot,
                command=command,
                result=result,
                elapsed_s=elapsed_s,
            )
        return {"step": step_idx, **proprio}, step_idx

    def _dispatch_action(
        self, item: BaseModel, command: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        action_name = str(command["action"])
        if action_name == "move_to":
            return self._run_move(command), False
        if action_name == "set_gripper":
            return self._run_gripper(command), False
        handler = self._extra_handlers.get(action_name)
        if handler is None:
            return {"status": "error", "error": f"Unknown action: {action_name}"}, False
        outcome = handler(item)
        if isinstance(outcome, ToolResult):
            return dict(outcome.data), bool(outcome.execution_uncertain)
        return dict(outcome), False

    def _execute_actions_impl(
        self, actions: Sequence[BaseModel], observe: str = "none"
    ) -> ToolResult:
        if observe != "none":
            if self._observation is None:
                return ToolResult(
                    data={"error": "observe requires an ObservationToolProvider"}
                )
            known_cameras = self._cameras or self._observation.known_cameras()
            if observe != "all" and known_cameras and observe not in known_cameras:
                return ToolResult(
                    data={
                        "error": (
                            f"Unknown observe camera {observe!r}; "
                            f"choose from none, all, {', '.join(known_cameras)}"
                        )
                    }
                )
        results: list[dict[str, Any]] = []
        stopped_reason: str | None = None
        last_state: dict[str, Any] | None = None
        last_step = 0
        if self._observation is not None:
            latest = self._observation.latest_state()
            if latest is not None:
                last_state, last_step = latest
        uncertain = False

        for index, item in enumerate(actions):
            self._check_cancelled()
            command = item.model_dump(exclude_none=True)
            action_name = str(command["action"])
            was_done = bool(self._arm.is_done())
            item_started = time.perf_counter()
            try:
                raw, item_uncertain = self._dispatch_action(item, command)
            except ToolCancelled:
                raise
            except Exception as exc:
                logger.exception(
                    "execute_actions item %d (%s) raised unexpected error",
                    index,
                    action_name,
                )
                uncertain = True
                stopped_reason = f"{type(exc).__name__}: {exc}"
                results.append(
                    _compact_item_result(
                        index,
                        action_name,
                        command,
                        {
                            "status": "error",
                            "error": stopped_reason,
                            "state_stale": True,
                        },
                        step=last_step,
                    )
                )
                break
            if item_uncertain:
                uncertain = True
                stopped_reason = str(
                    raw.get("error")
                    or raw.get("reason")
                    or "native action outcome is uncertain"
                )
                results.append(
                    _compact_item_result(
                        index,
                        action_name,
                        command,
                        {
                            **raw,
                            "status": "error",
                            "error": stopped_reason,
                            "state_stale": True,
                        },
                        step=last_step,
                    )
                )
                break
            steps_taken = raw.get("env_steps", raw.get("steps"))
            is_zero_step_error = raw.get("status") == "error" and steps_taken in (
                None,
                0,
            )
            ended_during_item = bool(self._arm.is_done()) and not was_done
            should_record = (
                not was_done
                and not is_zero_step_error
                and (steps_taken != 0 or ended_during_item)
            )
            item_elapsed_s = round(time.perf_counter() - item_started, 2)
            state_snapshot, last_step = self._measure_public_state(
                record=should_record,
                fallback_step=last_step,
                command=dict(command),
                result=dict(raw),
                elapsed_s=item_elapsed_s,
            )
            last_state = state_snapshot
            merged = {**state_snapshot, **raw}
            results.append(
                _compact_item_result(
                    index, action_name, command, merged, step=last_step
                )
            )
            stopped_reason = _stop_reason(action_name, merged)
            if stopped_reason is not None:
                break

        final_state = last_state or {"step": last_step}
        payload: dict[str, Any] = {
            "status": "completed" if stopped_reason is None else "stopped",
            "executed_count": len(results),
            "stopped_at": len(results) - 1 if results else None,
            "stop_reason": stopped_reason,
            "results": results,
            "final_state": final_state,
        }

        episode_ended = bool(
            self._arm.is_done()
            or final_state.get("terminated")
            or final_state.get("truncated")
        )
        images = []
        if not uncertain and self._observation is not None:
            if observe != "none" and not episode_ended:
                pairs, summaries, obs_step = self._observation.collect_views(
                    observe, step=last_step
                )
                images = pairs
                payload["observation"] = {
                    "step": obs_step,
                    "camera": observe,
                    "images": summaries,
                }
            self._observation.attach_coordinates(payload)
        return ToolResult.from_images(
            data=payload,
            images=images,
            execution_uncertain=uncertain,
            recorded_step=last_step,
        )

    def tools(self) -> Sequence[Tool]:
        """Build and return the typed ``execute_actions`` tool declaration."""
        if len(self._action_models) == 1:
            item_type: Any = self._action_models[0]
        else:
            item_type = Annotated[
                Union[self._action_models],  # noqa: UP007
                Field(discriminator="action"),
            ]
        observe_choices = ("none", "all", *self._cameras) if self._cameras else None
        observe_annotation: Any = (
            Literal[observe_choices]  # type: ignore[valid-type]
            if observe_choices is not None
            else str
        )
        actions_desc = (
            "Ordered list, at most the configured K; each item specifies arm "
            '("left" or "right").'
            if len(self._arm.spec.arms) > 1
            else "Ordered list, at most the configured K; each item is move_to "
            "with xyz/orientation_rpy or set_gripper with opening. Omitted move "
            "targets keep the state measured at that item's start. The list "
            "contains only physical actions."
        )
        args_model = create_model(
            "ExecuteActionsArgs",
            __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
            actions=(
                Annotated[
                    list[item_type],
                    Field(
                        min_length=1,
                        max_length=self._max_actions,
                        description=actions_desc,
                    ),
                ],
                ...,
            ),
            observe=(
                observe_annotation,
                Field(
                    default="none",
                    description=(
                        'Optional post-batch camera capture ("none", "all", or '
                        'one declared camera name). Defaults to "none".'
                    ),
                ),
            ),
        )

        def execute_actions(
            actions: list[BaseModel], observe: str = "none"
        ) -> ToolResult:
            return self._execute_actions_impl(actions, observe=observe)

        if len(self._arm.spec.arms) > 1:
            execute_actions.__doc__ = (
                f"Execute 1..{self._max_actions} actions strictly in order. "
                "Each move_to or set_gripper names one left or right arm. "
                "The other arm holds its last target. Read the compact per-item "
                "results and final_state; motion partial, gripper timeout, error, "
                "native success or truncation stops the remaining list, while "
                "set_gripper contact partial (blocked/opening_differs/binary_gripper) "
                'continues to the next item. Set observe to a camera name or "all" '
                'to capture RGB after the batch (default "none").'
            )
        else:
            execute_actions.__doc__ = (
                f"Execute 1..{self._max_actions} move_to/set_gripper actions strictly "
                "in list order. The entire list is validated before any movement. "
                "Each item finishes and is measured before the next begins. Stop "
                "immediately on native success, truncation, error, motion partial "
                "or gripper timeout; set_gripper contact partial "
                "(blocked/opening_differs/binary_gripper) is recorded and continues "
                "to the next item (e.g. lifting). Returns compact per-item outcomes, "
                "executed_count, zero-based stopped_at, stop_reason and final_state. "
                'Set observe to a camera name or "all" to capture RGB immediately '
                "after the batch without an extra view_env turn."
            )
        input_schema = args_model.model_json_schema(schema_generator=_ToolJsonSchema)
        return (
            tool(
                name="execute_actions",
                readonly=False,
                lock_group="robot",
                observation_mode="none",
                preserve_result=True,
                uncertain_on_error=True,
            )(execute_actions).wrap(
                args_schema=args_model,
                input_schema=input_schema,
            ),
        )
