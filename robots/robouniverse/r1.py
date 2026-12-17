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

"""RoboUniverse RGB-D observations, Cartesian/joint actuation, and auto-verifier."""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.sim.robouniverse.runtime import (
    RoboUniverseRuntimeError,
    RoboUniverseSession,
    episode_parameters,
)
from components.tools.r1.actions import ActionBatch, DualArmBatch
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.prompts import DYNAMIC_ACTION_HINT, reasoning_guidance
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from rpent.r1.scene import SceneCache
from rpent.tools import ToolResult, tool
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.tools import Tool

logger = get_logger(__name__)

# Each arm has at least one independently controlled finger.
_MIN_JOINT_COUNTS = {"franka": 8, "agilex": 14}
_VERDICTS = {"success", "failure", "inconclusive"}


def _joint_target_ticks(value: int) -> int:
    if type(value) is not int or value not in (1, 4):
        raise ValueError("joint_target_ticks must be 1 or 4")
    return value


def _valid_calibration(entry: dict[str, Any]) -> bool:
    intrinsics = np.asarray(entry.get("intrinsic_K"), dtype=np.float64)
    pose = np.asarray(entry.get("camera_to_world"), dtype=np.float64)
    return bool(
        intrinsics.shape == (3, 3)
        and pose.shape == (4, 4)
        and np.isfinite(intrinsics).all()
        and np.isfinite(pose).all()
        and intrinsics[0, 0] > 0
        and intrinsics[1, 1] > 0
        and np.allclose(pose[-1], [0, 0, 0, 1])
        and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        and np.linalg.det(pose[:3, :3]) > 0
    )


class JointPositionsAction(BaseModel):
    """A single command in a RoboUniverse case's native joint order and units."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["set_joint_positions"]
    positions: Annotated[list[float], Field(min_length=8, max_length=32)]


class JointActionBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[JointPositionsAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Apply 1..K joint targets in order. Supply every joint in the initial state's order, units and bounds. Read the measured final_state. A partial, error or terminal result stops the batch. Use observe for post-batch external, wrist or all views."""
        assert self.toolkit is not None
        primitives = self.toolkit._primitives
        try:
            for action in actions:
                primitives.validate_joint_positions(action.positions)
        except ValueError as exc:
            return ToolResult(
                data={"status": "error", "error": str(exc), "executed_count": 0}
            )
        return self._execute_actions(actions, observe=observe)


class RoboUniversePrimitives(RecordedPerception):
    """Bridge one official RoboUniverse episode to RPent RGB-D RL tools."""

    action_hint = DYNAMIC_ACTION_HINT

    cameras = ("external", "wrist")
    native_size_alias = None
    merge_action_result_fields = True

    def system_prompt(self, instructions: str, variables: Mapping[str, object]) -> str:
        """Use the standard prompt when Cartesian motion is calibrated."""
        if self.kinematics is not None:
            return super().system_prompt(instructions, variables)

        ticks = variables.get("joint_target_ticks", 1)
        timing = (
            "Each item advances one native control tick."
            if ticks == 1
            else f"Each item holds its target for up to {ticks} native ticks. "
            "If tracking stops short, inspect the reported joint residual before moving again."
        )
        limit = variables.get("max_actions_per_call", 4)
        reasoning = reasoning_guidance(bool(variables.get("reasoning", True)))
        return (
            "Control the robot for the current RoboUniverse task. Use one conversation and "
            "exactly one tool call per reply. Only executed actions advance the simulator.\n\n"
            "Use the opening images to plan your first action. The external camera gives a "
            "fixed overview and the wrist camera follows its arm. Use observe on an action "
            "batch for a fresh view or view_env to inspect without moving.\n\n"
            "Use set_joint_positions with every joint in the listed order. Follow joint_units "
            f"(rad or m) and the action limits in the initial state. {timing}\n\n"
            f"{reasoning} The episode ends automatically as soon as native task success is "
            "satisfied (or when the step/turn budget expires).\n\n"
            f"Batch limit: execute_actions accepts 1 to {limit} ordered physical items per call. "
            "Set observe to none (the default), all, or a listed camera. "
            "Read each measured outcome and final_state. A partial result, error, or terminal "
            "verdict stops the remaining items."
        )

    def tool_profile(self, toolkit: R1Toolkit | None) -> tuple[Tool, tuple[str, ...]]:
        """Choose actions from the loaded case and depth views from camera calibration."""
        if self.kinematics is None:
            batch = JointActionBatch(toolkit).execute_actions
            schema = batch.input_schema
            positions = schema["$defs"]["JointPositionsAction"]["properties"][
                "positions"
            ]
            positions.update(minItems=self._joint_count, maxItems=self._joint_count)
            batch = replace(batch, _input_schema=schema)
        elif len(self.kinematics.arms) == 2:
            batch = DualArmBatch(toolkit).execute_actions
        else:
            batch = ActionBatch(toolkit).execute_actions
        return batch, () if self.rgb_only_segmentation else self.cameras

    def __init__(
        self,
        *,
        env: RoboUniverseSession,
        max_episode_steps: int = 10000,
        image_size: int | None = None,
        joint_target_ticks: int = 1,
        require_rgbd_cartesian: bool = False,
        **kwargs: Any,
    ) -> None:
        meta = env.get_env_meta()
        limit = min(
            max_episode_steps, int(meta.get("max_episode_steps", max_episode_steps))
        )
        if limit < 1 or (image_size is not None and image_size < 1):
            raise ValueError("RoboUniverse needs positive image and step limits")
        super().__init__(env=env, max_episode_steps=limit, **kwargs)
        self.display_size = image_size
        self.joint_target_ticks = _joint_target_ticks(joint_target_ticks)
        self.require_rgbd_cartesian = require_rgbd_cartesian
        raw_dt = meta.get("control_dt_s", 1.0 / 30.0)
        try:
            dt_val = float(raw_dt)
            self._control_dt_s = (
                dt_val if np.isfinite(dt_val) and dt_val > 0 else (1.0 / 30.0)
            )
        except (TypeError, ValueError):
            self._control_dt_s = 1.0 / 30.0
        self._last_settled_env_step: int = 0
        self._post_release_retreat_pending: bool = False
        self._batch_had_release: bool = False
        min_joints = _MIN_JOINT_COUNTS[meta["robot"]]
        self._joint_names = list(meta["joint_names"])
        self._joint_units = list(meta["joint_units"])
        self._joint_count = len(self._joint_names)
        self._lower = np.asarray(meta["action_lower"], dtype=np.float64)
        self._upper = np.asarray(meta["action_upper"], dtype=np.float64)
        if (
            self._joint_count < min_joints
            or len(self._joint_units) != self._joint_count
            or self._lower.shape != (self._joint_count,)
            or self._upper.shape != self._lower.shape
            or not np.isfinite(self._lower).all()
            or not np.isfinite(self._upper).all()
            or np.any(self._lower > self._upper)
        ):
            raise ValueError("RoboUniverse manifest has inconsistent joint limits")
        if joint_target_ticks == 4:
            tolerances = {"rad": 0.05, "m": 0.002}
            if any(unit not in tolerances for unit in self._joint_units):
                raise ValueError("Joint tracking requires declared units of rad or m")
            self._joint_tolerances = np.asarray(
                [tolerances[unit] for unit in self._joint_units]
            )
        self._verdict: str | None = None
        self._truncated = False
        self._accept_observation(env.get_obs(), expected_step=0)
        self._commanded_q = np.clip(self._q, self._lower, self._upper)
        self.kinematics = self._load_calibration(meta, self._q)
        self._opening_target: dict[str, float] = {}
        if self.kinematics is not None:
            for arm_name in self.kinematics.arms:
                self._opening_target[arm_name] = float(
                    self.kinematics.opening(self._q, arm_name)
                )
        self._wrist_camera_arm: str | None = self._resolve_wrist_camera_arm(meta)
        self.native_joint_actions = self.kinematics is None
        self.rgb_only_segmentation = not self._has_rgbd()
        if self.kinematics is not None:
            self.coordinates = self.kinematics.frame
        if self.require_rgbd_cartesian:
            self._enforce_rgbd_cartesian_gate()

    @staticmethod
    def _load_calibration(meta: dict[str, Any], joints: np.ndarray):
        control_space = meta.get("control_space", "auto")
        if control_space == "joints":
            return None
        from robots.robouniverse.kinematics import RoboUniverseKinematics

        directory = os.environ.get("ROBOUNIVERSE_KINEMATICS_DIR")
        case = meta["case"]
        if directory:
            if not case or Path(case).name != case or case in {".", ".."}:
                raise ValueError("Invalid RoboUniverse case ID for calibration")
            path = Path(directory) / f"{case}.json"
            if path.is_file():
                return RoboUniverseKinematics.from_config(path, meta)
        calibration = RoboUniverseKinematics.from_default(meta, joints)
        if calibration is None and control_space == "cartesian":
            raise ValueError(
                f"Case {case!r} needs verified Cartesian calibration. "
                "Provide an override in ROBOUNIVERSE_KINEMATICS_DIR."
            )
        return calibration

    @property
    def ended(self) -> bool:
        return self._verdict is not None or self.infrastructure_error is not None

    def _ended_reason(self) -> str:
        if self.infrastructure_error is not None:
            return "infrastructure_error"
        return "truncated" if self._truncated else "terminated"

    def native_success(self) -> bool:
        return self.infrastructure_error is None and self._verdict == "success"

    def _resolve_wrist_camera_arm(self, meta: Mapping[str, Any]) -> str | None:
        if self.kinematics is None:
            return None
        explicit = meta.get("wrist_camera_arm")
        if explicit in ("left", "right", "single"):
            return str(explicit)
        if len(self.kinematics.arms) == 1:
            return "single"
        # The current RGB-D frame identifies the active camera. Scene traversal
        # can pick the other wrist when both arms have cameras.
        wrist = self._fetch_rgbd().get("wrist", {})
        mounts = meta.get("robot_mounts")
        calibration = (meta.get("camera_calibration") or {}).get("wrist")
        hints = [wrist.get("camera_prim_path")]
        if isinstance(mounts, Mapping):
            hints.extend(
                entry.get("wrist_camera_arm")
                for entry in mounts.values()
                if isinstance(entry, Mapping)
            )
        hints.append(json.dumps(calibration, default=str))
        for hint in hints:
            path = str(hint).lower()
            if ("left" in path) != ("right" in path):
                return "left" if "left" in path else "right"
        return None

    def _enforce_rgbd_cartesian_gate(self) -> None:
        missing_reasons: list[str] = []
        if self.kinematics is None:
            missing_reasons.append("missing_cartesian_kinematics")
        rgbd = self._fetch_rgbd()
        for camera in self.cameras:
            entry = rgbd.get(camera, {})
            depth = entry.get("depth_m")
            arr = None if depth is None else np.asarray(depth)
            if (
                arr is None
                or arr.shape != self._obs["rgb"][camera].shape[:2]
                or not (np.isfinite(arr) & (arr > 0)).any()
                or not _valid_calibration(entry)
            ):
                missing_reasons.append(f"missing_depth:{camera}")
        if missing_reasons:
            detail = {
                "kind": "robouniverse_missing_rgbd_or_kinematics",
                "stage": "rgbd_cartesian_gate",
                "message": (
                    "RoboUniverse RL strict RGB-D/Cartesian admission failed: "
                    + ", ".join(missing_reasons)
                ),
                "retryable": True,
            }
            self.record_failure(detail)
            raise RuntimeError(detail["message"])

    def _coordinates_metadata(self) -> dict[str, Any]:
        if self.kinematics is not None:
            meta = self.coordinates.metadata()
            if self._wrist_camera_arm is not None:
                meta["wrist_camera_arm"] = self._wrist_camera_arm
            return meta
        return {"control_space": "joint_position_target"}

    def coordinate_description(self) -> dict[str, Any]:
        """Return the declared measured frame or joint-only control space."""
        if self.kinematics is not None:
            desc = self.coordinates.description()
            if self._wrist_camera_arm is not None:
                desc["wrist_camera_arm"] = self._wrist_camera_arm
            return desc
        return self._coordinates_metadata()

    def episode_options(self) -> dict[str, Any]:
        if self.kinematics is None:
            return {"joint_target_ticks": self.joint_target_ticks}
        return {}

    def jaw_mm(self) -> float | dict[str, float] | None:
        """Return physical inner jaw clearance in millimetres (float or per-arm dict)."""
        if self.kinematics is None:
            return None
        widths = {
            arm: round(self.kinematics.jaw_mm(self._q, arm), 1)
            for arm in self.kinematics.arms
        }
        return next(iter(widths.values())) if len(widths) == 1 else widths

    def _accept_observation(self, obs: dict[str, Any], *, expected_step: int) -> None:
        q = np.asarray(obs["joint_position"], dtype=np.float64)
        if (
            obs["step"] != expected_step
            or q.shape != (self._joint_count,)
            or not np.isfinite(q).all()
            or not all(camera in obs["rgb"] for camera in self.cameras)
        ):
            raise RuntimeError("RoboUniverse returned inconsistent observation data")
        for camera in self.cameras:
            rgb = np.asarray(obs["rgb"][camera])
            if (
                rgb.ndim != 3
                or rgb.shape[2] != 3
                or rgb.dtype != np.uint8
                or not rgb.size
            ):
                raise RuntimeError(f"Invalid RoboUniverse RGB for {camera}")
        self._q = q.copy()
        self._obs = obs
        self.env_steps = expected_step
        self._rgbd_cache: dict[str, dict[str, Any]] | None = None

    def robot_state(self) -> dict[str, Any]:
        result = {
            "env_steps": self.env_steps,
            "max_episode_steps": self._max_episode_steps,
            "terminated": self.native_success(),
            "truncated": self._truncated,
        }
        if self.kinematics is None:
            result.update(
                joint_position=self._q.tolist(),
                joint_names=self._joint_names,
                joint_units=self._joint_units,
            )
            if self.env_steps == 0:
                result.update(
                    action_lower=self._lower.tolist(), action_upper=self._upper.tolist()
                )
            return result

        arms = {}
        for arm in self.kinematics.arms:
            xyz, rpy = self.kinematics.pose(self._q, arm)
            arms[arm] = {
                "pose": {
                    "xyz": [round(float(value), 4) for value in xyz],
                    "orientation_rpy": [round(float(value), 3) for value in rpy],
                },
                "opening": round(float(self.kinematics.opening(self._q, arm)), 3),
            }
        if len(arms) == 1:
            result.update(next(iter(arms.values())))
        else:
            result.update(arms)
        return result

    def _fetch_rgbd(self) -> dict[str, dict[str, Any]]:
        if self._rgbd_cache is None:
            try:
                self._rgbd_cache = self.env.get_camera_rgbd()
            except RoboUniverseRuntimeError as exc:
                # The worker has disconnected. A camera read did not move the robot.
                self._record_infrastructure_error(exc, execution_uncertain=False)
                raise
        return self._rgbd_cache

    def _has_rgbd(self) -> bool:
        data = self._fetch_rgbd()
        return all(
            role in data
            and _valid_calibration(data[role])
            and data[role].get("depth_m") is not None
            for role in self.cameras
        )

    def capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        if camera not in self.cameras:
            raise ValueError(f"available cameras: {self.cameras}")
        if self.require_rgbd_cartesian:
            self._enforce_rgbd_cartesian_gate()
        rgb = np.asarray(self._obs["rgb"][camera]).copy()
        rgbd = self._fetch_rgbd().get(camera)
        if rgbd is not None and rgbd.get("depth_m") is not None:
            depth = np.asarray(rgbd["depth_m"], dtype=np.float32)
            if depth.ndim == 3:
                depth = depth[..., 0]
            depth_m = np.where(
                np.isfinite(depth) & (depth > 0.0), depth, np.nan
            ).astype(np.float32)
            calibration: dict[str, Any] = {
                "intrinsic_K": np.asarray(
                    rgbd["intrinsic_K"], dtype=np.float64
                ).tolist(),
                "camera_to_world": np.asarray(
                    rgbd["camera_to_world"], dtype=np.float64
                ).tolist(),
                "camera_axes": "USD +X right, +Y up, -Z forward",
                "raw_point_map_frame": "sim_world",
                "raw_point_map_unit": "m",
                "env_steps": self.env_steps,
            }
            if self.kinematics is not None:
                calibration["coordinates"] = self._coordinates_metadata()
            return rgb, depth_m, calibration
        return rgb, None, {"camera": camera, "native_step": self.env_steps}

    def validate_joint_positions(
        self, positions: list[float] | np.ndarray
    ) -> np.ndarray:
        """Validate an action target in the manifest's joint order and units."""
        target = np.asarray(positions, dtype=np.float64)
        if target.shape != self._lower.shape or not np.isfinite(target).all():
            raise ValueError(f"Expected {self._joint_count} finite joint targets")
        if np.any(target < self._lower) or np.any(target > self._upper):
            raise ValueError("Joint target outside the current case's action limits")
        return target

    def _settle_holding_commanded_q(self) -> None:
        """Hold the last command for 0.6 s, reserving one step for the next action."""
        if self.ended or self.env_steps == self._last_settled_env_step:
            return
        available = self._max_episode_steps - 1 - self.env_steps
        desired = max(1, round(0.6 / self._control_dt_s))
        for _ in range(min(desired, available)):
            self._step_target(self._commanded_q)
        self._last_settled_env_step = self.env_steps

    def after_action_batch(self) -> None:
        """Check for success after a batch, allowing time for released objects to settle."""
        batch_had_release = self._batch_had_release
        self._batch_had_release = False
        is_retreat_after_release = self._post_release_retreat_pending
        self._post_release_retreat_pending = bool(batch_had_release)
        if self.ended or self.env_steps <= 0:
            return
        ample_remaining_steps = (self._max_episode_steps - self.env_steps) > 200
        if batch_had_release or is_retreat_after_release or ample_remaining_steps:
            self._settle_holding_commanded_q()
        if self.ended:
            return
        self._check_cancelled()
        # A failed probe disconnects the simulator. Let the toolkit discard the run.
        if self.env.probe_success():
            self._verdict = "success"
            self._truncated = False
            if self._steps:
                self._steps[-1].terminated = True
                self._steps[-1].state["terminated"] = True

    def _grade(self, *, capped: bool) -> None:
        if self.ended:
            return
        if not capped:
            self._settle_holding_commanded_q()
            if self.ended:
                return
        self._check_cancelled()
        try:
            verdict = self.env.finish()["verdict"]
            if verdict not in _VERDICTS:
                raise RuntimeError("Invalid verdict from the official verifier")
        except Exception as exc:
            logger.exception("RoboUniverse verifier failed")
            self.record_failure(
                {
                    "stage": "verify",
                    "error_type": type(exc).__name__,
                    "message": "RoboUniverse verification failed",
                }
            )
            return
        self._verdict = verdict
        self._truncated = capped and not self.native_success()

    @property
    def terminal_result(self) -> dict[str, Any] | None:
        return self._terminal_data() if self._verdict is not None else None

    def _terminal_data(self) -> dict[str, Any]:
        return {
            "status": "completed",
            "verdict": self._verdict,
            "success": self.native_success(),
            "truncated": self._truncated,
            "env_steps": self.env_steps,
        }

    def finish_now(self) -> ToolResult:
        """Grade the current state once, including at the evaluator's request limit."""
        was_active = not self.ended
        self._grade(capped=False)
        if self.infrastructure_error is not None:
            return ToolResult(
                data={"status": "error", "reason": "infrastructure_error"}
            )
        data = self._terminal_data()
        if was_active:
            self.record_observation(command={"action": "finish"}, result=data)
        return ToolResult(data=data)

    def _step_target(self, target: np.ndarray) -> None:
        self._check_cancelled()
        self._accept_observation(
            self.env.step_joints(target), expected_step=self.env_steps + 1
        )
        if self.env_steps >= self._max_episode_steps:
            self._grade(capped=True)

    def set_joint_positions(self, positions: list[float]) -> ToolResult:
        """Apply a native target, bounded by this episode's control policy."""
        target = self.validate_joint_positions(positions)
        self._commanded_q = target.copy()
        if self.joint_target_ticks == 1:
            self._step_target(target)
            return ToolResult(data={"status": "applied", "env_steps_consumed": 1})

        # Even a hold consumes one tick so settling and gripper contact remain observable.
        start_step = self.env_steps
        for _ in range(self.joint_target_ticks):
            self._step_target(target)
            error = np.abs(target - self._q)
            joint = int(np.argmax(error / self._joint_tolerances))
            reached = bool(error[joint] <= self._joint_tolerances[joint])
            if reached or self.ended:
                break
        data = {
            "status": "reached" if reached else "partial",
            "env_steps_consumed": self.env_steps - start_step,
            "largest_residual": {
                "joint": self._joint_names[joint],
                "unit": self._joint_units[joint],
                "absolute_error": float(error[joint]),
                "target": float(target[joint]),
                "measured": float(self._q[joint]),
                "tolerance": float(self._joint_tolerances[joint]),
            },
        }
        if not reached:
            data["reason"] = "episode_ended" if self.ended else "target_unreached"
        return ToolResult(data=data)

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
        arm: str | None = None,
    ) -> ToolResult:
        """Resolve a calibrated grasp TCP target to one arm's joint targets."""
        if self.kinematics is None:
            return ToolResult(
                data={"status": "error", "error": "Cartesian calibration unavailable"}
            )
        from robots.robouniverse.kinematics import NoIKSolution, PoseResidual

        initial_xyz, initial_rpy = self.kinematics.pose(self._q, arm)
        goal_xyz = initial_xyz if xyz is None else np.asarray(xyz)
        goal_rpy = (
            initial_rpy if orientation_rpy is None else np.asarray(orientation_rpy)
        )

        def residual(position: np.ndarray, orientation: np.ndarray) -> PoseResidual:
            measured_xyz, measured_rpy = self.kinematics.pose(self._q, arm)
            error_rotation = Rotation.from_euler(
                "xyz", orientation
            ).inv() * Rotation.from_euler("xyz", measured_rpy)
            return PoseResidual(
                float(np.linalg.norm(measured_xyz - position)),
                float(error_rotation.magnitude()),
            )

        measured = residual(goal_xyz, goal_rpy)
        result: dict[str, Any] = {"status": "reached", "env_steps_consumed": 0}
        if not measured.within_tolerance:
            arm_indices = self.kinematics.arm_indices(arm)
            try:
                seed_q = self._commanded_q.copy()
                seed_q[arm_indices] = np.clip(
                    self._q[arm_indices],
                    self._lower[arm_indices],
                    self._upper[arm_indices],
                )
                targets = self.kinematics.waypoints(seed_q, arm, goal_xyz, goal_rpy)
            except NoIKSolution as exc:
                result.update(
                    status="partial",
                    reason="ik_not_solved",
                    ik_position_error_m=round(exc.residual.position_error_m, 5),
                    ik_rotation_error_rad=round(exc.residual.rotation_error_rad, 4),
                )
            except ValueError as exc:
                result.update(status="partial", reason=str(exc))
            else:
                start_step = self.env_steps
                total_waypoints = len(targets)
                for index, (xyz_i, rpy_i, target) in enumerate(targets, start=1):
                    is_final = index == total_waypoints
                    # IK preserves the other arm and the last gripper target.
                    hold_wp = np.clip(target, self._lower, self._upper)
                    if not is_final:
                        wp_start_err = residual(xyz_i, rpy_i).position_error_m
                        wp_start_q = self._q
                        wp_steps = 0
                        prev_q = self._q
                        while wp_steps < 25 and not self.ended:
                            cur_res = residual(xyz_i, rpy_i)
                            if (
                                cur_res.position_error_m <= 0.020
                                and cur_res.rotation_error_rad <= 0.12
                            ):
                                break
                            self._step_target(hold_wp)
                            wp_steps += 1
                            moving = np.max(np.abs(self._q - prev_q)) >= 1e-4
                            prev_q = self._q
                            # Transit past a moving via-point after four ticks of progress.
                            if wp_steps >= 4 and moving:
                                cur_res = residual(xyz_i, rpy_i)
                                if (
                                    cur_res.position_error_m <= 0.035
                                    or cur_res.position_error_m < wp_start_err - 0.005
                                ):
                                    break
                        self._commanded_q = hold_wp
                        moved_q = float(np.max(np.abs(self._q - wp_start_q)))
                        cur_res = residual(xyz_i, rpy_i)
                        if (
                            not self.ended
                            and moved_q < 1e-3
                            and cur_res.position_error_m > 0.020
                        ):
                            result = {
                                "status": "partial",
                                "reason": "target_unreached",
                            }
                            break
                        if self.ended:
                            result = {
                                "status": "partial",
                                "reason": "episode_ended",
                            }
                            break
                        continue

                    # Final waypoint: drive with bounded joint-sag integral trim once velocity settles
                    bias = np.zeros_like(hold_wp)
                    prev_q = self._q
                    settled_count = 0
                    last_cmd = hold_wp
                    for _ in range(25):
                        if self.ended or residual(xyz_i, rpy_i).within_tolerance:
                            break
                        cmd = np.clip(hold_wp + bias, self._lower, self._upper)
                        last_cmd = cmd
                        self._step_target(cmd)
                        dq = float(np.max(np.abs(self._q - prev_q)))
                        prev_q = self._q
                        if dq < 0.004:
                            settled_count += 1
                            if settled_count >= 2:
                                err_q = hold_wp[arm_indices] - self._q[arm_indices]
                                bias[arm_indices] = np.clip(
                                    bias[arm_indices] + 0.45 * err_q, -0.12, 0.12
                                )
                    self._commanded_q = last_cmd
                    if residual(xyz_i, rpy_i).within_tolerance:
                        result = {"status": "reached"}
                    else:
                        result = {
                            "status": "partial",
                            "reason": "episode_ended"
                            if self.ended
                            else "target_unreached",
                        }
                measured = residual(goal_xyz, goal_rpy)
                result["env_steps_consumed"] = self.env_steps - start_step
        result.update(
            position_error_m=round(measured.position_error_m, 5),
            rotation_error_rad=round(measured.rotation_error_rad, 4),
        )
        return ToolResult(data=result)

    def set_gripper(self, opening: float, arm: str | None = None) -> ToolResult:
        """Drive the calibrated gripper without changing the other joints."""
        if self.kinematics is None:
            return ToolResult(
                data={"status": "error", "error": "Gripper calibration unavailable"}
            )
        resolved_arm = arm if arm is not None else self.kinematics.arms[0]
        initial = self.kinematics.opening(self._q, arm)
        previous = self._opening_target[resolved_arm]
        if opening > min(initial, previous) + 0.05:
            self._batch_had_release = True
        target = self.kinematics.gripper(self._commanded_q, arm, opening)
        self._commanded_q = np.clip(target, self._lower, self._upper)
        self._opening_target[resolved_arm] = opening
        samples = deque([initial], maxlen=5)
        start_step = self.env_steps
        measured = initial
        settled = False
        for _ in range(25):
            if self.ended or abs(measured - opening) <= 0.05:
                break
            self._step_target(self._commanded_q)
            measured = self.kinematics.opening(self._q, arm)
            samples.append(measured)
            if (
                opening < initial
                and len(samples) == samples.maxlen
                and max(samples) - min(samples) <= 0.010
            ):
                settled = True
                break
        result = {"env_steps_consumed": self.env_steps - start_step}
        if abs(measured - opening) <= 0.05:
            result["status"] = "reached"
        else:
            reason = "opening_differs" if settled else "target_unreached"
            result.update(
                status="partial", reason="episode_ended" if self.ended else reason
            )
        result.update(
            opening=round(measured, 3), opening_error=round(abs(measured - opening), 3)
        )
        return ToolResult(data=result)


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = 10000,
    cache: SceneCache | None = None,
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Load one published case in a private interpreter and reset only that case."""
    for field in ("reuse_runtime", "require_rgbd_cartesian"):
        if field in task and type(task[field]) is not bool:
            raise ValueError(f"{field} must be a boolean")
    episode = episode_parameters(task, max_episode_steps)
    ticks = _joint_target_ticks(task.get("joint_target_ticks", 1))
    if task.get("require_rgbd_cartesian") and episode["control_space"] == "joints":
        raise ValueError("Strict Cartesian tasks cannot use joint-only control")
    if not task.get("reuse_runtime") or options.get("record_artifacts"):
        if cache is not None:
            cache.close()
        cache = None

    def create():
        return RoboUniverseSession.from_environment(
            task,
            max_episode_steps,
            output_dir=options.get("output_dir")
            if options.get("record_artifacts")
            else None,
        )

    def reset(session):
        session.reopen(task, max_episode_steps)

    key = ("robouniverse", episode["case"])
    with (
        cache.use(
            key,
            create,
            reset=reset,
            reusable=lambda s: s.reusable_case == episode["case"],
        )
        if cache is not None
        else closing(create()) as session
    ):
        with bind_episode(
            RoboUniversePrimitives,
            session,
            Path(__file__).with_name("r1.md"),
            init_state_id=session.get_env_meta()["seed"],
            max_episode_steps=max_episode_steps,
            cache=cache,
            primitive_options={
                "joint_target_ticks": ticks,
                "require_rgbd_cartesian": task.get("require_rgbd_cartesian", False),
            },
            **options,
        ) as kit:
            yield kit
