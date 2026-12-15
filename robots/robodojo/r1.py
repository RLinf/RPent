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

"""RoboDojo dual-arm ARX-X5 general-frame RL adapter."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robodojo import env_server
from components.sim.robodojo.access import CAMERAS, public_episode_budget
from components.sim.robodojo.env_facade import RoboDojoEnvFacade
from components.sim.robodojo.tasks import validate_task
from components.tools.r1.actions import DualArmBatch
from components.tools.r1.geometry import (
    Coordinates,
    pose_matrix,
    quaternion_wxyz,
    rpy_of,
)
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from robots.robodojo.calibration import calibrate, measure_jaws
from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.primitives import RoboDojoPrimitives as NativePrimitives
from rpent.components.env.isaac import require_isaac_eula
from rpent.r1.scene import LocalClient
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled


class RoboDojoPrimitives(RecordedPerception):
    """Episode adapter using RoboDojo's native planner, acknowledged actions, and RGB-D."""

    action_batch = DualArmBatch
    merge_action_result_fields = True
    cameras = CAMERAS
    defer_unrecorded_capture = True
    _SETTLE_MAX_STEPS = 20
    _SETTLE_CHUNK_STEPS = 5
    _POSITION_TOL_M = 0.005
    _ROTATION_TOL_RAD = 0.05

    def __init__(
        self,
        *,
        env: Any,
        calibration: dict,
        jaw_reader,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )
        self.native = NativePrimitives(
            env=self.env, check_cancelled=self._check_cancelled
        )
        self.calibration = calibration
        self._jaw_reader = jaw_reader
        self.coordinates = Coordinates.from_control(self.calibration)
        self._save_artifact(
            "coordinates.json",
            {**self.coordinates.metadata(), "calibration": self.calibration},
            None,
        )
        self._captured: dict[str, Any] | None = None
        self._last_robot_state: dict[str, Any] | None = None
        self._cached_status: dict[str, Any] | None = None

    def _ingest_status(self, status: Mapping[str, Any]) -> None:
        self._cached_status = dict(status)
        self.env_steps = int(status["step"])
        self._success |= bool(status.get("success", False))

    def _check_execution(self, result: ToolResult) -> bool:
        status = result.data.get("episode_status")
        if status is not None:
            self._ingest_status(status)
        if result.data.get("stop_reason") in {
            "execution_unknown",
            "synchronization_lost",
            "runtime_failure",
        } or result.data.get("feedback_error"):
            self.infrastructure_error = dict(result.data)
            self._save_artifact(
                "infrastructure_error.json", self.infrastructure_error, None
            )
            result.data["status"] = "error"
            return False
        return True

    def _pose(self, arm: str, motion: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        native = pose_matrix(motion[f"{arm}_eef_pose"])
        cal = self.calibration["tools"][arm]
        offset = np.asarray(cal["offset_in_native_m"])
        rotation = np.asarray(cal["rotation_to_native"])
        xyz = native[:3, 3] + native[:3, :3] @ offset
        axes = native[:3, :3] @ rotation
        return self.coordinates.points(xyz), self.coordinates.orientation(axes)

    def _native_call(self, operation, *args, **kwargs):
        if self.infrastructure_error is not None:
            raise RuntimeError("native environment unavailable; attempt has ended")
        try:
            return operation(*args, **kwargs)
        except ToolCancelled:
            raise
        except Exception as error:
            self._record_infrastructure_error(error, execution_uncertain=True)
            raise

    def _get_status(self, *, refresh: bool = False) -> dict[str, Any]:
        if refresh or self._cached_status is None:
            status = self._native_call(self.env.get_status)
            self._ingest_status(status)
        return self._cached_status or {"step": self.env_steps, "success": self._success}

    def native_success(self) -> bool:
        if self.infrastructure_error is not None:
            return self._success
        self._get_status(refresh=self._cached_status is None)
        return self._success

    def progress(self) -> float:
        if self.infrastructure_error is not None:
            return 0.0
        if self.native_success():
            return 1.0
        score = float(self._native_call(self.env.get_score))
        return float(np.clip(score, 0.0, 1.0)) if np.isfinite(score) else 0.0

    @property
    def ended(self) -> bool:
        return (
            self.infrastructure_error is not None
            or self.native_success()
            or self.env.episode_ended
            or self.env_steps >= self._max_episode_steps
        )

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        success = self.native_success()
        return {"terminated": success, "truncated": not success and self.ended}

    def jaw_mm(self) -> dict[str, float]:
        return self._native_call(self._jaw_reader)

    def robot_state(self) -> dict[str, Any]:
        if self.infrastructure_error is not None:
            return {**(self._last_robot_state or {}), "state_stale": True}
        status = self._get_status(refresh=self._cached_status is None)
        self.env_steps = int(status["step"])
        motion = self._native_call(self.env.get_motion_state)
        budget = public_episode_budget(status)
        result: dict[str, Any] = {
            "env_steps": self.env_steps,
            "step_limit": budget["step_limit"],
            "remaining_steps": budget["remaining_steps"],
        }
        for arm in ("left", "right"):
            xyz, rotation = self._pose(arm, motion)
            result[arm] = {
                "pose": {
                    "xyz": [round(float(v), 4) for v in xyz],
                    "orientation_rpy": rpy_of(rotation),
                },
                "opening": round(float(motion[f"{arm}_gripper"]), 3),
            }
        self._last_robot_state = result
        return result

    def capture_all(self) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        self._captured = self._native_call(self.env.get_obs)
        try:
            return {camera: self.capture(camera) for camera in self.cameras}
        finally:
            self._captured = None

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if self._captured is None:
            self._captured = self._native_call(self.env.get_obs)
            try:
                return self._extract_capture(camera)
            finally:
                self._captured = None
        return self._extract_capture(camera)

    def _extract_capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        frame = self._captured["vision"][camera]
        depth = frame.get("distance_to_image_plane")
        if depth is None:
            depth = frame.get("depth")
        depth_arr = np.asarray(depth, dtype=np.float32)
        if depth_arr.ndim == 3:
            depth_arr = depth_arr[..., 0]
        depth_m = np.where(
            np.isfinite(depth_arr) & (depth_arr > 0), depth_arr, np.nan
        ).astype(np.float32)
        return (
            np.asarray(frame["color"]),
            depth_m,
            {
                "intrinsic_matrix": np.asarray(frame["intrinsic_matrix"]).tolist(),
                "camera_to_world": np.asarray(frame["extrinsic_matrix"]).tolist(),
                "camera_axes": "USD +X right, +Y up, -Z forward",
                "raw_point_map_frame": "sim_world",
                "raw_point_map_unit": "m",
                "coordinates": self.coordinates.metadata(),
                "env_steps": self.env_steps,
            },
        )

    def move_to(
        self,
        arm: Literal["left", "right"],
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move one grasp TCP to absolute xyz in metres and fixed-axis XYZ RPY in radians."""
        if xyz is None and orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        start_steps = self.env_steps
        motion = self._native_call(self.env.get_motion_state)
        current_xyz, current_rotation = self._pose(arm, motion)
        target = current_xyz if xyz is None else np.asarray(xyz, dtype=float)
        rotation = (
            current_rotation
            if orientation_rpy is None
            else Rotation.from_euler("xyz", orientation_rpy).as_matrix()
        )
        translation = np.linalg.norm(target - current_xyz)
        rotation_change = Rotation.from_matrix(
            rotation @ current_rotation.T
        ).magnitude()
        substeps = 10 if translation <= 0.03 and rotation_change <= 0.1 else 25
        native_rotation = self.coordinates.world_orientation(rotation)
        world_tcp_xyz = self.coordinates.world_position(target)
        cal = self.calibration["tools"][arm]
        native_rotation = native_rotation @ np.asarray(cal["rotation_to_native"]).T
        native_xyz = world_tcp_xyz - native_rotation @ np.asarray(
            cal["offset_in_native_m"]
        )
        target_quat = quaternion_wxyz(Rotation.from_matrix(native_rotation)).tolist()

        result = self._native_call(
            self.native.move_to,
            arm=arm,
            xyz=native_xyz.tolist(),
            quat=target_quat,
            substeps=substeps,
        )
        if not self._check_execution(result) or not result.data.get("success"):
            result.data.update(
                arm=arm,
                status="error",
                reason=result.data.get("stop_reason", "motion_failed"),
                env_steps=self.env_steps - start_steps,
            )
            return result
        last_qpos = None
        result.data.pop("final_eef_xyz", None)
        result.data.pop("final_dist_m", None)
        post_motion = result.data.pop("motion_state", None)
        if post_motion is None:
            post_motion = self._native_call(self.env.get_motion_state)
        measured_xyz, measured_rotation = self._pose(arm, post_motion)
        distance = float(np.linalg.norm(measured_xyz - target))
        angle = float(Rotation.from_matrix(rotation @ measured_rotation.T).magnitude())

        # Post-trajectory settling hold steps to absorb PhysX PD lag (mirrors RoboTwin).
        settling_steps = 0
        reached = distance <= self._POSITION_TOL_M and angle <= self._ROTATION_TOL_RAD
        if last_qpos is None and not reached and not self.ended:
            targets = post_motion.get("targets", {})
            held = targets.get(f"{arm}_arm_joint_state")
            if held is not None:
                last_qpos = list(held)
        while (
            last_qpos is not None
            and not reached
            and not self.ended
            and settling_steps < self._SETTLE_MAX_STEPS
        ):
            chunk = min(
                self._SETTLE_CHUNK_STEPS,
                self._SETTLE_MAX_STEPS - settling_steps,
                max(0, self._max_episode_steps - self.env_steps),
            )
            if chunk <= 0:
                break
            before_settle = self.env_steps

            settle_res = ToolResult(
                data=self._native_call(
                    self.native._execute,
                    [{"arm": arm, "arm_qpos": last_qpos} for _ in range(chunk)],
                )
            )
            if not self._check_execution(settle_res):
                settle_res.data.setdefault("arm", arm)
                return settle_res
            delta = max(0, self.env_steps - before_settle)
            settling_steps += delta
            settle_motion = settle_res.data.pop("motion_state", None)
            if settle_motion is None:
                settle_motion = self._native_call(self.env.get_motion_state)
            measured_xyz, measured_rotation = self._pose(arm, settle_motion)
            distance = float(np.linalg.norm(measured_xyz - target))
            angle = float(
                Rotation.from_matrix(rotation @ measured_rotation.T).magnitude()
            )
            reached = (
                distance <= self._POSITION_TOL_M and angle <= self._ROTATION_TOL_RAD
            )
            if delta == 0:
                break

        status = (
            "error" if result.data.get("error") else "reached" if reached else "partial"
        )
        result.data.update(
            arm=arm,
            position_error_m=round(distance, 4),
            rotation_error_rad=round(angle, 3),
            settling_steps=settling_steps,
            env_steps=max(0, self.env_steps - start_steps),
            status=status,
            **({"reason": "not_at_target"} if status == "partial" else {}),
        )
        return result

    def set_gripper(
        self,
        arm: Literal["left", "right"],
        opening: float,
    ) -> ToolResult:
        """Set the selected gripper opening, 0 closed to 1 open, retaining both arm targets."""
        start_steps = self.env_steps
        result = self._native_call(self.native.set_gripper, arm=arm, val=opening)
        if not self._check_execution(result):
            result.data.setdefault("arm", arm)
            return result
        post_motion = result.data.pop("motion_state", None)
        if post_motion is None:
            post_motion = self._native_call(self.env.get_motion_state)
        measured = float(post_motion[f"{arm}_gripper"])
        result.data.update(
            arm=arm,
            opening=round(measured, 3),
            opening_error=round(float(opening - measured), 3),
            env_steps=max(0, self.env_steps - start_steps),
        )
        if result.data.get("error"):
            result.data["status"] = "error"
        elif not result.data.get("completed", True):
            result.data.update(
                status="partial", reason=result.data.get("stop_reason", "incomplete")
            )
        elif abs(measured - opening) <= 0.05:
            result.data["status"] = "reached"
        else:
            result.data.update(status="partial", reason="opening_differs")
        if (
            opening == 0
            and result.data.get("completed", True)
            and result.data.get("stop_reason") == "completed"
            and result.data["status"] != "error"
        ):
            result.data["grasp_status"] = "unverified"
        return result


@contextmanager
def open_episode(
    task: Mapping[str, Any], *, max_episode_steps: int = 700, cache=None, **options: Any
) -> Iterator[R1Toolkit]:
    """Use the same scene, planner and execution receipts as the RoboDojo CLI."""
    name = task.get("task_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Expected a RoboDojo task_name")
    args = env_server.build_parser().parse_args([])
    args.task = name
    args.layout = task.get("layout", 0)
    args.seed = task.get("seed", 0)
    args.env_cfg_type = task.get("env_cfg_type", "arx_x5")
    args.random = task.get("random", False)
    if (
        any(type(i) is not int or i < 0 for i in (args.layout, args.seed))
        or type(args.random) is not bool
        or args.env_cfg_type not in ("arx_x5", "aloha")
    ):
        raise ValueError("Invalid RoboDojo layout, seed, random or env_cfg_type")
    args.source_root = os.environ.get("ROBODOJO_SOURCE_ROOT")
    if problem := validate_task(name, args.source_root):
        raise ValueError(problem)
    require_isaac_eula()
    args.cuda_device = int(os.environ.get("EMBODY_SIM_GPU", "0"))
    args.max_episode_steps = max_episode_steps
    args.headless = args.enable_cameras = True
    if cache is not None:
        cache.close()
    with (
        TemporaryDirectory(prefix="rpent-robodojo-") as args.save_dir,
        closing(env_server.make_env(args)) as native,
    ):
        env = RoboDojoEnvClient(
            LocalClient(RoboDojoEnvFacade(native)),
            expected_meta=native.get_env_meta(),
            record_vpp2_history=False,
        )
        calibration = calibrate(native.env)
        with bind_episode(
            RoboDojoPrimitives,
            env,
            Path(__file__).parent / "prompts" / "r1.md",
            init_state_id=args.layout,
            max_episode_steps=max_episode_steps,
            primitive_options={
                "calibration": calibration,
                "jaw_reader": lambda: measure_jaws(native.env, calibration["tools"]),
            },
            **options,
        ) as kit:
            yield kit
