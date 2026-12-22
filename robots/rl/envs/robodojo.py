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

from collections.abc import Mapping
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.sim.robodojo.access import CAMERAS, public_episode_budget
from robots.rl.geometry import Coordinates, pose_matrix, rpy_of
from robots.rl.perception import RecordedPerception
from robots.robodojo.primitives import RoboDojoPrimitives as NativePrimitives
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.transforms import quaternion_wxyz

Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]


class RoboDojoRLPrimitives(RecordedPerception):
    """Episode adapter using RoboDojo's native planner, acknowledged actions, and RGB-D."""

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
        self.calibration = self.env.coordinate_calibration()
        self.coordinates = Coordinates.from_control(self.calibration)
        self._save_artifact(
            "coordinates.json",
            {**self.coordinates.metadata(), "calibration": self.calibration},
            None,
        )
        self._captured: dict[str, Any] | None = None
        self._last_robot_state: dict[str, Any] | None = None
        self._cached_status: dict[str, Any] | None = None
        self._progress_score: float = 0.0

    def _ingest_status(self, status: Mapping[str, Any] | None) -> None:
        if status is None:
            return
        self._cached_status = dict(status)
        if "step" in status:
            self.env_steps = int(status["step"])
        self._success |= bool(status.get("success", False))
        if status.get("env_end_reason") in {"physics_diverged", "unstable"}:
            self._progress_score = 0.0
            return
        raw_score = status.get("score")
        if raw_score is not None:
            try:
                val = float(raw_score)
                if np.isfinite(val):
                    self._progress_score = float(np.clip(val, 0.0, 1.0))
            except (TypeError, ValueError):
                pass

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

    def _abnormally_terminated(self) -> bool:
        if self._success:
            return False
        if self.infrastructure_error is not None:
            return True
        status = self._cached_status or {}
        if status.get("env_end_reason") in {"physics_diverged", "unstable"}:
            return True
        if bool(status.get("terminated")) and not bool(status.get("truncated")):
            return True
        if (
            bool(getattr(self.env, "episode_ended", False))
            and not bool(status.get("truncated"))
            and "step_limit" in status
            and self.env_steps < int(status["step_limit"])
            and self.env_steps < self._max_episode_steps
        ):
            return True
        return False

    def progress(self) -> float | None:
        if self.infrastructure_error is None and self._cached_status is None:
            self._get_status(refresh=True)
        if self._success:
            return 1.0
        if self._abnormally_terminated():
            return 0.0
        return self._progress_score

    @property
    def ended(self) -> bool:
        return (
            self.native_success()
            or self._abnormally_terminated()
            or bool(getattr(self.env, "episode_ended", False))
            or self.env_steps >= self._max_episode_steps
        )

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Propagate native RoboDojo step-limit truncation alongside RPent's budget."""
        del state
        status = self._cached_status or {}
        is_diverged = status.get("env_end_reason") in {"physics_diverged", "unstable"}
        abnormal = self._abnormally_terminated()
        terminated = self.native_success() or (abnormal and not is_diverged)
        truncated = not terminated and (
            is_diverged
            or bool(getattr(self.env, "episode_ended", False))
            or bool(status.get("truncated"))
            or self.env_steps >= self._max_episode_steps
        )
        return {"terminated": terminated, "truncated": truncated}

    def jaw_mm(self) -> dict[str, float]:
        cached = getattr(self, "_last_jaw_mm", None)
        if cached is not None:
            return dict(cached)
        motion = self._native_call(self.env.get_motion_state)
        return self._extract_jaw_mm(motion)

    def _extract_jaw_mm(self, motion: Mapping[str, Any]) -> dict[str, float]:
        jaw_map: dict[str, float] = {}
        tools_cal = self.calibration.get("tools", {})
        for arm in ("left", "right"):
            if f"{arm}_jaw_mm" in motion:
                jaw_map[arm] = round(float(motion[f"{arm}_jaw_mm"]), 1)
            else:
                max_jaw_mm = float(tools_cal.get(arm, {}).get("max_jaw_mm", 88.0))
                opening = float(np.clip(motion[f"{arm}_gripper"], 0.0, 1.0))
                jaw_map[arm] = round(opening * max_jaw_mm, 1)
        return jaw_map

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
        self._last_jaw_mm = self._extract_jaw_mm(motion)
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

    def _run_trajectory_updates(
        self, arm: Literal["left", "right"], updates: list[dict[str, Any]]
    ) -> ToolResult:
        """Execute joint/gripper updates via batched no-render RPC when available."""
        batch_fn = getattr(self.env, "step_joint_trajectory", None)
        if callable(batch_fn):
            self._check_cancelled()
            receipt = self._native_call(
                batch_fn,
                arm,
                updates,
                expected_step=self.env_steps,
                render=False,
            )
            self._ingest_status(receipt.get("episode_status"))
            stop_reason = (
                "rejected"
                if receipt.get("rejection")
                else "native_success"
                if receipt.get("terminated")
                else "episode_end"
                if receipt.get("truncated")
                else "completed"
            )
            return ToolResult(
                data={
                    "success": not receipt.get("rejection"),
                    "completed": stop_reason == "completed",
                    "executed_steps": int(receipt.get("executed_actions", 0)),
                    "episode_status": receipt.get("episode_status"),
                    "stop_reason": stop_reason,
                    **(
                        {"motion_state": receipt["motion_state"]}
                        if "motion_state" in receipt
                        else {}
                    ),
                    **(
                        {"error": receipt["rejection"]}
                        if receipt.get("rejection")
                        else {}
                    ),
                }
            )
        # Fallback for mock / legacy clients without step_joint_trajectory.
        result = ToolResult(
            data=self._native_call(
                self.native._execute, [{"arm": arm, **u} for u in updates]
            )
        )
        return result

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

        if callable(getattr(self.env, "move_arm_cartesian", None)):
            self._check_cancelled()
            receipt = self._native_call(
                self.env.move_arm_cartesian,
                arm,
                goal_tcp_world_xyz=world_tcp_xyz.tolist(),
                goal_native_quat=target_quat,
                tool_offset_in_native_m=list(cal["offset_in_native_m"]),
                expected_step=self.env_steps,
            )
            self._ingest_status(receipt.get("episode_status"))
            stop_reason = (
                "rejected"
                if receipt.get("rejection")
                else "native_success"
                if receipt.get("terminated")
                else "episode_end"
                if receipt.get("truncated")
                else "completed"
            )
            result = ToolResult(
                data={
                    "success": not receipt.get("rejection"),
                    "completed": stop_reason == "completed",
                    "executed_steps": int(receipt.get("executed_actions", 0)),
                    "episode_status": receipt.get("episode_status"),
                    "stop_reason": stop_reason,
                    **(
                        {"error": receipt["rejection"]}
                        if receipt.get("rejection")
                        else {}
                    ),
                }
            )
            if not self._check_execution(result):
                result.data.setdefault("arm", arm)
                return result
            post_motion = receipt.get("motion_state") or self._native_call(
                self.env.get_motion_state
            )
            measured_xyz, measured_rotation = self._pose(arm, post_motion)
            distance = float(np.linalg.norm(measured_xyz - target))
            angle = float(
                Rotation.from_matrix(rotation @ measured_rotation.T).magnitude()
            )
            reached = receipt.get("outcome") == "reached" or (
                distance <= self._POSITION_TOL_M and angle <= self._ROTATION_TOL_RAD
            )
            status = (
                "error"
                if result.data.get("error")
                else "reached"
                if reached
                else "partial"
            )
            result.data.update(
                arm=arm,
                position_error_m=round(distance, 4),
                rotation_error_rad=round(angle, 3),
                settling_steps=0,
                env_steps=max(0, self.env_steps - start_steps),
                status=status,
                **({"reason": "not_at_target"} if status == "partial" else {}),
            )
            return result

        last_qpos: list[float] | None = None
        if callable(getattr(self.env, "step_joint_trajectory", None)):
            self._check_cancelled()
            planned = self._native_call(
                self.env.plan_arm_path, arm, [*native_xyz.tolist(), *target_quat]
            )
            if planned["status"] != "Success" or not len(planned.get("position") or ()):
                return ToolResult(
                    data={
                        "arm": arm,
                        "status": "partial",
                        "reason": "plan_failed",
                        "stop_reason": "plan_failed",
                        "plan_status": planned.get("status"),
                        "env_steps": 0,
                    }
                )
            path = np.asarray(planned["position"], dtype=float)
            if len(path) > substeps:
                path = path[np.linspace(0, len(path) - 1, substeps).astype(int)]
            last_qpos = path[-1].tolist()
            result = self._run_trajectory_updates(
                arm, [{"arm_qpos": q.tolist()} for q in path]
            )
            result.data.update(plan_status=planned["status"], waypoints=len(path))
        else:
            result = self._native_call(
                self.native.move_to,
                arm=arm,
                xyz=native_xyz.tolist(),
                quat=target_quat,
                substeps=substeps,
            )
        stop_reason = result.data.get("stop_reason")
        if stop_reason == "cancelled":
            raise ToolCancelled(result.data.get("error", "cancelled"))
        if not self._check_execution(result):
            result.data.setdefault("arm", arm)
            return result
        if stop_reason == "plan_failed":
            result.data.update(
                arm=arm,
                status="partial",
                reason=stop_reason,
                env_steps=max(0, self.env_steps - start_steps),
            )
            return result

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
            settle_res = self._run_trajectory_updates(
                arm, [{"arm_qpos": last_qpos} for _ in range(chunk)]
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
        if callable(getattr(self.env, "move_gripper", None)):
            self._check_cancelled()
            receipt = self._native_call(
                self.env.move_gripper,
                arm,
                float(opening),
                expected_step=self.env_steps,
            )
            self._ingest_status(receipt.get("episode_status"))
            stop_reason = (
                "rejected"
                if receipt.get("rejection")
                else "native_success"
                if receipt.get("terminated")
                else "episode_end"
                if receipt.get("truncated")
                else "completed"
            )
            result = ToolResult(
                data={
                    "success": not receipt.get("rejection"),
                    "completed": stop_reason == "completed",
                    "executed_steps": int(receipt.get("executed_actions", 0)),
                    "episode_status": receipt.get("episode_status"),
                    "stop_reason": stop_reason,
                    "motion_state": receipt.get("motion_state"),
                    **(
                        {"error": receipt["rejection"]}
                        if receipt.get("rejection")
                        else {}
                    ),
                }
            )
        elif callable(getattr(self.env, "step_joint_trajectory", None)):
            measured_start = float(
                self._native_call(self.env.get_motion_state)[f"{arm}_gripper"]
            )
            current = float(np.clip(measured_start, 0.0, 1.0))
            if abs(current - float(opening)) <= 0.02:
                out = {
                    "arm": arm,
                    "opening": round(current, 3),
                    "opening_error": round(float(opening - current), 3),
                    "env_steps": 0,
                    "status": "reached",
                    "completed": True,
                    "stop_reason": "completed",
                }
                if opening == 0:
                    out["grasp_status"] = "unverified"
                return ToolResult(data=out)
            values = np.linspace(current, float(opening), 11)[1:]
            result = self._run_trajectory_updates(
                arm, [{"gripper": float(v)} for v in values]
            )
        else:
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
