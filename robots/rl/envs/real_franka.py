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

"""Real single-arm Franka + Robotiq/Franka-Hand RL-v2 adapter (2x RealSense RGB-D).

Supports:
1. ``RPCRealSingleFrankaBackend`` (connected to ``robots.franka.env_server``);
2. ``RPCRealSingleArmOnDualBackend`` (driving either the ``right`` or ``left`` arm
   of ``robots.dual_franka.env_server`` in that arm's native ``panda_link0`` General
   Frame while keeping the idle arm parked);
3. In-process / mock ``FrankaEnv`` drivers for offline ``--dry-run-mock`` testing.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from robots.rl.envs.real_franka_common import (
    ConfirmMoveFn,
    RobotiqGeometryConfig,
    SafetyConfig,
    gripper_outcome,
    load_easy_handeye_entry,
    matrix_to_pose_xyzw,
    normalize_realsense_depth_m,
    o_t_ee_to_flange_matrix,
    o_t_ee_to_tcp_pose,
    pose_xyzw_to_matrix,
    resolve_eye_on_hand_parent_matrix,
    resolve_parallel_jaw_orientation,
    tcp_to_o_t_ee_pose,
    validate_controller,
    waypoint_request,
    wrench_exceeds_limit,
)
from robots.rl.envs.real_perception import TabletopPerception
from robots.rl.envs.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from robots.rl.geometry import Coordinates, rpy_of
from robots.rl.sim2real import Sim2RealPerturbationConfig
from rpent.tools import ToolResult


class RealFrankaRLPrimitives(CartesianServoMixin, TabletopPerception):
    """Single-arm physical Franka adapter matching the unified RL-v2 contract."""

    cameras = ("third_person", "wrist")
    defer_unrecorded_capture = True

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled: Callable[[], None],
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
        robotiq_cfg: RobotiqGeometryConfig | Mapping[str, Any] | None = None,
        safety_cfg: SafetyConfig | Mapping[str, Any] | None = None,
        table_height_above_base_m: float = 0.0,
        camera_raw_keys: Mapping[str, str] | None = None,
        camera_calibrations: Mapping[str, str | np.ndarray] | None = None,
        confirm_move_fn: ConfirmMoveFn | None = None,
        controller: str = "impedance",
        sim2real: Sim2RealPerturbationConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.controller = validate_controller(controller)
        self.robotiq = (
            robotiq_cfg
            if isinstance(robotiq_cfg, RobotiqGeometryConfig)
            else RobotiqGeometryConfig.from_mapping(robotiq_cfg)
        )
        self.safety = (
            safety_cfg
            if isinstance(safety_cfg, SafetyConfig)
            else SafetyConfig.from_mapping(safety_cfg)
        )
        self._config = ControlConfig(
            position_step_m=self.safety.max_step_m,
            rotation_step_rad=self.safety.max_step_rad,
            position_tolerance_m=self.safety.position_tolerance_m,
            rotation_tolerance_rad=self.safety.rotation_tolerance_rad,
            max_motion_steps=self.safety.max_motion_steps,
            opening_tolerance=self.safety.opening_tolerance,
        )
        effective_s2r = (
            sim2real
            if sim2real is not None
            else Sim2RealPerturbationConfig.real_robot_filter()
        )
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
            sim2real=effective_s2r,
        )
        self.tool_rotation = self.robotiq.tool_rotation()
        self.coordinates = Coordinates.from_control(
            {
                "coordinate_calibration": {
                    "base_xyz": [0.0, 0.0, 0.0],
                    "base_rotation": np.eye(3).tolist(),
                    "table_top_xyz": [0.45, 0.0, float(table_height_above_base_m)],
                    "tcp": "robotiq_inner_contact_pad_midpoint",
                }
            }
        )
        self._camera_raw_keys = {
            "third_person": "third_person",
            "wrist": "wrist_1",
            **(dict(camera_raw_keys) if camera_raw_keys else {}),
        }
        self._ext_cal: dict[str, np.ndarray] = {}
        self._ext_cal_frame: dict[str, Literal["o_t_ee", "flange"]] = {}
        for cam_name, source in (camera_calibrations or {}).items():
            if isinstance(source, np.ndarray):
                self._ext_cal[cam_name] = np.asarray(source, dtype=np.float64)
                self._ext_cal_frame[cam_name] = "o_t_ee"
            else:
                mat, hint = load_easy_handeye_entry(source)
                self._ext_cal[cam_name] = mat
                self._ext_cal_frame[cam_name] = hint
        self._obs_accepts_key = False
        obs_fn = getattr(self.env, "get_live_camera_observation", None)
        if callable(obs_fn):
            try:
                self._obs_accepts_key = (
                    "requested_key" in inspect.signature(obs_fn).parameters
                )
            except (TypeError, ValueError):
                self._obs_accepts_key = False
        self._confirm_move_fn = confirm_move_fn
        self._operator_done = False
        self._operator_success = False
        self._opening_target = self._read_opening()
        self._commanded_rot_gen = self.measure().rotation.copy()
        self._save_artifact(
            "coordinates.json",
            {
                **self.coordinates.metadata(),
                "tool_rotation_to_native_flange": self.tool_rotation.tolist(),
                "f_t_ee": self.robotiq.f_t_ee_matrix().tolist(),
                "gripper_mode": self.robotiq.gripper_mode,
            },
            None,
        )

    def mark_operator_complete(self, *, success: bool = True) -> None:
        """Signal episode completion from the operator hotkey/CLI loop."""
        self._operator_done = True
        self._operator_success = bool(success)
        self._success |= self._operator_success

    def native_success(self) -> bool:
        return self._success

    @property
    def ended(self) -> bool:
        return self._operator_done or self.env_steps >= self._max_episode_steps

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        del state
        terminated = self._operator_done and self._operator_success
        truncated = (not terminated) and (
            self._operator_done or self.env_steps >= self._max_episode_steps
        )
        return {"terminated": terminated, "truncated": truncated}

    def _read_o_t_ee_matrix(self) -> np.ndarray:
        pose = self.env.get_tcp_pose()
        return pose_xyzw_to_matrix(pose)

    def _read_flange_matrix(self) -> np.ndarray:
        return o_t_ee_to_flange_matrix(self._read_o_t_ee_matrix(), self.robotiq)

    def _read_opening(self) -> float:
        getter = getattr(self.env, "get_gripper_position", None)
        if callable(getter):
            return float(np.clip(getter(), 0.0, 1.0))
        st = getattr(self.env, "_franka_state", None)
        if st is not None and getattr(st, "gripper_position", None) is not None:
            max_m = max(self.robotiq.max_jaw_mm / 1000.0, 1e-4)
            raw_val = float(st.gripper_position)
            norm_val = raw_val / max_m if raw_val <= 0.20 else raw_val
            return float(np.clip(norm_val, 0.0, 1.0))
        return 1.0 if bool(self.env.get_gripper_open()) else 0.0

    def _read_wrench(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        wrench_fn = getattr(self.env, "get_wrench", None)
        if callable(wrench_fn):
            return wrench_fn()
        st = getattr(self.env, "_franka_state", None)
        if st is None:
            return None, None
        return getattr(st, "tcp_force", None), getattr(st, "tcp_torque", None)

    def _measure_native(self) -> Measurement:
        flange = self._read_flange_matrix()
        return Measurement(flange[:3, 3], flange[:3, :3], self._read_opening())

    def measure(self) -> Measurement:
        o_t_ee = self._read_o_t_ee_matrix()
        opening = self._read_opening()
        tcp_xyz, tool_rot = o_t_ee_to_tcp_pose(o_t_ee, opening, self.robotiq)
        return Measurement(
            self.coordinates.points(tcp_xyz),
            self.coordinates.orientation(tool_rot),
            opening,
        )

    def jaw_mm(self) -> float:
        return round(self._read_opening() * self.robotiq.max_jaw_mm, 1)

    def robot_state(self) -> dict[str, Any]:
        return {
            **self.measure().state(),
            "env_steps": self.env_steps,
        }

    def _send_o_t_ee_pose(
        self,
        o_t_ee_mat: np.ndarray,
        *,
        use_rpc_tolerances: bool = False,
    ) -> None:
        pose_xyzw = matrix_to_pose_xyzw(o_t_ee_mat).astype(np.float32)
        move_fn = getattr(self.env, "move_to_pose", None)
        if callable(move_fn):
            if use_rpc_tolerances:
                try:
                    sig = inspect.signature(move_fn)
                    if "pos_tolerance_m" in sig.parameters:
                        move_fn(
                            pose_xyzw,
                            pos_tolerance_m=self.safety.position_tolerance_m,
                            rot_tolerance_rad=self.safety.rotation_tolerance_rad,
                            timeout_s=6.5,
                        )
                    else:
                        move_fn(pose_xyzw)
                except (TypeError, ValueError):
                    move_fn(pose_xyzw)
            else:
                move_fn(pose_xyzw)
        elif callable(getattr(self.env, "_move_action", None)):
            self.env._move_action(pose_xyzw)
        else:
            raise RuntimeError("Real Franka env lacks move_to_pose/_move_action")
        if callable(getattr(self.env, "_read_robot", None)):
            self.env._franka_state = self.env._read_robot()
        self.env_steps += 1

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        raise NotImplementedError

    def _step(self, action: np.ndarray) -> None:
        raise NotImplementedError

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move the gripper pad-midpoint TCP to absolute General-Frame pose (m, rad)."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        inv_fn = getattr(self.env, "invalidate_cache", None)
        if callable(inv_fn):
            inv_fn()
        start = self.measure()
        req_xyz = start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        clipped_xyz, was_clipped = self.safety.clip_tcp_general(req_xyz)
        if self.controller == "waypoint":
            target_rot_gen = (
                start.rotation
                if orientation_rpy is None
                else Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
        elif orientation_rpy is not None:
            raw_target_rot_gen = Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            q7_rad: float | None = None
            q_fn = getattr(self.env, "get_joint_positions", None)
            if callable(q_fn):
                q_arr = q_fn()
                if q_arr is not None and len(q_arr) >= 7:
                    q7_rad = float(q_arr[6])
            target_rot_gen = resolve_parallel_jaw_orientation(
                start.rotation, raw_target_rot_gen, q7_rad=q7_rad
            )
            self._commanded_rot_gen = target_rot_gen.copy()
        else:
            target_rot_gen = self._commanded_rot_gen.copy()
        disp = float(np.linalg.norm(clipped_xyz - start.xyz))
        if self._confirm_move_fn is not None:
            if not self._confirm_move_fn(
                "arm", clipped_xyz, rpy_of(target_rot_gen), disp
            ):
                return ToolResult(
                    data={
                        "status": "partial",
                        "reason": "operator_rejected",
                        "env_steps": 0,
                        "position_error_m": round(disp, 4),
                    }
                )

        target_world_xyz = self.coordinates.world_position(clipped_xyz)
        target_world_tool = self.coordinates.world_orientation(target_rot_gen)
        start_steps = self.env_steps
        reason: str | None = None
        pos_err = disp
        rot_err = 0.0

        use_rpc_chunks = bool(getattr(self.env, "rpc_smooth_chunks", False))
        if self.controller == "waypoint":
            self._check_cancelled()
            request = waypoint_request(
                target_world_xyz,
                target_world_tool if orientation_rpy is not None else None,
                start.opening,
                self.robotiq,
                self.safety,
                self.coordinates,
            )
            result = self.env.move_native_pose(request)
            self.env_steps += 1
            if result.get("aborted") or result.get("blocked"):
                reason = "blocked" if result.get("blocked") else "aborted"
                actual = self.measure()
                pos_err = float(np.linalg.norm(clipped_xyz - actual.xyz))
                rot_err = float(
                    Rotation.from_matrix(target_rot_gen @ actual.rotation.T).magnitude()
                )
            else:
                pos_err = result["final_error_m"]
                rot_err = result["final_error_rad"]
                if not result["target_reached"]:
                    reason = "tracking_error"
        elif use_rpc_chunks:
            self._check_cancelled()
            if self.ended:
                reason = self._ended_reason()
            else:
                opening = self._read_opening()
                o_t_ee = self._read_o_t_ee_matrix()
                cur_tcp, cur_tool = o_t_ee_to_tcp_pose(o_t_ee, opening, self.robotiq)
                pos_err = float(np.linalg.norm(target_world_xyz - cur_tcp))
                rot_err = float(
                    Rotation.from_matrix(target_world_tool @ cur_tool.T).magnitude()
                )
                if (
                    pos_err > self.safety.position_tolerance_m
                    or rot_err > self.safety.rotation_tolerance_rad
                ):
                    cmd_o_t_ee = tcp_to_o_t_ee_pose(
                        target_world_xyz, target_world_tool, opening, self.robotiq
                    )
                    self._send_o_t_ee_pose(cmd_o_t_ee, use_rpc_tolerances=True)
                    o_t_ee = self._read_o_t_ee_matrix()
                    opening = self._read_opening()
                    cur_tcp, cur_tool = o_t_ee_to_tcp_pose(
                        o_t_ee, opening, self.robotiq
                    )
                    pos_err = float(np.linalg.norm(target_world_xyz - cur_tcp))
                    rot_err = float(
                        Rotation.from_matrix(target_world_tool @ cur_tool.T).magnitude()
                    )
                    force, torque = self._read_wrench()
                    if wrench_exceeds_limit(force, torque, self.safety):
                        reason = "blocked"
                    elif (
                        pos_err > self.safety.position_tolerance_m
                        or rot_err > self.safety.rotation_tolerance_rad
                    ):
                        reason = "max_steps"
        else:
            step_cap_m = self.safety.max_step_m
            step_cap_rad = self.safety.max_step_rad
            max_iters = self.safety.max_motion_steps
            for step_i in range(max_iters):
                self._check_cancelled()
                if self.ended:
                    reason = self._ended_reason()
                    break
                o_t_ee = self._read_o_t_ee_matrix()
                opening = self._read_opening()
                cur_tcp, cur_tool = o_t_ee_to_tcp_pose(o_t_ee, opening, self.robotiq)
                dp = target_world_xyz - cur_tcp
                rotvec = Rotation.from_matrix(
                    target_world_tool @ cur_tool.T
                ).as_rotvec()
                pos_err = float(np.linalg.norm(dp))
                rot_err = float(np.linalg.norm(rotvec))
                if (
                    pos_err <= self.safety.position_tolerance_m
                    and rot_err <= self.safety.rotation_tolerance_rad
                ):
                    break
                force, torque = self._read_wrench()
                if step_i > 0 and wrench_exceeds_limit(force, torque, self.safety):
                    reason = "blocked"
                    break
                next_tcp = cur_tcp + _clip_norm(dp, step_cap_m)
                next_tool = (
                    Rotation.from_rotvec(_clip_norm(rotvec, step_cap_rad)).as_matrix()
                    @ cur_tool
                )
                cmd_o_t_ee = tcp_to_o_t_ee_pose(
                    next_tcp, next_tool, opening, self.robotiq
                )
                self._send_o_t_ee_pose(cmd_o_t_ee)
            else:
                o_t_ee = self._read_o_t_ee_matrix()
                opening = self._read_opening()
                cur_tcp, cur_tool = o_t_ee_to_tcp_pose(o_t_ee, opening, self.robotiq)
                pos_err = float(np.linalg.norm(target_world_xyz - cur_tcp))
                rot_err = float(
                    Rotation.from_matrix(target_world_tool @ cur_tool.T).magnitude()
                )
                if (
                    pos_err > self.safety.position_tolerance_m
                    or rot_err > self.safety.rotation_tolerance_rad
                ):
                    reason = "max_steps"

        if reason is None and was_clipped:
            reason = "workspace_limit"
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": self.env_steps - start_steps,
                "position_error_m": round(pos_err, 4),
                "rotation_error_rad": round(rot_err, 3),
            }
        )

    def set_gripper(self, opening: float) -> ToolResult:
        """Command gripper in either continuous (0..1) or binary (<0.5/>=0.5) mode."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        self._check_cancelled()
        target_opening = float(np.clip(opening, 0.0, 1.0))
        start_steps = self.env_steps
        binary_mismatch = False
        if self.robotiq.gripper_mode == "binary":
            binary_target = 1.0 if target_opening >= 0.5 else 0.0
            binary_mismatch = (
                abs(target_opening - binary_target) > self.safety.opening_tolerance
            )
            cmd_open = binary_target >= 0.5
            if callable(getattr(self.env, "set_gripper", None)):
                self.env.set_gripper(open=cmd_open)
            elif callable(getattr(self.env, "_binary_gripper_action", None)):
                self.env._binary_gripper_action(1.0 if cmd_open else -1.0)
            self._opening_target = binary_target
        else:
            if callable(getattr(self.env, "set_gripper_width", None)):
                self.env.set_gripper_width(target_opening)
            elif callable(getattr(self.env, "set_gripper_position", None)):
                self.env.set_gripper_position(target_opening)
            elif callable(getattr(self.env, "set_gripper", None)):
                self.env.set_gripper(open=target_opening >= 0.5)
            self._opening_target = target_opening
        if callable(getattr(self.env, "_read_robot", None)):
            self.env._franka_state = self.env._read_robot()
        self.env_steps += 1

        measured = self._read_opening()
        err = target_opening - measured
        feedback = getattr(self.env, "get_gripper_feedback", None)
        return ToolResult(
            data={
                **gripper_outcome(
                    measured=measured,
                    target=self._opening_target,
                    tolerance=self.safety.opening_tolerance,
                    binary_mismatch=binary_mismatch,
                    feedback=feedback() if callable(feedback) else None,
                ),
                "opening": round(measured, 3),
                "opening_error": round(err, 3),
                "env_steps": self.env_steps - start_steps,
            }
        )

    def capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Acquire aligned RGB-D frame from RealSense + hand-eye extrinsic in panda_link0."""
        raw_key = self._camera_raw_keys[camera]
        if self._obs_accepts_key:
            frames, depths = self.env.get_live_camera_observation(requested_key=raw_key)
        else:
            frames, depths = self.env.get_live_camera_observation()
        meta_all = self.env.get_camera_metadata() or {}
        if (
            isinstance(meta_all.get("raw_cameras"), Mapping)
            and raw_key in meta_all["raw_cameras"]
        ):
            cam_meta = dict(meta_all["raw_cameras"][raw_key])
        elif (
            isinstance(meta_all.get("cameras"), Mapping)
            and raw_key in meta_all["cameras"]
        ):
            cam_meta = dict(meta_all["cameras"][raw_key])
        else:
            cam_meta = dict(meta_all.get(raw_key) or {})

        rgb = np.asarray(frames[raw_key], dtype=np.uint8)
        if raw_key not in depths or depths[raw_key] is None:
            return rgb, None, {"env_steps": self.env_steps}

        depth_m = normalize_realsense_depth_m(
            depths[raw_key],
            depth_scale=float(cam_meta.get("depth_scale", 1.0)),
            depth_unit=cam_meta.get("depth_unit"),
        )

        if camera in self._ext_cal:
            t_cal = self._ext_cal[camera]
            if camera == "wrist":
                parent_mat = resolve_eye_on_hand_parent_matrix(
                    self._read_o_t_ee_matrix(),
                    self._read_opening(),
                    self.robotiq,
                    self._ext_cal_frame.get("wrist", "o_t_ee"),
                )
                cam2world = parent_mat @ t_cal
            else:
                base_from_right = getattr(self.env, "base_from_right_base", None)
                cam2world = (
                    np.asarray(base_from_right, dtype=np.float64) @ t_cal
                    if base_from_right is not None
                    else t_cal
                )
        elif cam_meta.get("extrinsic_cam2base") is not None:
            cam2world = np.asarray(cam_meta["extrinsic_cam2base"], dtype=np.float64)
        else:
            raise ValueError(
                f"Missing hand-eye calibration for real Franka camera {camera!r}"
            )

        k_mat = cam_meta.get("intrinsic_K") or cam_meta.get("intrinsics")
        if k_mat is None:
            raise ValueError(f"Missing intrinsic_K metadata for camera {camera!r}")
        calibration = {
            "intrinsic_K": np.asarray(k_mat, dtype=np.float64).tolist(),
            "extrinsic_cam2world": cam2world.tolist(),
            "camera_axes": "+X right, +Y down, +Z forward",
            "raw_point_map_frame": "panda_link0",
            "raw_point_map_unit": "m",
            "env_steps": self.env_steps,
        }
        return rgb, np.asarray(depth_m, dtype=np.float32), calibration
