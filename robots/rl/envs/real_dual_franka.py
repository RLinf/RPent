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

"""Real dual-arm Franka + dual Robotiq 2F-85 RL-v2 adapter (3x RealSense RGB-D).

Bridges ``RPCRealDualFrankaBackend`` (or mock ``DualFrankaTCPEnv``) onto the
unified mount-midpoint General Frame (``+X`` forward, ``+Y`` robot left, ``+Z`` up),
matching ``robotwin``, ``robodojo``, dual-arm ``robouniverse``, and dual-arm
``maniskill`` identically.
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
    compute_dual_franka_coordinates,
    gripper_outcome,
    load_easy_handeye_entry,
    matrix_to_pose_xyzw,
    normalize_realsense_depth_m,
    o_t_ee_to_tcp_pose,
    parse_relative_transform,
    pose_xyzw_to_matrix,
    resolve_eye_on_hand_parent_matrix,
    resolve_parallel_jaw_orientation,
    tcp_to_o_t_ee_pose,
    validate_controller,
    waypoint_request,
    wrench_exceeds_limit,
)
from robots.rl.envs.real_perception import TabletopPerception
from robots.rl.envs.servo import _clip_norm
from robots.rl.geometry import rpy_of
from robots.rl.sim2real import Sim2RealPerturbationConfig
from rpent.tools import ToolResult

ArmSide = Literal["left", "right"]


class RealDualFrankaRLPrimitives(TabletopPerception):
    """Dual-arm physical Franka + Robotiq 2F-85 adapter (3x RealSense RGB-D)."""

    cameras = ("overview", "left_wrist", "right_wrist")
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
        t_right_from_left: Any,
        controller: str = "impedance",
        table_height_in_right_base_m: float = 0.0,
        robotiq_cfg: RobotiqGeometryConfig | Mapping[str, Any] | None = None,
        safety_cfg: SafetyConfig | Mapping[str, Any] | None = None,
        camera_raw_keys: Mapping[str, str] | None = None,
        camera_calibrations: Mapping[str, str | np.ndarray] | None = None,
        confirm_move_fn: ConfirmMoveFn | None = None,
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
        # Internal world frame inside this adapter is right_base; self.coordinates
        # shifts origin to the midpoint of left_base and right_base (+X forward,
        # +Y toward left_base, +Z up) so the VLM always reasons in midpoint frame.
        self.t_right_from_left = parse_relative_transform(t_right_from_left)
        self.t_left_from_right = np.linalg.inv(self.t_right_from_left)
        self.coordinates = compute_dual_franka_coordinates(
            self.t_right_from_left,
            table_height_in_right_base_m=table_height_in_right_base_m,
        )
        self.tool_rotation = self.robotiq.tool_rotation()
        self._camera_raw_keys = {
            "overview": "d455",
            "left_wrist": "left_wrist",
            "right_wrist": "right_wrist",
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
        self._snap_accepts_key = False
        snap_fn = getattr(self.env, "get_raw_camera_snapshot", None)
        if callable(snap_fn):
            try:
                self._snap_accepts_key = (
                    "requested_key" in inspect.signature(snap_fn).parameters
                )
            except (TypeError, ValueError):
                self._snap_accepts_key = False
        self._confirm_move_fn = confirm_move_fn
        self._operator_done = False
        self._operator_success = False
        self._opening_targets: dict[ArmSide, float] = {
            "left": self._read_opening("left"),
            "right": self._read_opening("right"),
        }
        self._commanded_rot_gen: dict[ArmSide, np.ndarray] = {
            "left": self._measure_arm("left")[1].copy(),
            "right": self._measure_arm("right")[1].copy(),
        }
        self._save_artifact(
            "coordinates.json",
            {
                **self.coordinates.metadata(),
                "t_right_from_left": self.t_right_from_left.tolist(),
                "tool_rotation_to_native_flange": self.tool_rotation.tolist(),
                "f_t_ee": self.robotiq.f_t_ee_matrix().tolist(),
                "gripper_mode": self.robotiq.gripper_mode,
            },
            None,
        )

    def mark_operator_complete(self, *, success: bool = True) -> None:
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

    def _arm_index(self, arm: ArmSide) -> int:
        return 0 if arm == "left" else 1

    def _read_o_t_ee_in_right_base(self, arm: ArmSide) -> np.ndarray:
        """Read ``arm`` ``O_T_EE`` 4x4 pose expressed in the shared ``right_base`` world frame."""
        if callable(getattr(self.env, "get_arm_tcp_pose", None)):
            raw = pose_xyzw_to_matrix(self.env.get_arm_tcp_pose(arm))
        else:
            states = self.env.get_arm_states()
            st = (
                states[arm]
                if isinstance(states, Mapping)
                else states[self._arm_index(arm)]
            )
            pose = st["tcp_pose"] if isinstance(st, Mapping) else st.tcp_pose
            raw = pose_xyzw_to_matrix(pose)
        # RPCRealDualFrankaBackend sets poses_in_right_base=True because
        # DualFrankaEnvServer already converts left_arm['tcp_pose'] into right_base.
        if arm == "left" and not bool(getattr(self.env, "poses_in_right_base", False)):
            return self.t_right_from_left @ raw
        return raw

    def _read_opening(self, arm: ArmSide) -> float:
        if callable(getattr(self.env, "get_arm_gripper_position", None)):
            return float(np.clip(self.env.get_arm_gripper_position(arm), 0.0, 1.0))
        states = self.env.get_arm_states()
        st = (
            states[arm] if isinstance(states, Mapping) else states[self._arm_index(arm)]
        )
        max_m = max(self.robotiq.max_jaw_mm / 1000.0, 1e-4)
        if isinstance(st, Mapping):
            if st.get("gripper_position") is not None:
                raw_val = float(st["gripper_position"])
                norm_val = raw_val / max_m if raw_val <= 0.20 else raw_val
                return float(np.clip(norm_val, 0.0, 1.0))
            return 1.0 if bool(st.get("gripper_open", True)) else 0.0
        if getattr(st, "gripper_position", None) is not None:
            raw_val = float(st.gripper_position)
            norm_val = raw_val / max_m if raw_val <= 0.20 else raw_val
            return float(np.clip(norm_val, 0.0, 1.0))
        return 1.0 if bool(getattr(st, "gripper_open", True)) else 0.0

    def _read_wrench(self, arm: ArmSide) -> tuple[np.ndarray | None, np.ndarray | None]:
        getter = getattr(self.env, "get_arm_states", None)
        if not callable(getter):
            return None, None
        states = getter()
        st = (
            states[arm] if isinstance(states, Mapping) else states[self._arm_index(arm)]
        )
        if isinstance(st, Mapping):
            return st.get("tcp_force"), st.get("tcp_torque")
        return getattr(st, "tcp_force", None), getattr(st, "tcp_torque", None)

    def _measure_arm(self, arm: ArmSide) -> tuple[np.ndarray, np.ndarray, float]:
        o_t_ee_world = self._read_o_t_ee_in_right_base(arm)
        opening = self._read_opening(arm)
        tcp_world, tool_world = o_t_ee_to_tcp_pose(o_t_ee_world, opening, self.robotiq)
        return (
            self.coordinates.points(tcp_world),
            self.coordinates.orientation(tool_world),
            opening,
        )

    def jaw_mm(self) -> dict[str, float]:
        return {
            arm: round(self._read_opening(arm) * self.robotiq.max_jaw_mm, 1)
            for arm in ("left", "right")
        }

    def robot_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"env_steps": self.env_steps}
        for arm in ("left", "right"):
            xyz, rot, opening = self._measure_arm(arm)
            state[arm] = {
                "pose": {
                    "xyz": [round(float(v), 4) for v in xyz],
                    "orientation_rpy": rpy_of(rot),
                },
                "opening": round(opening, 3),
            }
        return state

    def _send_arm_o_t_ee_in_right_base(
        self,
        arm: ArmSide,
        o_t_ee_right_base: np.ndarray,
        *,
        use_rpc_tolerances: bool = False,
    ) -> None:
        cmd_local = (
            self.t_left_from_right @ o_t_ee_right_base
            if arm == "left"
            and not bool(getattr(self.env, "poses_in_right_base", False))
            else o_t_ee_right_base
        )
        pose_xyzw = matrix_to_pose_xyzw(cmd_local).astype(np.float32)
        move_fn = getattr(self.env, "move_arm_pose", None)
        if callable(move_fn):
            if use_rpc_tolerances:
                try:
                    sig = inspect.signature(move_fn)
                    if "pos_tolerance_m" in sig.parameters:
                        move_fn(
                            arm,
                            pose_xyzw,
                            pos_tolerance_m=self.safety.position_tolerance_m,
                            rot_tolerance_rad=self.safety.rotation_tolerance_rad,
                            timeout_s=6.5,
                        )
                    else:
                        move_fn(arm, pose_xyzw)
                except (TypeError, ValueError):
                    move_fn(arm, pose_xyzw)
            else:
                move_fn(arm, pose_xyzw)
        elif callable(getattr(self.env, "send_arm_action", None)):
            self.env.send_arm_action(arm, {"tcp_pose": pose_xyzw})
        else:
            raise RuntimeError("Dual Franka env lacks move_arm_pose/send_arm_action")
        self.env_steps += 1

    def move_to(
        self,
        arm: ArmSide,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move the named arm's gripper pad midpoint to an absolute midpoint-frame target."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended", "arm": arm})
        if xyz is None and orientation_rpy is None:
            return ToolResult(
                data={"error": "Supply xyz, orientation_rpy, or both.", "arm": arm}
            )
        inv_fn = getattr(self.env, "invalidate_cache", None)
        if callable(inv_fn):
            inv_fn()
        start_xyz, start_rot, start_opening = self._measure_arm(arm)
        req_xyz = start_xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        clipped_xyz, was_clipped = self.safety.clip_tcp_general(req_xyz)
        if self.controller == "waypoint":
            target_rot_gen = (
                start_rot
                if orientation_rpy is None
                else Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
        elif orientation_rpy is not None:
            raw_target_rot_gen = Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            q7_rad: float | None = None
            q_fn = getattr(self.env, "get_arm_joint_positions", None)
            if callable(q_fn):
                q_arr = q_fn(arm)
                if q_arr is not None and len(q_arr) >= 7:
                    q7_rad = float(q_arr[6])
            target_rot_gen = resolve_parallel_jaw_orientation(
                start_rot, raw_target_rot_gen, q7_rad=q7_rad
            )
            self._commanded_rot_gen[arm] = target_rot_gen.copy()
        else:
            target_rot_gen = self._commanded_rot_gen[arm].copy()
        disp = float(np.linalg.norm(clipped_xyz - start_xyz))
        if self._confirm_move_fn is not None:
            if not self._confirm_move_fn(
                arm, clipped_xyz, rpy_of(target_rot_gen), disp
            ):
                return ToolResult(
                    data={
                        "arm": arm,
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
                start_opening,
                self.robotiq,
                self.safety,
                self.coordinates,
                base_from_world=self.t_left_from_right if arm == "left" else None,
            )
            result = self.env.move_native_pose(request, arm=arm)
            self.env_steps += 1
            if result.get("aborted") or result.get("blocked"):
                reason = "blocked" if result.get("blocked") else "aborted"
                actual_xyz, actual_rot, _ = self._measure_arm(arm)
                pos_err = float(np.linalg.norm(clipped_xyz - actual_xyz))
                rot_err = float(
                    Rotation.from_matrix(target_rot_gen @ actual_rot.T).magnitude()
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
                o_t_ee = self._read_o_t_ee_in_right_base(arm)
                opening = self._read_opening(arm)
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
                    self._send_arm_o_t_ee_in_right_base(
                        arm, cmd_o_t_ee, use_rpc_tolerances=True
                    )
                    o_t_ee = self._read_o_t_ee_in_right_base(arm)
                    opening = self._read_opening(arm)
                    cur_tcp, cur_tool = o_t_ee_to_tcp_pose(
                        o_t_ee, opening, self.robotiq
                    )
                    pos_err = float(np.linalg.norm(target_world_xyz - cur_tcp))
                    rot_err = float(
                        Rotation.from_matrix(target_world_tool @ cur_tool.T).magnitude()
                    )
                    force, torque = self._read_wrench(arm)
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
                o_t_ee = self._read_o_t_ee_in_right_base(arm)
                opening = self._read_opening(arm)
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
                force, torque = self._read_wrench(arm)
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
                self._send_arm_o_t_ee_in_right_base(arm, cmd_o_t_ee)
            else:
                o_t_ee = self._read_o_t_ee_in_right_base(arm)
                opening = self._read_opening(arm)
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
                "arm": arm,
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": self.env_steps - start_steps,
                "position_error_m": round(pos_err, 4),
                "rotation_error_rad": round(rot_err, 3),
            }
        )

    def set_gripper(self, arm: ArmSide, opening: float) -> ToolResult:
        """Command the selected arm's Robotiq 2F-85 in continuous or binary mode."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended", "arm": arm})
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
            if callable(getattr(self.env, "set_arm_gripper", None)):
                self.env.set_arm_gripper(arm, open=cmd_open)
            elif callable(getattr(self.env, "set_gripper", None)):
                self.env.set_gripper(arm=arm, open=cmd_open)
            self._opening_targets[arm] = binary_target
        else:
            if callable(getattr(self.env, "set_arm_gripper_width", None)):
                self.env.set_arm_gripper_width(arm, target_opening)
            elif callable(getattr(self.env, "set_arm_gripper", None)):
                self.env.set_arm_gripper(arm, open=target_opening >= 0.5)
            self._opening_targets[arm] = target_opening
        self.env_steps += 1

        measured = self._read_opening(arm)
        err = target_opening - measured
        feedback = getattr(self.env, "get_arm_gripper_feedback", None)
        return ToolResult(
            data={
                "arm": arm,
                **gripper_outcome(
                    measured=measured,
                    target=self._opening_targets[arm],
                    tolerance=self.safety.opening_tolerance,
                    binary_mismatch=binary_mismatch,
                    feedback=feedback(arm) if callable(feedback) else None,
                ),
                "opening": round(measured, 3),
                "opening_error": round(err, 3),
                "env_steps": self.env_steps - start_steps,
            }
        )

    def capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Acquire aligned RealSense RGB-D and transform points into right_base (mapped to midpoint)."""
        raw_key = self._camera_raw_keys[camera]
        if self._snap_accepts_key:
            snap = self.env.get_raw_camera_snapshot(requested_key=raw_key)
        else:
            snap = self.env.get_raw_camera_snapshot()
        rgb = np.asarray(snap["raw_frames"][raw_key], dtype=np.uint8)
        raw_depths = snap.get("raw_depths") or {}
        if raw_key not in raw_depths or raw_depths[raw_key] is None:
            return rgb, None, {"env_steps": self.env_steps}

        cam_meta = (snap.get("camera_meta") or {}).get(raw_key, {})
        depth_m = normalize_realsense_depth_m(
            raw_depths[raw_key],
            depth_scale=float(cam_meta.get("depth_scale", 1.0)),
            depth_unit=cam_meta.get("depth_unit"),
        )

        if camera not in self._ext_cal:
            return rgb, None, {"env_steps": self.env_steps}
        t_cal = self._ext_cal[camera]
        if camera in {"left_wrist", "right_wrist"}:
            arm_side: ArmSide = "left" if camera == "left_wrist" else "right"
            parent_mat = resolve_eye_on_hand_parent_matrix(
                self._read_o_t_ee_in_right_base(arm_side),
                self._read_opening(arm_side),
                self.robotiq,
                self._ext_cal_frame.get(camera, "o_t_ee"),
            )
            cam2world = parent_mat @ t_cal
        else:
            cam2world = t_cal

        k_mat = cam_meta.get("intrinsic_K") or cam_meta.get("intrinsics")
        if k_mat is None:
            raise ValueError(f"Missing intrinsic_K metadata for camera {camera!r}")
        calibration = {
            "intrinsic_K": np.asarray(k_mat, dtype=np.float64).tolist(),
            "extrinsic_cam2world": cam2world.tolist(),
            "camera_axes": "+X right, +Y down, +Z forward",
            "raw_point_map_frame": "right_base",
            "raw_point_map_unit": "m",
            "env_steps": self.env_steps,
        }
        return rgb, np.asarray(depth_m, dtype=np.float32), calibration
