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

"""X5 world-frame motion, synchronized joint targets and measured feedback."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robodojo.lento.sensors import ARMS, LAYOUT
from components.tools.lento.parallel import PreparedMotion
from robots.robodojo.env_client import RoboDojoEnvClient
from rpent.tools.move_to.gripper_symmetry import (
    canonicalize_parallel_jaw_goal,
    min_parallel_jaw_orientation_error_rad,
)

from .contracts import DojoDelta, DojoGripper, DojoMove, StrictGripCommand
from .tcp_calibration import (
    POSE_REFERENCE,
    native_from_tcp,
    tcp_from_native,
    validate_calibration,
)

CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
_INDICES = {"left": (slice(0, 6), 12), "right": (slice(6, 12), 13)}


def _robot_state(raw: dict, default_arm: str) -> dict:
    arms = {}
    for arm in ARMS:
        tcp = tcp_from_native(raw[arm + "_eef_pose"])
        joints, grip = _INDICES[arm]
        arms[arm] = {
            "eef_position_world_m": tcp[:3, 3].tolist(),
            "eef_quaternion_xyzw": Rotation.from_matrix(tcp[:3, :3]).as_quat().tolist(),
            "arm_qpos_rad": raw["arm_qpos_real12"][joints],
            "gripper_qpos_m": raw[arm + "_finger_positions_m"],
            "native_gripper_target": raw["qpos_target14"][grip],
            "measured_gripper_opening": raw[arm + "_gripper"],
            "pose_reference": POSE_REFERENCE,
            "contact": {
                "available": False,
                "scope": "Agent judges possession from images and measured finger positions",
            },
        }
    return {**arms[default_arm], "arms": arms, "selected_arm": default_arm}


def prepare_boundary_capture(env: RoboDojoEnvClient, default_arm: str) -> dict:
    """Prepare a complete observation without modifying the committed record."""
    started = time.perf_counter()
    raw = env.sensor_snapshot()
    names = tuple(c["camera"] for c in raw["cameras"])
    if names != CAMERA_NAMES:
        raise ValueError(f"expected {CAMERA_NAMES}, got {names}")
    arrays = {
        c["camera"]: {
            k: np.asarray(c[k])
            for k in ("rgb", "depth", "intrinsics", "world_from_camera")
        }
        for c in raw["cameras"]
    }
    robot = _robot_state(raw["robot"], default_arm)
    step = raw["episode_status"]["step"]
    robot["control_steps"] = step
    return {
        "step_state": {
            "episode_id": raw["episode_id"],
            "observation_id": f"sensor_{uuid.uuid4().hex}",
            "robot": robot,
            "episode_status": raw["episode_status"],
            "task_success": bool(step and raw["task_success"] and raw["terminated"]),
            "capture_s": time.perf_counter() - started,
        },
        "terminated": raw["terminated"],
        "truncated": raw["truncated"],
        "arrays": arrays,
        "model": raw["robot"],
    }


def build_semantic_map_input(state: dict, arrays: dict) -> SimpleNamespace:
    """Backproject optical depth on demand, keeping world coordinates in memory."""
    frames = []
    for name, frame in arrays.items():
        k, ext = frame["intrinsics"], frame["world_from_camera"]
        depth = frame["depth"]
        v, u = np.indices(depth.shape, dtype=float) + 0.5
        z = np.where(depth > 0, depth, np.nan)
        camera_xyz = np.stack(
            [(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=-1
        )
        frames.append(
            SimpleNamespace(
                camera=name,
                observation_id=state["observation_id"],
                rgb=frame["rgb"],
                depth_meters=depth,
                intrinsics=k,
                world_from_camera=ext,
                world_xyz=camera_xyz @ ext[:3, :3].T + ext[:3, 3],
            )
        )
    return SimpleNamespace(
        episode_id=state["episode_id"],
        observation_id=state["observation_id"],
        capture_s=state["capture_s"],
        frames=tuple(frames),
    )


def _grip(command: StrictGripCommand, previous: float) -> float:
    return float(previous) if command == "hold" or command == 0 else (1.0 - command) / 2


def _goal(
    act: DojoMove | DojoDelta,
    xyz: np.ndarray | None,
    pose: list[float],
    *,
    wrist_joint_rad: float | None = None,
    wrist_limits_rad: tuple[float, float] | None = None,
    gripper_open: bool = False,
) -> tuple[np.ndarray, bool]:
    start_pose = tcp_from_native(pose)
    goal = start_pose.copy()
    start_rot = Rotation.from_matrix(start_pose[:3, :3])
    if isinstance(act, DojoDelta):
        goal[:3, 3] += act.dxyz
        if act.rotation_vector_world is not None:
            raw_goal_rot = (
                Rotation.from_rotvec(np.asarray(act.rotation_vector_world, dtype=float))
                * start_rot
            )
        else:
            raw_goal_rot = start_rot
    else:
        if xyz is not None:
            goal[:3, 3] = xyz
        raw_goal_rot = (
            Rotation.from_quat(act.quaternion_xyzw)
            if act.quaternion_xyzw is not None
            else start_rot
        )
    if isinstance(act.gripper, (int, float)) and act.gripper != 0:
        allow_sym = float(act.gripper) < 0.0
    else:
        allow_sym = bool(gripper_open)
    canon_rot, sym_flipped = canonicalize_parallel_jaw_goal(
        start_rot,
        raw_goal_rot,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=wrist_joint_rad,
        wrist_limits_rad=wrist_limits_rad,
        allow_flip=allow_sym,
    )
    goal[:3, :3] = canon_rot.as_matrix()
    return goal, sym_flipped


def pose_feedback(goal: np.ndarray, args: dict, arm: dict) -> dict:
    """Measure reachability at the nominal TCP, including orientation error."""
    distance = float(np.linalg.norm(goal[:3, 3] - arm["eef_position_world_m"]))
    measured = Rotation.from_quat(arm["eef_quaternion_xyzw"])
    angle = min_parallel_jaw_orientation_error_rad(
        measured,
        Rotation.from_matrix(goal[:3, :3]),
        symmetry_flipped=bool(args.get("orientation_symmetry_flip_z_pi")),
        approach_axis=(0.0, 0.0, 1.0),
    )
    return {
        "final_dist_m": distance,
        "orientation_error_rad": angle,
        "reached": distance <= args["tol"] and angle <= args["ori_tol"],
    }


class X5Motion:
    """Prepare and submit native targets against one committed sensor boundary."""

    def __init__(
        self, env: RoboDojoEnvClient, check_cancelled: Callable[[], None]
    ) -> None:
        spec = env.control_spec()
        validate_calibration(spec, env.runtime_versions())
        if spec["layout"] != LAYOUT:
            raise ValueError(f"expected {LAYOUT}, got {spec['layout']}")
        self.limits = np.asarray(spec["joint_limits"])
        self.env = env
        self.check_cancelled = check_cancelled
        self.model: dict[str, Any]

    def prepare_gripper(self, act: DojoGripper, model: dict) -> list[dict]:
        """Interpolate from commanded preload even when an object separates the fingers."""
        _, index = _INDICES[act.arm]
        current = model["qpos_target14"][index]
        goal = _grip(act.gripper, current)
        return [
            {"gripper": float(x)} for x in np.linspace(current, goal, act.steps + 1)[1:]
        ]

    def prepare_motion(
        self, act: DojoMove | DojoDelta, xyz: np.ndarray | None, model: dict, arm: str
    ) -> PreparedMotion:
        """Validate the full native path before subsampling it for control."""
        joints, index = _INDICES[arm]
        start = model["arm_qpos_real12"][joints]
        limits = self.limits[joints]
        wrist_q = float(start[-1]) if len(start) > 0 else None
        wrist_lim = (
            (float(limits[-1, 0]), float(limits[-1, 1])) if len(limits) > 0 else None
        )
        resolved_grip = _grip(act.gripper, model["qpos_target14"][index])
        goal, sym_flipped = _goal(
            act,
            xyz,
            model[arm + "_eef_pose"],
            wrist_joint_rad=wrist_q,
            wrist_limits_rad=wrist_lim,
            gripper_open=(resolved_grip >= 0.5),
        )
        args: dict[str, Any] = {
            "arm": arm,
            "xyz": goal[:3, 3].tolist(),
            "quaternion_xyzw": Rotation.from_matrix(goal[:3, :3]).as_quat().tolist(),
            "gripper": act.gripper,
            "max_steps": act.max_steps,
            "tol": act.tol,
            "ori_tol": act.ori_tol,
            "pose_reference": POSE_REFERENCE,
        }
        if sym_flipped:
            args["orientation_symmetry_flip_z_pi"] = True
        self.check_cancelled()
        plan = self.env.plan_arm_path(
            arm,
            native_from_tcp(goal).tolist(),
            start_joints=start,
            episode_id=self.env.episode_id,
            expected_step=self.env.control_steps,
        )
        self.check_cancelled()
        result = {
            "plan_status": plan["status"],
            "observed_scene_collision_checked": False,
            "inter_arm_collision_checked": False,
        }
        updates = []
        if plan["status"] != "Success":
            result["stop_reason"] = "planning_failed"
        else:
            path = np.asarray(plan["position"], dtype=float)
            if not np.allclose(path[0], start, atol=1e-3, rtol=0):
                result["stop_reason"] = "trajectory_start_mismatch"
            elif np.any(path < limits[:, 0]) or np.any(path > limits[:, 1]):
                result["stop_reason"] = "trajectory_outside_joint_limits"
            else:
                count = min(25, act.max_steps, len(path))
                indices = (
                    [len(path) - 1]
                    if count == 1
                    else np.linspace(0, len(path) - 1, count).astype(int)
                )
                grip = _grip(act.gripper, model["qpos_target14"][index])
                updates = [
                    {"arm_qpos": path[i].tolist(), "gripper": grip} for i in indices
                ]
                result["waypoints"] = len(updates)
        result["ok"] = bool(updates)
        return PreparedMotion(goal, args, result, updates)

    def apply_updates(self, paths: dict[str, list[dict]], execution: dict) -> None:
        """Hold completed joints and mark each RPC pending until its acknowledgement."""
        action = list(self.model["qpos_target14"])
        requested = max(map(len, paths.values()))
        execution.update(
            requested_actions=requested,
            attempted_actions=0,
            executed_actions=0,
            pending_step=None,
        )
        for i in range(requested):
            self.check_cancelled()
            for arm, path in paths.items():
                if i < len(path):
                    joints, index = _INDICES[arm]
                    update = path[i]
                    if "arm_qpos" in update:
                        action[joints] = update["arm_qpos"]
                    action[index] = update["gripper"]
            before = self.env.control_steps
            execution.update(attempted_actions=i + 1, pending_step=before)
            ack = self.env.step_dual_arm(
                action.copy(), episode_id=self.env.episode_id, expected_step=before
            )
            execution.update(
                executed_actions=i + 1,
                episode_status=ack["episode_status"],
                pending_step=None,
            )
            self.check_cancelled()
            if ack["terminated"] or ack["truncated"]:
                break
