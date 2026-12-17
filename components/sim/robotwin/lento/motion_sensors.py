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

"""Calibrated, robot-only observations for a paused RoboTwin scene."""

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robotwin.lento.grasp_contacts import finger_contacts


def calibrated_frame(rgb: np.ndarray, depth: np.ndarray, camera: Any) -> dict[str, Any]:
    """Keep SAPIEN metric depth explicit, without synthetic OpenGL conversion."""
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=np.float32)
    if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
        raise ValueError("aligned uint8 RGB and metric depth required")
    k = np.asarray(camera.get_intrinsic_matrix(), dtype=float)
    pose = np.asarray(camera.get_model_matrix(), dtype=float) @ np.diag(
        [1.0, -1.0, -1.0, 1.0]
    )
    if (
        k.shape != (3, 3)
        or pose.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("finite camera calibration required")
    return {
        "depth_encoding": "metric_top_down",
        "rgb_top_down": rgb.copy(),
        "depth_meters": np.where(
            np.isfinite(depth) & (depth > 0), depth, np.float32(0.0)
        ),
        "calibration": {
            "intrinsic_K": k,
            "extrinsic_cam2world": pose,
            "height": depth.shape[0],
            "width": depth.shape[1],
        },
    }


def _measured_arm(robot: Any, arm: str) -> dict[str, Any]:
    if arm not in {"left", "right"}:
        raise ValueError("arm must be left or right")
    entity = getattr(robot, f"{arm}_entity")
    names = tuple(getattr(robot, f"{arm}_arm_joints_name"))
    active = entity.get_active_joints()
    lookup = {joint.get_name(): i for i, joint in enumerate(active)}
    if (
        len(set(names)) != len(names)
        or not names
        or any(name not in lookup for name in names)
    ):
        raise ValueError("arm joint names do not match measured articulation")
    indices = [lookup[name] for name in names]
    q = np.asarray(entity.get_qpos(), dtype=float)[indices]
    gripper = [
        lookup[joint.get_name()] for joint, *_ in getattr(robot, f"{arm}_gripper")
    ]
    native = np.asarray(getattr(robot, f"get_{arm}_tcp_pose")(), dtype=float)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(native[[4, 5, 6, 3]]).as_matrix()
    pose[:3, 3] = native[:3]
    if not np.isfinite(q).all() or not np.isfinite(pose).all():
        raise ValueError(f"nonfinite measured robot state for {arm} arm")
    return {
        "q": q,
        "world_from_native_tcp": pose,
        "gripper_target": float(getattr(robot, f"get_{arm}_gripper_val")()),
        "gripper_qpos": np.asarray(entity.get_qpos(), dtype=float)[gripper],
    }


def robot_model_state(task: Any, episode_id: str) -> dict[str, Any]:
    """Read both articulations and finger measurements under the scene lock."""
    arms = ("left", "right")
    return {
        "episode_id": episode_id,
        # Native qpos actions do not use the named-joint servo.
        "control_steps": 0,
        "arms": {arm: _measured_arm(task.robot, arm) for arm in arms},
        "finger_contacts": {
            arm: finger_contacts(task, arm, episode_id) for arm in arms
        },
    }
