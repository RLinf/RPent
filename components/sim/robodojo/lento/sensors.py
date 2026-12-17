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

"""Calibrated X5 observations at one native action boundary."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from components.sim.robodojo.access import CAMERAS
from components.sim.robodojo.agent_support import (
    _finite_vector,
    _motion_robot,
    _motion_state,
)

ARMS = ("left", "right")
LAYOUT = "left_arm6,right_arm6,left_gripper,right_gripper"


def asset_hashes(root: Path) -> dict[str, str]:
    """Fingerprint calibrated geometry, allowing either URDF line ending."""
    hashes = {}
    for name in (
        "X5A.urdf",
        "robot_config.yml",
        "meshes/link7.STL",
        "meshes/link8.STL",
    ):
        data = (root / name).read_bytes()
        if name.endswith(".urdf"):
            data = data.replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def _camera(source: dict, name: str) -> dict:
    rgb = np.asarray(source["color"])
    depth = np.asarray(
        source.get("distance_to_image_plane", source.get("depth")), dtype=np.float32
    ).squeeze()
    if rgb.dtype != np.uint8 or depth.ndim != 2 or rgb.shape != (*depth.shape, 3):
        raise ValueError(
            f"{name}: expected HWC uint8 RGB with matching depth, got {rgb.shape}, {depth.shape}"
        )
    k = np.array(source["intrinsic_matrix"], dtype=float, copy=True)
    pose = np.asarray(source["extrinsic_matrix"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or np.allclose(k, np.eye(3))
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError(f"{name}: invalid calibrated intrinsics {k}")
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{name}: invalid camera extrinsics {pose}")
    # Native cx,cy already use pixel edges. Backprojection adds the half pixel.
    k[0] *= 512 / depth.shape[1]
    k[1] *= 512 / depth.shape[0]
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(0.0))

    def resize(array):
        return np.asarray(
            Image.fromarray(array).resize((512, 512), Image.Resampling.NEAREST)
        )

    return {
        "camera": name.removeprefix("cam_"),
        "rgb": resize(rgb),
        "depth": resize(depth),
        "intrinsics": k,
        # USD looks along -Z with +Y up. Optical axes are +Z forward, +Y down.
        "world_from_camera": pose @ np.diag([1, -1, -1, 1]),
    }


def _cpu(value):
    return (
        value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    )


def control_spec(env: Any) -> dict:
    """Read real articulation bounds and the configured planner links."""
    manager = env.robot_manager
    limits, links = [], {}
    for arm in ARMS:
        robot = _motion_robot(env, arm)
        entity = manager.robot_key[manager.robot_list.index(robot)]
        limits.extend(
            _cpu(entity.data.joint_pos_limits[0, robot.arm_joint_indices]).tolist()
        )
        links[arm] = robot.ee_link_name
    if np.shape(limits) != (12, 2) or not np.isfinite(limits).all():
        raise ValueError(f"expected 12 finite X5 joint limits, got {limits}")
    return {
        "joint_limits": limits,
        "ee_links": links,
        "frequency_hz": 1.0
        / (float(env.dt) * max(1, int(env.obs_manager.collect_interval))),
        "layout": LAYOUT,
    }


def sensor_snapshot(env: Any) -> dict:
    """Read all camera frames, measurements and held targets without stepping."""
    vision = env.get_obs(env_idx=0)["vision"]
    manager = env.robot_manager
    state = _motion_state(env)
    targets = state.pop("targets")
    measured = []
    for arm in ARMS:
        robot = _motion_robot(env, arm)
        measured.extend(
            _finite_vector(
                manager.get_joint(robot, env_idx_list=[0])[0], 6, "measured joints"
            )
        )
        entity = manager.robot_key[manager.robot_list.index(robot)]
        fingers = [entity.joint_names.index(name) for name in robot.gripper_joints_name]
        state[f"{arm}_finger_positions_m"] = _finite_vector(
            _cpu(entity.data.joint_pos[0, fingers]), 2, "finger positions"
        ).tolist()
    state["arm_qpos_real12"] = np.asarray(measured).tolist()
    state["qpos_target14"] = [
        *targets["left_arm_joint_state"],
        *targets["right_arm_joint_state"],
        *targets["left_ee_joint_state"],
        *targets["right_ee_joint_state"],
    ]
    return {
        "robot": state,
        "cameras": [_camera(vision[name], name) for name in CAMERAS],
    }
