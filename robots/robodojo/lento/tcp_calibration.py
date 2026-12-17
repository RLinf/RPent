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

"""ARX X5 tool geometry at the Lento motion and observation boundary."""

import numpy as np
from scipy.spatial.transform import Rotation

POSE_REFERENCE = "robodojo.x5.nominal_tcp.v1"
# TCP +Z is the jaw approach direction (link6 +X), TCP +Y is link6 +Y.
LINK6_FROM_TCP = np.array(
    [
        [0, 0, 1, 0.145],
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
    ]
)
TCP_FROM_LINK6 = np.linalg.inv(LINK6_FROM_TCP)

# Geometry and gripper_bias used to calibrate this contract.
CALIBRATION_HASHES = {
    "X5A.urdf": "a31a0d3a957196ea42d216036db2fffdf7678f4f36f65f90a0b69c58daa8d7d0",
    "robot_config.yml": "9de4f63b84c0f730623c09af7a2d530d84973981397280b6e4b626b50ba6f1c9",
    "meshes/link7.STL": "ec3d40b39cccde0075ca3d16603f14f180fce41a46b446473d384def7a1b0be0",
    "meshes/link8.STL": "29f7a8379cad81797e82e4ba099455cc275ac6ac5bb9e264ce46719fd7d2bb60",
}


def validate_calibration(control_spec: dict, versions: dict) -> None:
    """Require the exact X5 link and finger geometry used by the TCP transform."""
    if control_spec.get("ee_links") != {"left": "link6", "right": "link6"}:
        raise ValueError("X5 nominal TCP requires link6 on both arms")
    hashes = versions["x5_asset_sha256"]
    for name, expected in CALIBRATION_HASHES.items():
        if hashes.get(name) != expected:
            raise ValueError(f"X5 TCP calibration asset mismatch: {name}")


def tcp_from_native(native_pose: list[float]) -> np.ndarray:
    """Native world XYZ/wxyz to a WORLD-from-TCP matrix."""
    pose = np.asarray(native_pose, dtype=float)
    if (
        pose.shape != (7,)
        or not np.isfinite(pose).all()
        or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-4)
    ):
        raise ValueError(f"expected a finite XYZ and unit wxyz pose, got {pose}")
    world_from_link = np.eye(4)
    world_from_link[:3, 3] = pose[:3]
    world_from_link[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    return world_from_link @ LINK6_FROM_TCP


def native_from_tcp(world_from_tcp: np.ndarray) -> np.ndarray:
    """Target WORLD-from-TCP matrix to the native planner's XYZ/wxyz."""
    link = world_from_tcp @ TCP_FROM_LINK6
    quat = Rotation.from_matrix(link[:3, :3]).as_quat()
    return np.r_[link[:3, 3], quat[[3, 0, 1, 2]]]
