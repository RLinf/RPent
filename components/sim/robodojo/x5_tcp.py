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

"""ARX X5 nominal tool center point in the link6 frame."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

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


def validate_assets(root: Path) -> None:
    """Check the gripper geometry and bias used for the fixed TCP offset."""
    for name, expected in CALIBRATION_HASHES.items():
        data = (root / name).read_bytes()
        if name.endswith(".urdf"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"X5 TCP calibration asset mismatch: {name}")


def _compose(pose: list[float], offset: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    world = np.asarray(pose, dtype=np.float64)
    if (
        world.shape != (7,)
        or not np.isfinite(world).all()
        or not np.isclose(np.linalg.norm(world[3:]), 1, atol=1e-4)
    ):
        raise ValueError(f"Expected finite XYZ and unit wxyz, got {world}")
    rotation = Rotation.from_quat(world[[4, 5, 6, 3]])
    xyz = world[:3] + rotation.apply(offset[:3, 3])
    quat = (rotation * Rotation.from_matrix(offset[:3, :3])).as_quat()
    return np.r_[xyz, quat[[3, 0, 1, 2]]]


def tcp_from_native(pose: list[float]) -> np.ndarray:
    """Convert a world link6 pose to world TCP, both in XYZ/wxyz order."""
    return _compose(pose, LINK6_FROM_TCP)


def native_from_tcp(pose: list[float]) -> np.ndarray:
    """Convert a world TCP goal to the planner's world link6 frame."""
    return _compose(pose, TCP_FROM_LINK6)
