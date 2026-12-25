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
"""Aim a wrist camera at a stationary tabletop board using existing mount estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

if __package__:
    from .common import rigid_transform
else:
    from common import rigid_transform


def _camera_mount(rig: dict, role: str, serial: str) -> np.ndarray:
    """Load and validate the transform between the named optical and robot frames."""
    if str(rig["cameras"]["observation"][role][0]["serial"]) != serial:
        raise ValueError(f"{role} serial {serial} does not match the rig")
    source = Path(rig["perception"]["calibration"][f"{role}_camera"]).expanduser()
    data = yaml.safe_load(source.read_text())
    wrist = role != "base"
    arm = role.split("_")[0] if wrist else "right"
    expected = {
        "robot_base_frame": f"{arm}_base",
        "robot_effector_frame": f"{arm}_ee_O_T_EE",
        "tracking_base_frame": f"{role}_{serial}_color_optical_frame",
        "tracking_marker_frame": "charuco_board",
    }
    params = data["parameters"]
    if (
        str(data.get("camera_serial")) != serial
        or params.get("eye_on_hand") is not wrist
        or data.get("arm", None if wrist else "right") != arm
        or any(params.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(
            f"{source}: camera serial, arm or calibration frames disagree with {role}"
        )
    t = data["transformation"]
    quat = np.asarray([t[k] for k in ("qx", "qy", "qz", "qw")], dtype=float)
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-4):
        raise ValueError(f"{source}: invalid unit quaternion")
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_quat(quat).as_matrix()
    mount[:3, 3] = [t[k] for k in ("x", "y", "z")]
    return rigid_transform(mount, f"{source}: mount")


def board_in_right_base(
    rig: dict, detection: dict[str, Any], base_camera_serial: str
) -> np.ndarray:
    """Locate the printed rectangle's center on a horizontal table in right_base."""
    base_camera = _camera_mount(rig, "base", str(base_camera_serial))
    camera_board = rigid_transform(detection["T_camera_board"], "T_camera_board")
    board = detection["board"]
    size = np.asarray(board["squares"], dtype=float) * board["square_m"]
    if size.shape != (2,) or not np.all(size > 0) or not np.isfinite(size).all():
        raise ValueError("Invalid physical board dimensions")
    width_height = np.asarray(detection["image_size"], dtype=float)
    center_px = np.asarray(detection["center_px"], dtype=float)
    if (
        width_height.shape != (2,)
        or center_px.shape != (2,)
        or not np.all((center_px >= 8) & (center_px <= width_height - 9))
        or detection["corners"] < 15
        or not 0 <= detection["reprojection_rms_px"] <= 1
    ):
        raise ValueError(
            "Top camera must see the board center and at least 15 accurate corners"
        )
    # Printed ChArUco axes run right and down on its face, hence +Z points into
    # the table when the printing is visible from above.
    base_board = base_camera @ camera_board
    if base_board[2, 2] > -np.cos(np.deg2rad(15)):
        raise ValueError("The detected board is not lying face-up on a level table")
    points = np.array([[0, 0, 0], [size[0], 0, 0], [0, size[1], 0], [*size, 0]])
    validity = rig["perception"]["localization_validity"]["base_camera"]
    depth = points @ camera_board[2, :3] + camera_board[2, 3]
    if not np.all(
        (depth >= validity["depth_m"][0]) & (depth <= validity["depth_m"][1])
    ):
        raise ValueError(
            "Tabletop board lies outside the calibrated top-camera depth range"
        )
    corners = points @ base_board[:3, :3].T + base_board[:3, 3]
    low = np.asarray(validity["right_base_xyz_min"])[:2]
    high = np.asarray(validity["right_base_xyz_max"])[:2]
    if not np.all((corners[:, :2] >= low) & (corners[:, :2] <= high)):
        raise ValueError(
            "Tabletop board lies outside the configured top-camera workspace"
        )
    # This dual-Franka table is about 6 cm below right_base zero. A rig with
    # a different deck height can specify its measured height in workspace.
    table_z = float(rig["workspace"].get("table_height_in_right_base_m", -0.06))
    if not np.all(np.abs(corners[:, 2] - table_z) <= 0.05):
        raise ValueError(
            f"Board does not match the expected table height ({table_z:.3f} m)"
        )
    return corners.mean(axis=0)


def observation_pose(
    rig: dict, arm: str, initial_base_ee: np.ndarray, center_in_right_base: np.ndarray
) -> np.ndarray:
    """Return a same-orientation T_arm_base_ee with the board on the optical axis.

    Keep the initial EE height or raise it. A nominal 40 cm optical range may
    be extended to preserve height. The mount is a coarse aiming estimate;
    acquisition must detect the board again in the actual wrist image.
    """
    if arm not in ("left", "right"):
        raise ValueError("Expected left or right wrist")
    initial = rigid_transform(initial_base_ee, "initial_base_ee")
    center = np.asarray(center_in_right_base, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected a finite board center in right_base")
    frames = rig["perception"]["base_frames"]
    right_left = rigid_transform(
        frames["T_right_base_left_base"]["matrix"], "T_right_base_left_base"
    )
    right_local = right_left if arm == "left" else np.eye(4)
    center_local = right_local[:3, :3].T @ (center - right_local[:3, 3])
    role = f"{arm}_wrist"
    serial = str(rig["cameras"]["observation"][role][0]["serial"])
    mount = _camera_mount(rig, role, serial)
    offset = initial[:3, :3] @ mount[:3, 3]
    ray = initial[:3, :3] @ mount[:3, 2]
    if ray[2] > -0.5 or (right_local[:3, :3] @ ray)[2] > -0.5:
        raise ValueError(f"{arm} wrist optical axis is too shallow to aim at the table")
    distance = max(0.40, (initial[2, 3] + offset[2] - center_local[2]) / -ray[2])
    if distance > 0.55:
        raise ValueError(f"{arm} wrist would need an optical range of {distance:.3f} m")
    target = initial.copy()
    target[:3, 3] = center_local - distance * ray - offset
    target[2, 3] = max(target[2, 3], initial[2, 3])
    side = 0 if arm == "left" else 1
    ws = rig["workspace"]
    low = np.asarray(ws["ee_pose_limit_min"][side][:3], dtype=float)
    high = np.asarray(ws["ee_pose_limit_max"][side][:3], dtype=float)
    if not np.all((target[:3, 3] >= low) & (target[:3, 3] <= high)):
        raise ValueError(f"{arm} observation pose is outside its declared EE workspace")
    # The arms visit a common board in sequence. Allow the narrow region about
    # the mounting midpoint, but reject targets deep on the opposite side.
    baseline = right_left[:2, 3]
    spacing = np.linalg.norm(baseline)
    if not 0.2 <= spacing <= 2.0:
        raise ValueError("Implausible horizontal inter-base spacing for dual Franka")
    target_right = right_local[:3, :3] @ target[:3, 3] + right_local[:3, 3]
    from_midpoint = (target_right[:2] - baseline / 2) @ (baseline / spacing)
    if (from_midpoint if arm == "left" else -from_midpoint) < -0.08:
        raise ValueError(
            f"{arm} observation target is too far across the mounting midpoint"
        )
    return target
