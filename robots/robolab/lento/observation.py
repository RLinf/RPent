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

"""Calibrated RoboLab observations and in-memory map inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from components.tools.lento.state_format import encode_png_bytes
from robots.robolab.lento.sensors import CAMERAS

CAMERA_NAMES = tuple(CAMERAS)


def prepare_boundary_capture(raw: dict) -> dict:
    """Keep both top-down RGB-D frames at their native size and expose only measured state."""
    arrays = {}
    for frame in raw["cameras"]:
        cal = frame["calibration"]
        arrays[frame["camera"]] = {
            "rgb": frame["rgb_top_down"],
            "depth": frame["depth_meters"],
            "intrinsics": cal["intrinsic_K"],
            "world_from_camera": cal["extrinsic_cam2world"],
        }
    measured = raw["robot"]
    robot = {
        key: np.asarray(measured[key]).tolist()
        for key in (
            "eef_position_world_m",
            "eef_quaternion_xyzw",
            "arm_joint_positions_rad",
            "gripper_joint_positions_rad",
        )
    }
    robot.update(
        control_steps=raw["control_steps"],
        gripper_qpos_m=[],
        contact=measured["contact"],
    )
    status = raw["task_status"]
    terminal = status["terminated"] or status["truncated"]
    success = status["success"] if terminal else None
    if status["truncated"] and success is None:
        success = False
    return {
        "arrays": arrays,
        "step_state": {
            "episode_id": raw["episode_id"],
            "observation_id": raw["observation_id"],
            "robot": robot,
            "task_success": success,
            "environment_terminal": terminal,
        },
        "terminated": status["terminated"],
        "truncated": status["truncated"],
    }


def backproject_depth_to_world(
    depth: np.ndarray, k: np.ndarray, pose: np.ndarray
) -> np.ndarray:
    """Back-project top-down metric depth at pixel centers."""
    y, x = np.indices(depth.shape)
    xyz = np.stack(
        (
            (x + 0.5 - k[0, 2]) * depth / k[0, 0],
            (y + 0.5 - k[1, 2]) * depth / k[1, 1],
            depth,
        ),
        axis=-1,
    )
    xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
    xyz[depth <= 0] = np.nan
    return xyz


def encode_camera_images(
    obs_id: str,
    rgb_by_cam: Mapping[str, np.ndarray],
    cameras: Sequence[str] = CAMERA_NAMES,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Encode native-resolution RGB PNGs with explicit short API labels."""
    metas, pngs = [], []
    for cam in cameras:
        rgb = rgb_by_cam[cam]
        h, w = rgb.shape[:2]
        metas.append(
            {
                "camera": cam,
                "label": f"Current camera: {cam}",
                "observation_id": obs_id,
                "width": int(w),
                "height": int(h),
            }
        )
        pngs.append(encode_png_bytes(rgb))
    return metas, pngs


def build_semantic_map_input(
    step_state: Mapping[str, Any],
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    cameras: Sequence[str] = CAMERA_NAMES,
) -> SimpleNamespace:
    """Build the on-demand frame view ``SemanticMap.refresh`` expects without saving world_xyz."""
    obs_id = step_state["observation_id"]
    frames = [
        SimpleNamespace(
            camera=cam,
            observation_id=obs_id,
            rgb=arrays[cam]["rgb"],
            depth_meters=arrays[cam]["depth"],
            intrinsics=arrays[cam]["intrinsics"],
            world_from_camera=arrays[cam]["world_from_camera"],
            world_xyz=backproject_depth_to_world(
                arrays[cam]["depth"],
                arrays[cam]["intrinsics"],
                arrays[cam]["world_from_camera"],
            ),
        )
        for cam in cameras
    ]
    return SimpleNamespace(
        episode_id=step_state["episode_id"],
        observation_id=obs_id,
        capture_s=float(step_state.get("capture_s", 0.0)),
        frames=tuple(frames),
    )
