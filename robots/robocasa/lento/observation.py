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

"""Calibrated RoboCasa observations and in-memory map inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from components.tools.lento.state_format import encode_png_bytes

CAMERA_NAMES = ("agentview", "wrist", "navview")


def format_robot_state(raw: dict) -> dict:
    """Expose measured robot state without simulator task diagnostics."""
    robot = raw["robot"]
    return {
        "eef_position_world_m": np.asarray(robot["eef_pos"]).tolist(),
        "eef_quaternion_xyzw": np.asarray(robot["eef_quat"]).tolist(),
        "gripper_qpos_m": np.asarray(robot["gripper_qpos"]).tolist(),
        "contact": {
            "available": True,
            **robot["contact"],
            "scope": "measured finger-pad contacts, not all robot contacts; Agent assesses possession",
        },
        "control_steps": raw["control_steps"],
        "base_motion_exposed": True,
        "world_from_arm_base": np.asarray(robot["world_from_arm_base"]).tolist(),
        "base": {
            "position_world_m": np.asarray(robot["base_pos"]).tolist(),
            "quaternion_xyzw": np.asarray(robot["base_quat"]).tolist(),
            "scope": "measured native mobile base pose; navigate_to uses its world XY",
        },
        "torso": robot["torso"],
    }


def prepare_boundary_capture(raw: dict) -> dict:
    """Decode bottom-up OpenGL buffers and preserve the native calibration."""
    arrays = {}
    if set(raw["cameras"]) != set(CAMERA_NAMES):
        raise ValueError(f"Expected {CAMERA_NAMES}, found {list(raw['cameras'])}")
    for name in CAMERA_NAMES:
        frame = raw["cameras"][name]
        cal = frame["calibration"]
        near, far = cal["depth_near"], cal["depth_far"]
        rgb = np.ascontiguousarray(np.asarray(frame["rgb_bottom_up"])[::-1])
        d = np.asarray(frame["depth_buffer_bottom_up"], np.float32).squeeze()
        if (
            rgb.ndim != 3
            or rgb.shape[-1] != 3
            or d.shape != rgb.shape[:2]
            or rgb.dtype != np.uint8
        ):
            raise ValueError(f"Expected aligned RGB-D, found {rgb.shape}/{d.shape}")
        if not 0 < near < far or not np.isfinite(d).all() or np.any((d < 0) | (d > 1)):
            raise ValueError("Invalid normalized depth or clipping range")
        depth = near / (1 - d * (1 - near / far))
        k = np.asarray(cal["intrinsic"], float)
        ext = np.asarray(cal["extrinsic_cam2world"], float)
        if (
            k.shape != (3, 3)
            or ext.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(ext).all()
            or min(k[0, 0], k[1, 1]) <= 0
        ):
            raise ValueError(f"Invalid camera calibration for {name}")
        arrays[name] = {
            "rgb": rgb,
            "depth": np.ascontiguousarray(depth[::-1]),
            "intrinsics": k,
            "world_from_camera": ext,
        }
    return {
        "arrays": arrays,
        "step_state": {
            "episode_id": raw["episode_id"],
            "observation_id": raw["observation_id"],
            "robot": format_robot_state(raw),
            "task_success": bool(raw["episode_terminated"]),
            "environment_terminal": bool(
                raw["terminated"] or raw["episode_terminated"] or raw["truncated"]
            ),
        },
        "terminated": raw["terminated"] or raw["episode_terminated"],
        "truncated": raw["truncated"],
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
