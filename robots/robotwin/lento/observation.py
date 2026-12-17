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

"""RoboTwin measured arm state and aligned RGB-D arrays."""

from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES


def robot_state(model: dict[str, Any], default_arm: str) -> dict[str, Any]:
    """Mirror the selected arm at the top level regardless of the last command."""
    arms = {}
    for arm, state in model["arms"].items():
        pose = np.asarray(state["world_from_native_tcp"])
        contacts = model.get("finger_contacts", {}).get(arm, {}).get("contacts")
        arms[arm] = {
            "eef_position_world_m": pose[:3, 3].tolist(),
            "eef_quaternion_xyzw": Rotation.from_matrix(pose[:3, :3])
            .as_quat()
            .tolist(),
            "gripper_qpos_m": np.asarray(state["gripper_qpos"]).tolist(),
            "native_gripper_target": state["gripper_target"],
            "contact": {
                "available": isinstance(contacts, dict),
                "contacts": contacts,
                "scope": "raw finger contacts; Agent judges possession",
            },
        }
    return {
        **arms[default_arm],
        "selected_arm": default_arm,
        "arms": arms,
        "control_steps": model["control_steps"],
    }


def camera_arrays(raw: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Resize registered RGB and depth together and scale the intrinsic rows."""
    if tuple(f["camera"] for f in raw["cameras"]) != ROBOTWIN_CAMERA_NAMES:
        raise ValueError(
            "expected RoboTwin cameras in head, left_wrist, right_wrist order"
        )
    arrays = {}
    for frame in raw["cameras"]:
        rgb = np.asarray(frame["rgb_top_down"])
        depth = np.asarray(frame["depth_meters"], dtype=np.float32)
        cal = frame["calibration"]
        k = np.array(cal["intrinsic_K"], dtype=float)
        pose = np.asarray(cal["extrinsic_cam2world"], dtype=float)
        if (
            frame["depth_encoding"] != "metric_top_down"
            or rgb.dtype != np.uint8
            or depth.ndim != 2
            or rgb.shape != (*depth.shape, 3)
            or not np.isfinite(depth).all()
            or (depth < 0).any()
        ):
            raise ValueError(
                "expected aligned top-down uint8 RGB and nonnegative metric depth"
            )
        if (
            k.shape != (3, 3)
            or pose.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(pose).all()
            or k[0, 0] <= 0
            or k[1, 1] <= 0
        ):
            raise ValueError("invalid RoboTwin camera calibration")
        h, w = depth.shape
        if (h, w) != (512, 512):
            rgb = np.asarray(
                Image.fromarray(rgb).resize((512, 512), Image.Resampling.NEAREST)
            )
            depth = np.asarray(
                Image.fromarray(depth).resize((512, 512), Image.Resampling.NEAREST)
            )
            k[0] *= 512 / w
            k[1] *= 512 / h
        arrays[frame["camera"]] = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k,
            "world_from_camera": pose,
        }
    return arrays


def map_observation(
    state: dict[str, Any], arrays: dict[str, dict[str, np.ndarray]]
) -> SimpleNamespace:
    """Back-project pixel centers for map refresh after a successful commit."""
    frames = []
    for camera, frame in arrays.items():
        depth, k, pose = frame["depth"], frame["intrinsics"], frame["world_from_camera"]
        y, x = np.indices(depth.shape)
        xyz = np.stack(
            (
                (x + 0.5 - k[0, 2]) * depth / k[0, 0],
                (y + 0.5 - k[1, 2]) * depth / k[1, 1],
                depth,
            ),
            axis=-1,
        )
        world = xyz @ pose[:3, :3].T + pose[:3, 3]
        world[depth <= 0] = np.nan
        frames.append(
            SimpleNamespace(
                camera=camera,
                observation_id=state["observation_id"],
                rgb=frame["rgb"],
                depth_meters=depth,
                intrinsics=k,
                world_from_camera=pose,
                world_xyz=world,
            )
        )
    return SimpleNamespace(
        episode_id=state["episode_id"],
        observation_id=state["observation_id"],
        capture_s=state["capture_s"],
        frames=tuple(frames),
    )
