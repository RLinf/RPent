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


"""MetaWorld camera geometry shared by single and multi-view observations."""

from typing import Any

import numpy as np


def camera_meta(env: Any, camera_id: int, size: int) -> dict:
    """Return pixel-center intrinsics and MuJoCo axes for a square render."""
    center = (size - 1) / 2
    focal = (size / 2) / np.tan(np.deg2rad(env.model.cam_fovy[camera_id]) / 2)
    rotation = env.data.cam_xmat[camera_id].reshape(3, 3).copy()
    return {
        # Integer image coordinates identify pixel centers, not their edges.
        "intrinsics": [[focal, 0, center], [0, focal, center], [0, 0, 1]],
        "rotation_world_from_camera": rotation,
        "position_world": env.data.cam_xpos[camera_id].copy(),
        "axes": "camera x right, y up, z backward; depth is forward z in meters",
        "clip_range": [
            float(env.model.vis.map.znear * env.model.stat.extent),
            float(env.model.vis.map.zfar * env.model.stat.extent),
        ],
    }


def camera_pose(meta: dict) -> np.ndarray:
    """Convert MuJoCo axes to a right, down, forward pinhole camera pose."""
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(meta["rotation_world_from_camera"]) @ np.diag([1, -1, -1])
    pose[:3, 3] = meta["position_world"]
    return pose
