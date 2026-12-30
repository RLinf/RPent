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

"""Adapt MetaWorld camera calibration into a standard :class:`CalibratedFrame`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from rpent.tools.robot import CalibratedFrame


def geometry_observation(
    rgb: np.ndarray,
    depth: np.ndarray,
    meta: Mapping[str, Any],
    step: int,
    frame: str,
) -> CalibratedFrame:
    """Build a calibrated OpenGL-axis ``CalibratedFrame`` from MetaWorld camera metadata."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(meta["rotation_world_from_camera"], dtype=np.float64)
    pose[:3, 3] = np.asarray(meta["position_world"], dtype=np.float64)
    depth_arr = np.asarray(depth, dtype=np.float32)
    return CalibratedFrame(
        camera="primary",
        step=step,
        world_frame_id=frame,
        rgb=np.asarray(rgb, dtype=np.uint8),
        depth_m=depth_arr,
        intrinsics=np.asarray(meta["intrinsics"], dtype=np.float64),
        camera_to_world=pose,
        valid_mask=depth_arr < float(meta["clip_range"][1]) * (1.0 - 1e-5),
        up_direction=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        camera_axes="opengl",
        role="primary",
        is_primary=True,
    )
