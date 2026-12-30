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

"""Read camera and robot geometry from a compiled MuJoCo scene."""

from collections.abc import Mapping
from typing import Any

import numpy as np


def depth_coefficients(near: float, far: float) -> tuple[float, float]:
    """Match mujoco.Renderer's float32 reversed-Z projection before inversion."""
    n, f = np.float32(near), np.float32(far)
    half = np.float32(0.5)
    offset = half * ((f + n) / (f - n)) - half
    return float(f * n / (f - n)), float(offset)


def mask_clipped_depth(depth: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
    """Discard depth samples sitting on either MuJoCo clipping plane."""
    arr = np.asarray(depth)
    near = meta["depth_near"] * (1 + 1e-4)
    far = meta["depth_far"] * (1 - 1e-5)
    return np.where((arr > near) & (arr < far), arr, np.nan)


def jaw_slide_axes(sim: Any, gripper: Any, site_rotation: np.ndarray) -> np.ndarray:
    """Express each jaw's slide direction in the grip site's frame."""
    axes = []
    for name in gripper.joints:
        joint = sim.model.joint_name2id(name)
        body = sim.model.jnt_bodyid[joint]
        rotation = sim.data.body_xmat[body].reshape(3, 3)
        world_axis = rotation @ sim.model.jnt_axis[joint]
        axes.append(site_rotation.T @ world_axis)
    return np.asarray(axes)


def body_subtree(model: Any, root: int) -> set[int]:
    """MuJoCo numbers each parent before its children."""
    bodies = {root}
    for i in range(root + 1, model.nbody):
        if int(model.body_parentid[i]) in bodies:
            bodies.add(i)
    return bodies


def support_point(
    model: Any, data: Any, geom: int, *, allow_plane: bool
) -> np.ndarray | None:
    """Return the centre of a horizontal collision box top or an upward ground plane."""
    if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
        return None
    kind = int(model.geom_type[geom])
    vertical = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)[2]
    point = np.array(data.geom_xpos[geom], dtype=float, copy=True)
    if kind == 6:  # mjGEOM_BOX. Sizes are half-extents in the box's local axes.
        if np.max(np.abs(vertical)) < 1 - 1e-6:
            return None
        point[2] += np.abs(vertical) @ model.geom_size[geom]
    elif kind != 0 or not allow_plane or vertical[2] < 1 - 1e-6:
        # mjGEOM_PLANE has no thickness.
        return None
    return point
