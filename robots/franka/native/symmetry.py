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

"""Parallel-jaw 180-degree local-Z symmetry canonicalization for Franka."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rpent.tools.move_to.gripper_symmetry import (
    DEFAULT_FLIP_THRESHOLD_RAD,
    DEFAULT_TIE_MARGIN_RAD,
    DEFAULT_WRIST_SAFE_MARGIN_RAD,
)
from rpent.tools.move_to.gripper_symmetry import (
    canonicalize_parallel_jaw_goal as _canonicalize_parallel_jaw_goal,
)

FRANKA_WRIST_JOINT_INDEX = 6
FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)


def rotation_within_workspace(rotation: Rotation, workspace: Mapping[str, Any]) -> bool:
    """Return True if ``rotation`` lies within ``workspace`` ee_pose_limit bounds."""
    low = workspace.get("ee_pose_limit_min")
    high = workspace.get("ee_pose_limit_max")
    if low is None or high is None or len(low) < 6 or len(high) < 6:
        return True
    low_rpy = np.asarray(low[3:6], dtype=float)
    high_rpy = np.asarray(high[3:6], dtype=float)
    mid_rpy = 0.5 * (low_rpy + high_rpy)
    angles = rotation.as_euler("xyz")
    angles = mid_rpy + (angles - mid_rpy + np.pi) % (2 * np.pi) - np.pi
    return bool(np.all((angles >= low_rpy) & (angles <= high_rpy)))


def canonicalize_parallel_jaw_goal(
    start_rotation: Rotation,
    goal_rotation: Rotation,
    *,
    wrist_joint_rad: float | None = None,
    wrist_limits_rad: tuple[float, float] | None = None,
    wrist_sign: float = 1.0,
    flip_threshold_rad: float = DEFAULT_FLIP_THRESHOLD_RAD,
    tie_margin_rad: float = DEFAULT_TIE_MARGIN_RAD,
    wrist_safe_margin_rad: float = DEFAULT_WRIST_SAFE_MARGIN_RAD,
    allow_flip: bool = True,
    is_within_workspace: Callable[[Rotation], bool] | None = None,
) -> tuple[Rotation, bool]:
    """Choose the shorter, workspace-valid, or wrist-safe orientation between ``goal`` and ``goal * R_z(pi)``."""
    return _canonicalize_parallel_jaw_goal(
        start_rotation,
        goal_rotation,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=wrist_joint_rad,
        wrist_limits_rad=wrist_limits_rad,
        wrist_sign=wrist_sign,
        flip_threshold_rad=flip_threshold_rad,
        tie_margin_rad=tie_margin_rad,
        wrist_safe_margin_rad=wrist_safe_margin_rad,
        allow_flip=allow_flip,
        wrist_limit_only=False,
        is_within_workspace=is_within_workspace,
    )
