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

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

FRANKA_WRIST_JOINT_INDEX = 6
FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
DEFAULT_FLIP_THRESHOLD_RAD = math.radians(100.0)
DEFAULT_TIE_MARGIN_RAD = math.radians(15.0)
DEFAULT_WRIST_SAFE_MARGIN_RAD = 0.35
_FLIP_LOCAL_Z_PI = Rotation.from_euler("z", math.pi)


def _wrist_margin(q_rad: float, limits_rad: tuple[float, float]) -> float:
    low, high = float(limits_rad[0]), float(limits_rad[1])
    return min(q_rad - low, high - q_rad)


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
    """Choose the shorter, workspace-valid, or wrist-safe orientation between ``goal`` and ``goal * R_z(pi)``.

    Franka + Robotiq parallel-jaw grippers align TCP +Z with the jaw approach axis,
    so rotating by ``pi`` around local +Z preserves the finger plane identically.
    Flipping is disabled whenever ``allow_flip=False`` (e.g., while holding an
    object whose geometry may be asymmetric).

    Selection rules (when ``allow_flip=True``):
    1. If ``is_within_workspace`` is provided and ``goal`` violates the configured
       rotation workspace while ``goal * R_z(pi)`` is valid, select the flipped goal.
    2. If ``angle(start, goal) > flip_threshold_rad`` (default 100 deg) and
       ``angle(start, goal * R_z(pi)) < angle(start, goal)`` (and flipped stays
       workspace-valid when checked), select the flipped goal so redundant large
       yaw twists take the shorter symmetric path.
    3. Near 90 degrees (``|ang_orig - ang_flip| <= tie_margin_rad``) for local-Z
       rotations, when Joint 7 position and limits are available and the unflipped
       target approaches/violates limits (margin < ``wrist_safe_margin_rad``),
       select the flipped goal if it yields strictly larger joint-limit margin
       (and remains workspace-valid when checked).
    """
    if not allow_flip:
        return goal_rotation, False

    goal_flip = goal_rotation * _FLIP_LOCAL_Z_PI
    orig_valid = (
        True
        if is_within_workspace is None
        else bool(is_within_workspace(goal_rotation))
    )
    flip_valid = (
        True if is_within_workspace is None else bool(is_within_workspace(goal_flip))
    )

    if not orig_valid and flip_valid:
        return goal_flip, True
    if not flip_valid:
        return goal_rotation, False

    rel_orig = start_rotation.inv() * goal_rotation
    rel_flip = start_rotation.inv() * goal_flip
    ang_orig = float(rel_orig.magnitude())
    ang_flip = float(rel_flip.magnitude())

    if ang_orig > flip_threshold_rad and ang_flip + 1e-6 < ang_orig:
        return goal_flip, True

    if (
        wrist_joint_rad is not None
        and wrist_limits_rad is not None
        and math.isfinite(float(wrist_joint_rad))
        and abs(ang_orig - ang_flip) <= tie_margin_rad
        and ang_orig > 1e-6
    ):
        rv_orig = rel_orig.as_rotvec()
        rv_flip = rel_flip.as_rotvec()
        if abs(float(rv_orig[2])) >= 0.7 * ang_orig:
            q_orig = float(wrist_joint_rad) + float(wrist_sign) * float(rv_orig[2])
            q_flip = float(wrist_joint_rad) + float(wrist_sign) * float(rv_flip[2])
            m_orig = _wrist_margin(q_orig, wrist_limits_rad)
            m_flip = _wrist_margin(q_flip, wrist_limits_rad)
            if m_orig < wrist_safe_margin_rad and m_flip > m_orig + 0.15:
                return goal_flip, True

    return goal_rotation, False
