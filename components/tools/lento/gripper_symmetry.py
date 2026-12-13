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

"""Parallel-jaw 180-degree local-Z symmetry canonicalization and wrist-limit folding.

Calibrated parallel-jaw manipulation benchmarks define TCP +Z along the jaw
approach axis, so rotating a target orientation by ``pi`` around local +Z
(``goal * R_z(pi)``) preserves the finger plane identically.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

FRANKA_WRIST_JOINT_INDEX = 6
FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
DEFAULT_FLIP_THRESHOLD_RAD = math.radians(100.0)
DEFAULT_TIE_MARGIN_RAD = math.radians(15.0)
DEFAULT_WRIST_SAFE_MARGIN_RAD = 0.35
_FLIP_LOCAL_Z_PI = Rotation.from_euler("z", math.pi)


def fold_yaw_half_turn(angle_rad: float) -> float:
    """Fold a yaw angle modulo ``pi`` into ``(-pi/2, +pi/2]``."""
    angle = float(angle_rad)
    if not math.isfinite(angle):
        return angle
    if abs(angle) <= math.pi / 2.0 + 1e-9:
        return angle
    folded = ((angle + math.pi / 2.0) % math.pi) - math.pi / 2.0
    if abs(folded + math.pi / 2.0) < 1e-9 and angle > 0.0:
        return math.pi / 2.0
    return float(folded)


def fold_parallel_jaw_rotvec_z(
    start_rotation: Rotation,
    rotation_vector_world: object,
    *,
    vertical_cos_threshold: float = 0.7,
    xy_tol_rad: float = 0.15,
    allow_fold: bool = True,
) -> tuple[np.ndarray, bool]:
    """Fold excessive world-Z rotation into ``(-pi/2, +pi/2]`` for vertical parallel jaws.

    When the gripper approaches roughly vertically (``|R_start[2, 2]| >= 0.7``) and
    the requested ``rotation_vector_world`` is predominantly around world Z with
    ``|rz| > pi/2``, folding ``rz`` modulo ``pi`` avoids redundant 180-degree wrist
    spins while preserving jaw geometry. Non-Z tilts and horizontal grasps are left
    unchanged here and handled in full SO(3) by :func:`canonicalize_parallel_jaw_goal`.
    """
    rv = np.asarray(rotation_vector_world, dtype=float)
    if not allow_fold or rv.shape != (3,) or not np.isfinite(rv).all():
        return rv, False
    r_mat = start_rotation.as_matrix()
    if abs(float(r_mat[2, 2])) < vertical_cos_threshold:
        return rv, False
    if math.hypot(float(rv[0]), float(rv[1])) > xy_tol_rad:
        return rv, False
    rz = float(rv[2])
    if abs(rz) <= math.pi / 2.0 + 1e-6:
        return rv, False
    folded_z = fold_yaw_half_turn(rz)
    out = rv.copy()
    out[2] = folded_z
    return out, True


def _wrist_margin(q_rad: float, limits_rad: tuple[float, float]) -> float:
    low, high = float(limits_rad[0]), float(limits_rad[1])
    return min(q_rad - low, high - q_rad)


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
) -> tuple[Rotation, bool]:
    """Choose the shorter or wrist-safe orientation between ``goal`` and ``goal * R_z(pi)``.

    Rules:
    1. If ``angle(start, goal) > flip_threshold_rad`` (default 100 deg) and
       ``angle(start, goal * R_z(pi)) < angle(start, goal)``, select the flipped
       goal so 180-degree redundant twists collapse to 0 deg and >100-degree twists
       take the shorter symmetric path without flipping wrist cameras on small moves.
    2. Near 90 degrees (``|ang_orig - ang_flip| <= tie_margin_rad``) for local-Z
       rotations, when wrist joint position and limits are available and the
       unflipped target approaches/violates limits (margin < ``wrist_safe_margin_rad``),
       select the flipped goal if it yields strictly larger joint-limit margin.
    """
    if not allow_flip:
        return goal_rotation, False

    goal_flip = goal_rotation * _FLIP_LOCAL_Z_PI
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


def flip_goal_local_z_pi(goal_rotation: Rotation) -> Rotation:
    """Return the parallel-jaw 180-degree local-Z symmetric equivalent of ``goal_rotation``."""
    return goal_rotation * _FLIP_LOCAL_Z_PI


def min_parallel_jaw_orientation_error_rad(
    measured_rotation: Rotation,
    goal_rotation: Rotation,
    *,
    symmetry_flipped: bool = False,
) -> float:
    """Return orientation error, accepting the ``R_z(pi)`` equivalent if flipped."""
    err = float((goal_rotation.inv() * measured_rotation).magnitude())
    if symmetry_flipped:
        alt_err = float(
            (flip_goal_local_z_pi(goal_rotation).inv() * measured_rotation).magnitude()
        )
        return min(err, alt_err)
    return err
