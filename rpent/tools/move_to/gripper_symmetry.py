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

"""Parallel-jaw 180-degree approach-axis symmetry canonicalization.

A symmetric two-finger parallel-jaw gripper is invariant to a ``pi`` rotation
about its TCP jaw approach axis ``approach_axis`` (``goal * R(axis, pi)``).
Callers pass ``approach_axis`` explicitly in the TCP frame and, when using
wrist-limit folding, supply ``wrist_joint_rad`` / ``wrist_limits_rad`` for the
revolute wrist joint that rotates directly about ``approach_axis``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation

DEFAULT_APPROACH_AXIS: tuple[float, float, float] = (0.0, 0.0, 1.0)
DEFAULT_FLIP_THRESHOLD_RAD = math.radians(100.0)
DEFAULT_TIE_MARGIN_RAD = math.radians(15.0)
DEFAULT_WRIST_SAFE_MARGIN_RAD = 0.35
_MIN_SAFE_MARGIN_FLIP_ROTATION_RAD = math.radians(45.0)
# Default orientation tolerance of the Lento move primitives: an overshoot this
# small still reaches the unflipped goal, so it is not worth a half-turn.
_LIMIT_BREACH_TOLERANCE_RAD = 0.05


def _normalize_approach_axis(approach_axis: Sequence[float] | np.ndarray) -> np.ndarray:
    axis = np.asarray(approach_axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError(
            f"approach_axis must be a finite 3-vector, got {approach_axis!r}"
        )
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-6:
        raise ValueError(f"approach_axis must be non-zero, got {approach_axis!r}")
    return axis / norm


def _flip_about_unit_axis_pi(axis_unit: np.ndarray) -> Rotation:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(math.pi * axis_unit)


def _wrist_margin(q_rad: float, limits_rad: tuple[float, float]) -> float:
    low, high = float(limits_rad[0]), float(limits_rad[1])
    return min(q_rad - low, high - q_rad)


def flip_goal_about_axis(
    goal_rotation: Rotation,
    approach_axis: Sequence[float] | np.ndarray = DEFAULT_APPROACH_AXIS,
) -> Rotation:
    """Return the 180-degree symmetric equivalent of ``goal_rotation`` about ``approach_axis``."""
    return goal_rotation * _flip_about_unit_axis_pi(
        _normalize_approach_axis(approach_axis)
    )


def flip_goal_local_z_pi(goal_rotation: Rotation) -> Rotation:
    """Return the parallel-jaw 180-degree local-+Z symmetric equivalent of ``goal_rotation``."""
    return flip_goal_about_axis(goal_rotation, DEFAULT_APPROACH_AXIS)


def canonicalize_parallel_jaw_goal(
    start_rotation: Rotation,
    goal_rotation: Rotation,
    *,
    approach_axis: Sequence[float] | np.ndarray = DEFAULT_APPROACH_AXIS,
    wrist_joint_rad: float | None = None,
    wrist_limits_rad: tuple[float, float] | None = None,
    wrist_sign: float = 1.0,
    flip_threshold_rad: float = DEFAULT_FLIP_THRESHOLD_RAD,
    tie_margin_rad: float = DEFAULT_TIE_MARGIN_RAD,
    wrist_safe_margin_rad: float = DEFAULT_WRIST_SAFE_MARGIN_RAD,
    allow_flip: bool = True,
    wrist_limit_only: bool = True,
    is_within_workspace: Callable[[Rotation], bool] | None = None,
) -> tuple[Rotation, bool]:
    """Choose between ``goal_rotation`` and its 180-degree equivalent about ``approach_axis``.

    Args:
        start_rotation: Current TCP orientation in the world frame.
        goal_rotation: Requested TCP orientation in the world frame.
        approach_axis: TCP-frame axis along the jaw approach direction; the
            alternative goal is ``goal_rotation * R(approach_axis, pi)``.
        wrist_joint_rad: Current angle of the revolute wrist joint that rotates
            directly about ``approach_axis``. Do not pass a joint whose axis is
            orthogonal to it. ``None`` disables the wrist-limit rules.
        wrist_limits_rad: ``(low, high)`` limits of that joint.
        wrist_sign: Sign relating rotation about ``approach_axis`` to the joint.
        flip_threshold_rad: With ``wrist_limit_only=False``, rotations larger
            than this take the equivalent when it is shorter.
        tie_margin_rad: With ``wrist_limit_only=False``, the wrist-limit rules
            apply only when both rotations differ by at most this much.
        wrist_safe_margin_rad: Clearance below which a rotation of at least 45
            degrees counts as too close to a limit.
        allow_flip: ``False`` returns ``goal_rotation`` unchanged, for moves
            that hold an object.
        wrist_limit_only: When ``True``, ignore ``flip_threshold_rad`` and
            ``tie_margin_rad``. The exact goal is kept unless this move would
            push the wrist more than 0.05 rad past a limit (or past its current
            angle when it already rests beyond one) or inside
            ``wrist_safe_margin_rad``, and the equivalent has at least 0.15 rad
            more clearance.
        is_within_workspace: Optional check of a candidate orientation against
            the rotation workspace. When only one candidate passes, it is
            chosen; when neither does, the goal is returned unchanged.

    Returns:
        The chosen orientation and whether it is the flipped equivalent.
    """
    axis_unit = _normalize_approach_axis(approach_axis)
    if not allow_flip:
        return goal_rotation, False

    goal_flip = goal_rotation * _flip_about_unit_axis_pi(axis_unit)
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

    if (
        not wrist_limit_only
        and ang_orig > flip_threshold_rad
        and ang_flip + 1e-6 < ang_orig
    ):
        return goal_flip, True

    if (
        wrist_joint_rad is not None
        and wrist_limits_rad is not None
        and math.isfinite(float(wrist_joint_rad))
        and (wrist_limit_only or abs(ang_orig - ang_flip) <= tie_margin_rad)
        and ang_orig > 1e-6
    ):
        rv_orig = rel_orig.as_rotvec()
        rv_flip = rel_flip.as_rotvec()
        axis_orig = float(np.dot(rv_orig, axis_unit))
        axis_flip = float(np.dot(rv_flip, axis_unit))
        if abs(axis_orig) >= 0.7 * ang_orig:
            w = float(wrist_joint_rad)
            s = float(wrist_sign)
            if ang_orig >= math.pi - 1e-3:
                # At the +/-pi cut the rotation-vector sign is arbitrary; evaluate
                # worst-case clearance across both half-turn directions.
                m_orig = min(
                    _wrist_margin(w + s * abs(axis_orig), wrist_limits_rad),
                    _wrist_margin(w - s * abs(axis_orig), wrist_limits_rad),
                )
            else:
                m_orig = _wrist_margin(w + s * axis_orig, wrist_limits_rad)
            m_flip = _wrist_margin(w + s * axis_flip, wrist_limits_rad)
            # A breach counts only when this move adds it: compare against the
            # clearance the wrist already has (negative beyond a soft limit).
            m_start = _wrist_margin(w, wrist_limits_rad)
            breaches_limit = m_orig < min(0.0, m_start) - _LIMIT_BREACH_TOLERANCE_RAD
            large_near_limit = (
                m_orig < wrist_safe_margin_rad
                and ang_orig >= _MIN_SAFE_MARGIN_FLIP_ROTATION_RAD
            )
            if (breaches_limit or large_near_limit) and m_flip > m_orig + 0.15:
                return goal_flip, True

    return goal_rotation, False


def allow_parallel_jaw_flip(
    gripper_cmd: float,
    *,
    last_gripper_cmd: float | None,
    pad_contact: bool | None,
) -> bool:
    """Decide whether a move may take the flipped goal without swinging a held object.

    Args:
        gripper_cmd: Signed command of this move: negative opens, positive
            closes, ``0`` holds the current state.
        last_gripper_cmd: Last non-zero command that executed, or ``None``
            when none has.
        pad_contact: Whether a finger pad touches an object, or ``None`` when
            the reading is unavailable.

    Returns:
        ``True`` for an opening move. A hold returns ``True`` when the pads
        report no contact or no reading and the last executed command opened
        the gripper, or when no command has executed and the pads report no
        contact. Every other case returns ``False``.
    """
    if gripper_cmd < 0.0:
        return True
    if gripper_cmd > 0.0 or pad_contact is True:
        return False
    if last_gripper_cmd is not None:
        return float(last_gripper_cmd) < 0.0
    return pad_contact is False


def resolve_parallel_jaw_goal(
    act: Any,
    xyz: np.ndarray | None,
    start_pose: np.ndarray,
    *,
    hold_allows_flip: bool,
    approach_axis: Sequence[float] | np.ndarray,
    wrist_joint_rad: float | None,
    wrist_limits_rad: tuple[float, float] | None,
) -> tuple[np.ndarray, bool]:
    """Resolve a ``move_pose`` or ``move_delta`` action into a wrist-safe TCP goal.

    Args:
        act: Validated action. ``move_delta`` reads ``dxyz`` and
            ``rotation_vector_world``; ``move_pose`` reads ``quaternion_xyzw``.
            Both read ``gripper``.
        xyz: World position of a ``move_pose``, or ``None`` to keep the start
            position.
        start_pose: 4x4 world-from-TCP pose at the start of the move.
        hold_allows_flip: Whether a move that holds the gripper may flip.
        approach_axis: See ``canonicalize_parallel_jaw_goal``.
        wrist_joint_rad: See ``canonicalize_parallel_jaw_goal``.
        wrist_limits_rad: See ``canonicalize_parallel_jaw_goal``.

    Returns:
        The 4x4 world-from-TCP goal and whether its orientation is flipped.
    """
    from scipy.spatial.transform import Rotation

    goal = start_pose.copy()
    start_rot = Rotation.from_matrix(start_pose[:3, :3])
    goal_rot = start_rot
    if act.primitive == "move_delta":
        goal[:3, 3] += act.dxyz
        if act.rotation_vector_world is not None:
            goal_rot = Rotation.from_rotvec(act.rotation_vector_world) * start_rot
    else:
        if xyz is not None:
            goal[:3, 3] = xyz
        if act.quaternion_xyzw is not None:
            goal_rot = Rotation.from_quat(act.quaternion_xyzw)
    holds = act.gripper in ("hold", 0)
    goal_rot, flipped = canonicalize_parallel_jaw_goal(
        start_rot,
        goal_rot,
        approach_axis=approach_axis,
        wrist_joint_rad=wrist_joint_rad,
        wrist_limits_rad=wrist_limits_rad,
        allow_flip=hold_allows_flip if holds else act.gripper < 0,
    )
    goal[:3, :3] = goal_rot.as_matrix()
    return goal, flipped


def min_parallel_jaw_orientation_error_rad(
    measured_rotation: Rotation,
    goal_rotation: Rotation,
    *,
    symmetry_flipped: bool = False,
    approach_axis: Sequence[float] | np.ndarray = DEFAULT_APPROACH_AXIS,
) -> float:
    """Return orientation error, accepting the ``R(approach_axis, pi)`` equivalent if flipped."""
    err = float((goal_rotation.inv() * measured_rotation).magnitude())
    if symmetry_flipped:
        alt_err = float(
            (
                flip_goal_about_axis(goal_rotation, approach_axis).inv()
                * measured_rotation
            ).magnitude()
        )
        return min(err, alt_err)
    return err
