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

"""Unit tests for shared parallel-jaw symmetry and motion stall helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rpent.tools.move_to import (
    PlanarStallDetector,
    PoseStallDetector,
    allow_parallel_jaw_flip,
    canonicalize_parallel_jaw_goal,
    flip_goal_about_axis,
    flip_goal_local_z_pi,
    min_parallel_jaw_orientation_error_rad,
)

_FRANKA_LIMITS = (-2.8973, 2.8973)
_G2_LIMITS = (-math.pi / 2.0, math.pi / 2.0)


def test_canonicalize_parallel_jaw_goal_and_wrist_tiebreak() -> None:
    start = Rotation.from_euler("x", math.pi)
    goal_180 = start * Rotation.from_euler("z", math.pi)

    # Without wrist info, wrist_limit_only=True preserves exact target orientation.
    canon_default, flipped_default = canonicalize_parallel_jaw_goal(
        start, goal_180, approach_axis=(0.0, 0.0, 1.0)
    )
    assert flipped_default is False
    assert (goal_180.inv() * canon_default).magnitude() < 1e-6

    # Explicit wrist_limit_only=False selects shortest rotation.
    canon, flipped = canonicalize_parallel_jaw_goal(
        start, goal_180, approach_axis=(0.0, 0.0, 1.0), wrist_limit_only=False
    )
    assert flipped is True
    assert (start.inv() * canon).magnitude() < 1e-6

    # Near 90 deg with wrist close to upper stop flips to increase clearance.
    goal_90 = start * Rotation.from_euler("z", math.pi / 2.0)
    canon_j7, flipped_j7 = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=2.5,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert flipped_j7 is True
    assert (
        min_parallel_jaw_orientation_error_rad(
            goal_90, canon_j7, symmetry_flipped=True, approach_axis=(0.0, 0.0, 1.0)
        )
        < 1e-6
    )
    assert (flip_goal_local_z_pi(canon_j7).inv() * goal_90).magnitude() < 1e-6

    # Same 90 deg rotation when wrist is centered stays unflipped.
    _, flipped_center = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=0.0,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert flipped_center is False

    # Disabling symmetry flip preserves original target even near wrist limit.
    same, flipped_off = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=2.5,
        wrist_limits_rad=_FRANKA_LIMITS,
        allow_flip=False,
    )
    assert flipped_off is False
    assert (same.inv() * goal_90).magnitude() < 1e-6

    # Tiny legal rotation near a wrist limit must NOT flip ~180 deg across the cut.
    goal_tiny = start * Rotation.from_euler("z", 0.01)
    same_tiny, flipped_tiny = canonicalize_parallel_jaw_goal(
        start,
        goal_tiny,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=2.65,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert flipped_tiny is False
    assert (same_tiny.inv() * goal_tiny).magnitude() < 1e-6

    # Exact pi local-Z rotation near either wrist limit flips cleanly to zero rotation.
    canon_pi, flipped_pi = canonicalize_parallel_jaw_goal(
        start,
        goal_180,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=-2.65,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert flipped_pi is True
    assert (start.inv() * canon_pi).magnitude() < 1e-6

    # Non-approach-axis rotation with magnitude pi must NOT flip at centered wrist.
    goal_tilt_pi = (
        start * Rotation.from_euler("x", 2.8) * Rotation.from_euler("z", math.pi)
    )
    _, flipped_non_z = canonicalize_parallel_jaw_goal(
        start,
        goal_tilt_pi,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=0.0,
        wrist_limits_rad=_G2_LIMITS,
    )
    assert flipped_non_z is False


@pytest.mark.parametrize(
    ("wrist_rad", "limits_rad", "request_rad", "expect_flip"),
    [
        # Wrist resting at or just past a limit: small moves keep the exact goal.
        (2.61, (-2.607, 2.607), 0.0005, False),
        (2.8970, _FRANKA_LIMITS, 0.002, False),
        (2.8970, _FRANKA_LIMITS, 0.04, False),
        # Wrist between soft and hard limits: small moves either way keep the goal.
        (2.75, (-2.607, 2.607), 0.002, False),
        (2.75, (-2.607, 2.607), -0.1, False),
        # A move that itself pushes the wrist well past the limit still flips.
        (2.80, _FRANKA_LIMITS, 0.2, True),
        (2.75, (-2.607, 2.607), 0.2, True),
    ],
)
def test_wrist_limit_flip_needs_a_breach_added_by_the_move(
    wrist_rad: float,
    limits_rad: tuple[float, float],
    request_rad: float,
    expect_flip: bool,
) -> None:
    start = Rotation.from_euler("xyz", [2.9, 0.3, -1.1])
    goal = start * Rotation.from_euler("z", request_rad)
    canon, flipped = canonicalize_parallel_jaw_goal(
        start,
        goal,
        approach_axis=(0.0, 0.0, 1.0),
        wrist_joint_rad=wrist_rad,
        wrist_limits_rad=limits_rad,
    )
    assert flipped is expect_flip
    commanded = (start.inv() * canon).magnitude()
    if expect_flip:
        assert commanded == pytest.approx(math.pi - abs(request_rad), abs=1e-6)
    else:
        assert commanded == pytest.approx(abs(request_rad), abs=1e-6)


@pytest.mark.parametrize(
    ("gripper_cmd", "last_gripper_cmd", "pad_contact", "expected"),
    [
        # An explicit command decides alone.
        (-1.0, 1.0, True, True),
        (1.0, -1.0, False, False),
        # A hold never flips while a pad touches something.
        (0.0, -1.0, True, False),
        # Otherwise the last executed command decides.
        (0.0, -1.0, False, True),
        (0.0, -1.0, None, True),
        (0.0, 1.0, False, False),
        (0.0, 1.0, None, False),
        # With no command yet, only a confirmed empty hand may flip.
        (0.0, None, False, True),
        (0.0, None, None, False),
    ],
)
def test_allow_parallel_jaw_flip(
    gripper_cmd: float,
    last_gripper_cmd: float | None,
    pad_contact: bool | None,
    expected: bool,
) -> None:
    allowed = allow_parallel_jaw_flip(
        gripper_cmd, last_gripper_cmd=last_gripper_cmd, pad_contact=pad_contact
    )
    assert allowed is expected


def test_explicit_non_z_approach_axis_and_validation() -> None:
    start = Rotation.identity()
    # Custom TCP +X approach axis: a 90 deg rotation around local +X near wrist limit
    # flips by pi around local +X (not local +Z).
    goal_x90 = start * Rotation.from_euler("x", math.pi / 2.0)
    canon_x, flipped_x = canonicalize_parallel_jaw_goal(
        start,
        goal_x90,
        approach_axis=(1.0, 0.0, 0.0),
        wrist_joint_rad=2.5,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert flipped_x is True
    assert (
        flip_goal_about_axis(canon_x, (1.0, 0.0, 0.0)).inv() * goal_x90
    ).magnitude() < 1e-6
    assert (
        min_parallel_jaw_orientation_error_rad(
            goal_x90, canon_x, symmetry_flipped=True, approach_axis=(1.0, 0.0, 0.0)
        )
        < 1e-6
    )

    with pytest.raises(ValueError, match="approach_axis"):
        canonicalize_parallel_jaw_goal(start, goal_x90, approach_axis=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="approach_axis"):
        canonicalize_parallel_jaw_goal(
            start, goal_x90, approach_axis=(float("nan"), 0.0, 1.0)
        )


def test_stall_detector_progression_validation_and_nan_safety() -> None:
    pose_det = PoseStallDetector()
    for _ in range(30):
        pose_det.record(np.zeros(3), np.eye(3))
        assert pose_det.is_stalled() is False
    pose_det.record(np.zeros(3), np.eye(3))
    assert pose_det.is_stalled() is True

    base_det = PlanarStallDetector()
    for _ in range(30):
        base_det.record(1.0, 2.0, 0.3)
        assert base_det.is_stalled() is False
    base_det.record(1.0, 2.0, 0.3)
    assert base_det.is_stalled() is True

    with pytest.raises(ValueError, match="window"):
        PoseStallDetector(window=0)
    with pytest.raises(ValueError, match="min_steps"):
        PlanarStallDetector(min_steps=-1)
    with pytest.raises(ValueError, match="pos_tol_m"):
        PoseStallDetector(pos_tol_m=-0.01)

    det = PoseStallDetector(window=2, min_steps=2)
    for _ in range(3):
        det.record(np.array([np.nan, 0.0, 0.0]), np.eye(3))
    assert det.is_stalled() is False

    pdet = PlanarStallDetector(window=2, min_steps=2)
    for _ in range(3):
        pdet.record(float("nan"), 0.0, 0.0)
    assert pdet.is_stalled() is False
