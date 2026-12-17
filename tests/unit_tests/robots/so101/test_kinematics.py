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

"""Offline tests for SO-101 forward and inverse kinematics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robots.so101.kinematics import SO101Kinematics

REST = np.array([-0.00872665, -1.66329878, 1.58475896, 1.01927228, -0.01396263])


@pytest.mark.parametrize(
    "joints",
    [
        REST,
        REST + np.array([0.3, 0.3, -0.4, 0.2, 0.5]),
        REST + np.array([-0.6, 0.5, -0.8, -0.3, -0.2]),
    ],
)
def test_inverse_recovers_the_joints_forward_produced(joints):
    kinematics = SO101Kinematics()
    pose = kinematics.forward(joints)
    solved = kinematics.inverse(
        pose["position"], pose["pitch"], roll=joints[4], reference=joints
    )
    np.testing.assert_allclose(solved, joints, atol=1e-9)


def test_pan_turns_the_tool_toward_negative_y():
    """Increasing pan swings the arm to its right, which slides the wrist view left."""
    kinematics = SO101Kinematics()
    turned = REST.copy()
    turned[0] = 0.4
    assert (
        kinematics.forward(turned)["position"][1]
        < kinematics.forward(REST)["position"][1]
    )


def test_forward_matches_the_urdf_reference_pose():
    """The URDF fingertip frame (gripper_frame_link) sits here at rest."""
    pose = SO101Kinematics().forward(REST)
    np.testing.assert_allclose(pose["position"], [0.1761, 0.0013, 0.0165], atol=5e-4)
    assert math.degrees(pose["pitch"]) == pytest.approx(-58.5, abs=0.5)


def test_jaws_can_point_straight_down_over_the_table():
    """Top-down grasps need a near -90 deg hand pitch in front of the arm."""
    kinematics = SO101Kinematics()
    seed = np.array([0.0, -0.313, -0.477, 1.658, 0.0])
    solved = kinematics.inverse(
        [0.22, 0.0, 0.08], math.radians(-85.0), roll=0.0, reference=seed
    )
    assert math.degrees(kinematics.forward(solved)["pitch"]) == pytest.approx(
        -85.0, abs=0.5
    )


def test_lowering_the_elbow_lifts_the_tool():
    """Dropping elbow_flex tilts the wrist camera forward over the workspace."""
    kinematics = SO101Kinematics()
    raised = REST.copy()
    raised[2] -= 0.6
    assert (
        kinematics.forward(raised)["position"][2]
        > kinematics.forward(REST)["position"][2]
    )


def test_inverse_rejects_an_unreachable_target():
    with pytest.raises(ValueError, match="could not reach"):
        SO101Kinematics().inverse([1.0, 0.0, 0.1], 0.0, roll=0.0)


def test_inverse_keeps_the_requested_roll():
    kinematics = SO101Kinematics()
    pose = kinematics.forward(REST)
    solved = kinematics.inverse(
        pose["position"], pose["pitch"], roll=0.7, reference=REST
    )
    assert solved[4] == pytest.approx(0.7)
    reached = kinematics.forward(solved)
    np.testing.assert_allclose(reached["position"], pose["position"], atol=1e-3)
    assert reached["pitch"] == pytest.approx(pose["pitch"], abs=1e-3)


def test_relaxation_reaches_a_pose_the_exact_solver_rejects():
    kinematics = SO101Kinematics()
    target = [0.157, -0.1, 0.06]
    with pytest.raises(ValueError, match="could not reach"):
        kinematics.solve(target, -0.8, roll=0.0, reference=REST)

    solution = kinematics.solve(
        target, -0.8, roll=0.0, reference=REST, allow_relax=True
    )

    reached = kinematics.forward(solution.joints)
    # Position is never given up; only the tilt is.
    np.testing.assert_allclose(reached["position"], target, atol=2e-3)
    assert solution.position_error <= kinematics.TOLERANCE
    assert solution.relaxed.keys() <= {"pitch_rad", "roll_rad"}
    assert solution.relaxed
    assert abs(solution.pitch + 0.8) <= np.radians(20.0) + 1e-9


def test_relaxation_keeps_an_exact_solution_exact():
    kinematics = SO101Kinematics()
    pose = kinematics.forward(REST)
    solution = kinematics.solve(
        pose["position"], pose["pitch"], roll=REST[4], reference=REST, allow_relax=True
    )
    assert solution.relaxed == {}
    np.testing.assert_allclose(solution.joints, REST, atol=1e-9)


def test_nearest_reachable_position_is_used_only_when_allowed():
    kinematics = SO101Kinematics()
    target = [0.5, 0.0, 0.06]

    with pytest.raises(ValueError, match="could not reach"):
        kinematics.solve(target, -0.8, roll=0.0, reference=REST, allow_relax=True)

    solution = kinematics.solve(
        target, -0.8, roll=0.0, reference=REST, allow_relax=True, max_shift_m=0.06
    )

    reached = kinematics.forward(solution.joints)["position"]
    assert 0.0 < solution.position_shift_m <= 0.06
    np.testing.assert_allclose(reached, solution.position, atol=2e-3)
    # The shift is the distance from the request, along the arm's extension.
    assert np.linalg.norm(reached - np.array(target)) == pytest.approx(
        solution.position_shift_m, abs=2e-3
    )
    assert reached[0] < target[0]


def test_a_reachable_pose_is_never_shifted():
    kinematics = SO101Kinematics()
    pose = kinematics.forward(REST)
    solution = kinematics.solve(
        pose["position"],
        pose["pitch"],
        roll=REST[4],
        reference=REST,
        allow_relax=True,
        max_shift_m=0.06,
    )
    assert solution.position_shift_m == 0.0
    assert solution.relaxed == {}
