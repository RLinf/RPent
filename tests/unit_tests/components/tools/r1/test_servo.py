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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.r1.geometry import Coordinates
from components.tools.r1.servo import CartesianServoMixin, ControlConfig, Measurement


class Arm(CartesianServoMixin):
    """Apply the requested increments directly, with a fixed gripper aperture."""

    def __init__(self, **limits):
        self._config = ControlConfig(**limits)
        self.coordinates = Coordinates(np.zeros(3), np.eye(3))
        self.tool_rotation = np.eye(3)
        self.pose = Measurement(np.zeros(3), np.eye(3), 0.5)
        self.actions = []
        self.ended = False

    def _ended_reason(self):
        return "truncated"

    def _measure_native(self):
        return self.pose

    def _pose_action(self, current, xyz, rotation):
        shift, angle, distance, error = self._bounded_pose_step(current, xyz, rotation)
        return np.r_[shift, angle], distance, error

    def _step(self, action):
        self.actions.append(action)
        rot = Rotation.from_rotvec(action[3:]).as_matrix()
        self.pose = Measurement(
            self.pose.xyz + action[:3], rot @ self.pose.rotation, self.pose.opening
        )


@pytest.mark.parametrize("xyz,rpy", [([0.06, 0.08, 0], None), (None, [0.0, 0.0, 0.45])])
def test_each_step_is_bounded_and_the_arm_must_settle(xyz, rpy):
    arm = Arm()
    result = arm.move_to(xyz, rpy)
    assert result.data["status"] == "reached"
    assert result.data["env_steps"] == len(arm.actions) == 5
    actions = np.asarray(arm.actions)
    assert np.max(np.linalg.norm(actions[:, :3], axis=1)) <= 0.03 + 1e-9
    assert np.max(np.linalg.norm(actions[:, 3:], axis=1)) <= 0.12 + 1e-9
    np.testing.assert_allclose(actions[-1], 0, atol=1e-9)


def test_missing_target_budget_and_competing_terminal_signal():
    arm = Arm(max_motion_steps=1)
    assert arm.move_to().is_error and not arm.actions
    result = arm.move_to([0.1, 0, 0])
    assert result.data["reason"] == "max_steps"
    assert result.data["position_error_m"] == 0.07
    arm.ended = True
    assert arm.move_to([0, 0, 0]).is_error
    assert arm._run_set_gripper(0).is_error
    result = arm._run_world_pose_servo(
        arm.pose.xyz, arm.pose.rotation, check_ended_first=True
    )
    assert result.data["reason"] == "truncated" and len(arm.actions) == 1


@pytest.mark.parametrize(
    "opening,reason,steps", [(0.5, None, 2), (0.0, "blocked", 2), (1.0, "max_steps", 4)]
)
def test_gripper_distinguishes_settled_blocked_and_timeout(opening, reason, steps):
    arm = Arm(settle_steps=2, max_gripper_steps=4)
    result = arm._run_set_gripper(opening)
    assert result.data.get("reason") == reason
    assert result.data["env_steps"] == len(arm.actions) == steps
    np.testing.assert_equal(np.asarray(arm.actions), np.zeros((steps, 6)))


def test_move_ends_when_the_arm_stops_making_progress():
    arm = Arm(stall_steps=3)
    arm._step = arm.actions.append
    result = arm.move_to([0.1, 0, 0])
    assert result.data["reason"] == "stalled"
    assert result.data["env_steps"] == len(arm.actions) == 3


def test_servo_obeys_base_and_tool_rotations_and_holds_the_pose_for_grasp():
    arm = Arm()
    yaw = Rotation.from_euler("z", np.pi / 2).as_matrix()
    arm.coordinates = Coordinates(np.array([0.1, 0, 0]), yaw)
    arm.tool_rotation = Rotation.from_euler("x", np.pi / 2).as_matrix()
    result = arm.move_to([0.06, 0, 0], [np.pi / 2, 0, 0])
    assert result.data["status"] == "reached"
    np.testing.assert_allclose(arm.pose.xyz, [0.1, 0.06, 0], atol=1e-12)
    np.testing.assert_allclose(arm.pose.rotation, yaw, atol=1e-12)

    def hold(action, opening, error, within):
        assert (opening, error, within) == (0, -0.5, False)
        np.testing.assert_allclose(action, 0, atol=1e-12)

    assert arm._run_set_gripper(0, apply_gripper=hold).data["reason"] == "blocked"
