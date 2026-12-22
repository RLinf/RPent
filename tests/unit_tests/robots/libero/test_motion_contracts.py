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

"""Observable position/yaw control contracts without a simulator."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.libero.tools import LiberoPrimitives
from rpent.tools.toolkit import ToolCancelled


class MotionEnv:
    def __init__(self, yaw=0.0, terminal=None):
        self.xyz = np.zeros(3)
        self.yaw = yaw
        self.actions = []
        self.terminated = False
        self.truncated = False
        self.terminal = terminal
        self.last_obs = self.observation()

    def observation(self):
        return {"states": np.concatenate((self.xyz, np.zeros(5)))}

    def raw_obs(self):
        rotation = Rotation.from_euler("z", self.yaw) * Rotation.from_euler("x", np.pi)
        return {
            "robot0_eef_pos": self.xyz.copy(),
            "robot0_eef_quat": rotation.as_quat(),
        }

    def step(self, action):
        self.actions.append(action.copy())
        self.xyz += action[:3] * 0.05
        self.yaw += float(action[5]) * 0.1
        self.terminated = self.terminal == "terminated"
        self.truncated = self.terminal == "truncated"
        self.last_obs = self.observation()
        return self.last_obs, 0, self.terminated, self.truncated, {}


def primitives(env):
    driver = LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=lambda: None
    )
    driver.set_obs(env.observation())
    return driver


@pytest.mark.parametrize("target_xyz", [[0, 0, 0], [0.05, 0, 0]])
def test_move_to_finishes_yaw_even_after_position_converges(target_xyz):
    env = MotionEnv()
    result = primitives(env).move_to(target_xyz, target_yaw=0.8).data
    assert len(env.actions) > 1
    assert abs(env.yaw - 0.8) < 0.02
    assert np.linalg.norm(env.xyz - np.asarray(target_xyz)) < 0.012
    assert abs(result["final_yaw_error_rad"]) < 0.02


def test_move_to_takes_shortest_yaw_path_across_pi():
    env = MotionEnv(yaw=np.pi - 0.03)
    result = primitives(env).move_to([0, 0, 0], target_yaw=-np.pi + 0.03).data
    assert len(env.actions) == 1
    assert env.actions[0][5] > 0
    assert abs(result["final_yaw_error_rad"]) < 0.02


@pytest.mark.parametrize("target_x,steps", [(0.0, 0), (0.05, 2)])
def test_position_only_move_does_not_read_orientation(target_x, steps):
    env = MotionEnv()

    def unexpected():
        pytest.fail("Position-only control must not require quaternion observations")

    env.raw_obs = unexpected
    result = primitives(env).move_to([target_x, 0, 0]).data
    assert result["final_dist_m"] < 0.012
    assert result["reached"] is True and result["move_status"] == "reached"
    assert result["steps_used"] == len(env.actions) == steps
    assert all(action[5] == 0 for action in env.actions)
    assert "final_yaw_error_rad" not in result


@pytest.mark.parametrize("terminal", ["terminated", "truncated"])
def test_yaw_control_stops_at_native_terminal_flags(terminal):
    env = MotionEnv(terminal=terminal)
    result = primitives(env).move_to([0, 0, 0], target_yaw=0.8).data
    assert len(env.actions) == 1
    assert result[terminal] is True
    assert result["reached"] is False and result["move_status"] == "episode_ended"


@pytest.mark.parametrize("terminal", ["terminated", "truncated"])
def test_move_to_stops_before_stepping_an_already_terminal_env(terminal):
    env = MotionEnv()
    setattr(env, terminal, True)
    result = primitives(env).move_to([0.2, 0, 0]).data
    assert env.actions == []
    assert result["steps_used"] == 0
    assert result[terminal] is True
    assert result["reached"] is False and result["move_status"] == "episode_ended"


@pytest.mark.parametrize("terminal", ["terminated", "truncated"])
def test_set_gripper_counts_only_steps_before_episode_end(terminal):
    env = MotionEnv(terminal=terminal)
    driver = primitives(env)
    result = driver.set_gripper(gripper=1, steps=3).data
    assert result["steps"] == 3
    assert result["steps_used"] == len(env.actions) == 1
    assert result[terminal]

    stopped = driver.set_gripper().data
    assert stopped["steps_used"] == 0
    assert len(env.actions) == 1


def test_yaw_control_respects_budget_and_requested_tolerance():
    env = MotionEnv()
    miss = primitives(env).move_to([0, 0, 0], target_yaw=0.8, max_steps=2)
    assert not miss.is_error
    result = miss.data
    assert len(env.actions) == 2
    assert result["final_yaw_error_rad"] > 0.5
    assert result["reached"] is False and result["move_status"] == "not_reached"
    result = primitives(env).move_to([0, 0, 0], target_yaw=0.21, yaw_tol=0.03).data
    assert len(env.actions) == 2
    assert abs(result["final_yaw_error_rad"]) < 0.03
    assert result["reached"] is True and result["move_status"] == "reached"


@pytest.mark.parametrize("name", ["yaw_tol", "step_clip", "yaw_step_clip"])
@pytest.mark.parametrize("value", [0, -0.1, np.nan, np.inf])
def test_invalid_servo_limit_fails_before_actions(name, value):
    env = MotionEnv()
    with pytest.raises(ValueError, match=rf"^{name}\b"):
        primitives(env).move_to([0, 0, 0], target_yaw=0.8, **{name: value})
    assert not env.actions


@pytest.mark.parametrize("target_yaw", [np.nan, np.inf])
def test_non_finite_yaw_target_fails_before_actions(target_yaw):
    env = MotionEnv()
    with pytest.raises(ValueError, match="target_yaw must be finite"):
        primitives(env).move_to([0, 0, 0], target_yaw=target_yaw)
    assert not env.actions


def test_move_to_clips_each_cartesian_axis_before_scaling():
    env = MotionEnv()
    primitives(env).move_to([0.03, -0.04, 0.005], step_clip=0.01, max_steps=1)
    np.testing.assert_allclose(env.actions[0][:3], [0.2, -0.2, 0.1])


@pytest.mark.parametrize("gripper", [float("nan"), float("inf")])
@pytest.mark.parametrize("target_x,max_steps", [(0.05, 1), (0.0, 1), (0.05, 0)])
def test_non_finite_gripper_fails_before_actions(gripper, target_x, max_steps):
    env = MotionEnv()
    with pytest.raises(ValueError, match="gripper must be finite"):
        primitives(env).move_to([target_x, 0, 0], gripper=gripper, max_steps=max_steps)
    assert not env.actions


class TiltingMotionEnv(MotionEnv):
    def __init__(self, horizontal_projection, *, tilt_after=0, terminal=None):
        super().__init__(terminal=terminal)
        self.pitch = np.arccos(horizontal_projection)
        self.tilt_after = tilt_after

    def raw_obs(self):
        if len(self.actions) < self.tilt_after:
            return super().raw_obs()
        rotation = Rotation.from_euler("z", self.yaw) * Rotation.from_euler(
            "y", self.pitch
        )
        return {"robot0_eef_quat": rotation.as_quat()}


@pytest.mark.parametrize("projection", [0.0, 0.5e-6, -0.5e-6])
@pytest.mark.parametrize("max_steps", [0, 80])
def test_vertical_x_axis_returns_error_even_at_target(projection, max_steps):
    env = TiltingMotionEnv(projection)
    result = (
        primitives(env).move_to([0, 0, 0], target_yaw=0.0, max_steps=max_steps).data
    )
    assert result["name"] == "move_to"
    assert result["reached"] is False
    assert result["move_status"] == "degenerate_orientation"
    assert "nearly vertical" in result["error"]
    assert "1e-6" in result["error"]
    assert "final_yaw_error_rad" not in result
    assert not env.actions


@pytest.mark.parametrize(
    ("max_steps", "terminal"),
    [(80, None), (1, None), (80, "terminated"), (80, "truncated")],
)
def test_yaw_becoming_degenerate_stops_without_reporting_convergence(
    max_steps, terminal
):
    env = TiltingMotionEnv(0.0, tilt_after=1, terminal=terminal)
    result = (
        primitives(env).move_to([0, 0, 0], target_yaw=0.1, max_steps=max_steps).data
    )
    assert result["name"] == "move_to"
    assert result["reached"] is False
    assert result["move_status"] == "degenerate_orientation"
    assert "nearly vertical" in result["error"]
    assert "final_yaw_error_rad" not in result
    assert len(env.actions) == 1


def test_yaw_projection_above_threshold_is_accepted():
    env = TiltingMotionEnv(2e-6)
    result = primitives(env).move_to([0, 0, 0], target_yaw=0.0).data
    assert "error" not in result
    assert result["final_yaw_error_rad"] == 0.0
    assert result["steps_used"] == 0
    assert not env.actions


class PoseMotionEnv(MotionEnv):
    """Track a fraction of each OSC rotation target per control interval."""

    # Step response from rest for a critically damped Panda axis at 20 Hz.
    _omega_dt = np.sqrt(150.0) / 20.0
    rotation_response = 1 - (1 + _omega_dt) * np.exp(-_omega_dt)

    def __init__(self, rotation=None, **kwargs):
        self.rotation = (
            Rotation.from_euler("x", np.pi) if rotation is None else rotation
        )
        super().__init__(**kwargs)

    def raw_obs(self):
        return {
            "robot0_eef_pos": self.xyz.copy(),
            "robot0_eef_quat": self.rotation.as_quat(),
        }

    def step(self, action):
        target = action[3:6] * 0.5
        delta = Rotation.from_rotvec(target * self.rotation_response)
        self.rotation = delta * self.rotation
        return super().step(action)


@pytest.mark.parametrize(
    "method,arguments,command",
    [
        ("move_to", {}, -1),
        ("move_pose", {}, -1),
        ("move_delta", {}, 0),
        ("move_to", {"gripper": 0}, 0),
        ("move_pose", {"gripper": 1}, 1),
        ("move_delta", {"gripper": -1}, -1),
    ],
)
def test_motion_family_gripper_commands(method, arguments, command):
    env = PoseMotionEnv()
    result = getattr(primitives(env), method)([0.04, 0, 0], **arguments).data
    assert result["reached"]
    assert env.actions
    assert all(action[6] == command for action in env.actions)


@pytest.mark.parametrize("method", ["move_to", "move_pose", "move_delta"])
def test_coarse_steps_reduce_actions_without_relaxing_arrival(method):
    fixed, coarse = PoseMotionEnv(), PoseMotionEnv()
    options = {"step_clip": 0.008, "tol": 0.003, "gripper": "hold"}
    baseline = getattr(primitives(fixed), method)([0.2, 0, 0], **options).data
    accelerated = getattr(primitives(coarse), method)(
        [0.2, 0, 0], coarse_step_clip=0.04, **options
    ).data
    assert baseline["reached"] and accelerated["reached"]
    assert len(coarse.actions) < len(fixed.actions)
    assert np.linalg.norm(coarse.xyz - [0.2, 0, 0]) < 0.003
    assert coarse.actions[0][0] == pytest.approx(0.8)
    assert all(action[6] == 0 for action in coarse.actions)


@pytest.mark.parametrize(
    "target,steps,status",
    [
        ([0, 0, 0], 0, "reached"),
        ([0.1, 0, 0], 0, "not_reached"),
        ([0.02, 0, 0], 1, "reached"),
    ],
)
def test_pose_counts_actual_steps_and_checks_final_action(target, steps, status):
    env = PoseMotionEnv()
    result = primitives(env).move_pose(target, max_steps=steps).data
    assert result["steps_used"] == len(env.actions) == steps
    assert result["move_status"] == status


@pytest.mark.parametrize("sign", [1, -1])
def test_full_quaternion_pose_moves_all_axes_and_accepts_both_signs(sign):
    env = PoseMotionEnv()
    goal = Rotation.from_rotvec([0.6, -0.4, 0.2]) * env.rotation
    result = (
        primitives(env)
        .move_pose(
            [0.04, -0.02, 0.01],
            quaternion_xyzw=(sign * goal.as_quat()).tolist(),
            pitch_step=0.04,
            yaw_step=0.06,
            ori_tol=0.001,
            tol=0.003,
            gripper="hold",
        )
        .data
    )
    assert result["reached"]
    assert (goal * env.rotation.inv()).magnitude() < 0.001
    assert np.linalg.norm(env.xyz - [0.04, -0.02, 0.01]) < 0.003
    assert result["orientation_error_rad"] < 0.001
    commands = np.linalg.norm(np.asarray(env.actions)[:, 3:6], axis=1)
    assert commands[0] == pytest.approx(0.04 / 0.10)
    assert commands.max() == pytest.approx(commands[0])
    assert result["steps_used"] == len(env.actions)


@pytest.mark.parametrize("method", ["move_pose", "move_delta"])
def test_quaternion_motion_applies_gain_after_clipping(method):
    env = PoseMotionEnv()
    vector = [0, 0.2, 0]
    goal = Rotation.from_rotvec(vector) * env.rotation
    arguments = (
        {"quaternion_xyzw": goal.as_quat().tolist()}
        if method == "move_pose"
        else {"rotation_vector_world": vector}
    )
    result = getattr(primitives(env), method)(**arguments).data
    assert result["reached"]
    assert result["steps_used"] == len(env.actions) == 3
    assert (goal * env.rotation.inv()).magnitude() < 0.05
    np.testing.assert_allclose(np.asarray(env.actions)[:, 4], 0.08 / 0.10)


def test_instant_osc_tracking_reports_overshoot_at_budget():
    env = PoseMotionEnv()
    env.rotation_response = 1.0
    result = primitives(env).move_delta(rotation_vector_world=[0, 0.2, 0]).data
    assert not result["reached"]
    assert result["move_status"] == "not_reached"
    assert result["steps_used"] == len(env.actions) == result["max_steps"]
    assert result["orientation_error_rad"] == pytest.approx(0.2)
    np.testing.assert_allclose(np.asarray(env.actions[:2])[:, 4] * 0.5, [0.4, -0.4])


def test_rotation_only_pose_holds_execution_start_position():
    env = PoseMotionEnv()
    env.xyz = np.array([0.1, -0.2, 0.3])
    result = primitives(env).move_pose(target_yaw=0.4, gripper="hold").data
    assert result["reached"]
    assert result["target_xyz"] == pytest.approx([0.1, -0.2, 0.3])
    np.testing.assert_allclose(env.xyz, [0.1, -0.2, 0.3])
    assert abs(result["final_yaw_error_rad"]) < 0.05


def test_native_pitch_controls_the_requested_axis_only():
    env = PoseMotionEnv()
    result = primitives(env).move_pose([0, 0, 0], target_pitch=0.4, ori_tol=0.001).data
    assert result["reached"]
    assert result["final_pitch"] == pytest.approx(0.4, abs=0.001)
    assert "final_yaw_error_rad" not in result
    assert all(action[4] == action[5] == 0 for action in env.actions)


def test_relative_motion_uses_world_axes_and_one_execution_start_target():
    initial = Rotation.from_euler("xyz", [2.3, -0.4, 0.6])
    env = PoseMotionEnv(rotation=initial)
    env.xyz = np.array([0.1, -0.1, 0.2])
    delta = np.array([0.04, -0.02, 0.01])
    vector = [0.25, -0.2, 0.3]
    goal = Rotation.from_rotvec(vector) * initial
    result = (
        primitives(env)
        .move_delta(delta.tolist(), rotation_vector_world=vector, ori_tol=0.001)
        .data
    )
    assert result["name"] == "move_delta" and result["reached"]
    assert result["coordinate_frame"] == "world"
    np.testing.assert_allclose(result["target_xyz"], np.array([0.1, -0.1, 0.2]) + delta)
    np.testing.assert_allclose(env.xyz, result["target_xyz"], atol=0.003)
    assert (goal * env.rotation.inv()).magnitude() < 0.001
    assert all(action[6] == 0 for action in env.actions)


@pytest.mark.parametrize(
    "axis,target,rotation_axis,action_axis",
    [
        ("delta_pitch", "target_pitch", "x", 3),
        ("delta_yaw", "target_yaw", "z", 5),
    ],
)
def test_relative_native_angles_preserve_absolute_pose_commands(
    axis, target, rotation_axis, action_axis
):
    initial = Rotation.from_euler(rotation_axis, 0.2) * Rotation.from_euler("x", np.pi)
    env, reference = PoseMotionEnv(initial), PoseMotionEnv(initial)
    options = {"ori_tol": 0.001}
    result = primitives(env).move_delta(**{axis: 0.3}, **options).data
    expected = (
        primitives(reference)
        .move_pose([0, 0, 0], **{target: 0.5}, gripper="hold", **options)
        .data
    )
    vector_env = PoseMotionEnv(initial)
    vector = Rotation.from_euler(rotation_axis, 0.3).as_rotvec().tolist()
    relative = (
        primitives(vector_env).move_delta(rotation_vector_world=vector, **options).data
    )
    assert result["reached"] and expected["reached"] and relative["reached"]
    assert result[target] == pytest.approx(0.5)
    other = "target_yaw" if target == "target_pitch" else "target_pitch"
    assert other not in result
    np.testing.assert_allclose(env.actions, reference.actions)
    np.testing.assert_allclose(env.actions, vector_env.actions, atol=1e-7)
    assert env.actions[0][action_axis] == pytest.approx(0.8)
    assert result["move_status"] == expected["move_status"]
    assert result["steps_used"] == expected["steps_used"] == len(env.actions)


@pytest.mark.parametrize("terminal", ["terminated", "truncated"])
@pytest.mark.parametrize("already_ended", [False, True])
def test_pose_stops_at_episode_end(terminal, already_ended):
    env = PoseMotionEnv(terminal=terminal)
    setattr(env, terminal, already_ended)
    result = primitives(env).move_pose([0.2, 0, 0]).data
    assert result["move_status"] == "episode_ended"
    assert result[terminal]
    assert result["steps_used"] == len(env.actions) == (0 if already_ended else 1)


@pytest.mark.parametrize(
    "method,arguments",
    [
        ("move_pose", {}),
        ("move_pose", {"xyz": [0.1, 0, 0], "quaternion_xyzw": [0, 0, 0, 2]}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 1], "target_pitch": 0.1}),
        ("move_pose", {"target_yaw": np.nan}),
        ("move_pose", {"xyz": [np.inf, 0, 0]}),
        ("move_delta", {}),
        ("move_delta", {"dxyz": [0.31, 0, 0]}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "step_clip": 0.03}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "tol": 0.03}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "pitch_step": 0.1}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "max_steps": 0}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "gripper": 2}),
        ("move_delta", {"rotation_vector_world": [0, 0, 0.2], "delta_yaw": 0.1}),
        ("move_delta", {"rotation_vector_world": [np.nan, 0, 0]}),
    ],
)
def test_invalid_motion_targets_never_execute_actions(method, arguments):
    env = PoseMotionEnv()
    with pytest.raises(ValueError):
        getattr(primitives(env), method)(**arguments)
    assert not env.actions


@pytest.mark.parametrize(
    "method,arguments",
    [
        ("move_pose", {"xyz": [0.2, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}),
        ("move_delta", {"dxyz": [0.2, 0, 0], "delta_yaw": 0.3}),
    ],
)
def test_motion_cancellation_stops_before_the_next_action(method, arguments):
    env = PoseMotionEnv()

    def cancel():
        if len(env.actions) == 2:
            raise ToolCancelled()

    driver = LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=cancel
    )
    driver.set_obs(env.observation())
    with pytest.raises(ToolCancelled):
        getattr(driver, method)(**arguments)
    assert len(env.actions) == 2
