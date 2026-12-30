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

from argparse import Namespace
from contextlib import closing

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.libero.tools import LiberoPrimitives
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import EvalCase, EvalRuntime
from rpent.evaluation.motion import get_move_to_eval_spec
from rpent.robots import RunConfig, get_robot_spec, get_toolkit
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
        return {"robot0_eef_quat": rotation.as_quat()}

    def step(self, action):
        self.actions.append(action.copy())
        self.xyz += action[:3] * 0.05
        self.yaw += float(action[5]) * 0.1
        self.terminated = self.terminal == "terminated"
        self.truncated = self.terminal == "truncated"
        self.last_obs = self.observation()
        return self.last_obs, 0, self.terminated, self.truncated, {}


def primitives(env, check_cancelled=lambda: None):
    driver = LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=check_cancelled
    )
    driver.set_obs(env.observation())
    return driver


class ReplayEnv(MotionEnv):
    """Supply the camera and robot observations captured by the LIBERO toolkit."""

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    depth = np.ones((16, 16), dtype=np.float32)

    def observation(self):
        states = super().observation()["states"].astype(np.float32)
        return {"states": states, "main_images": self.rgb}

    def raw_obs(self):
        return {
            **super().raw_obs(),
            "robot0_eef_pos": self.xyz,
            "robot0_gripper_qpos": [0, 0],
            "agentview_image": self.rgb,
            "agentview_depth": self.depth,
            "robot0_eye_in_hand_image": self.rgb,
            "robot0_eye_in_hand_depth": self.depth,
        }

    def get_task_language(self):
        return "Move the gripper."

    def get_camera_meta(self, camera_name, height, width):
        return {
            "intrinsic_K": np.eye(3).tolist(),
            "extrinsic_cam2world": np.eye(4).tolist(),
        }

    def render_camera(self, *, camera_name, height, width, depth):
        return self.rgb, self.depth


def test_replay_evaluator_reports_absolute_yaw_error_only_for_yaw_targets(tmp_path):
    robot = get_robot_spec("libero")
    evaluator = get_move_to_eval_spec().create_evaluator(robot, Namespace())

    def evaluate(env, case):
        output = tmp_path / case.case_id
        toolkit = get_toolkit(
            robot.name,
            runtime_kwargs={**robot.replay.toolkit_defaults, "env": env},
            config=RunConfig("replay", output, {}, {}, use_memory=False),
            dashboard_events=NullDashboardEventSink(),
            state_output_dir=output,
        )
        with closing(toolkit):
            return evaluator.evaluate_case(case, EvalRuntime(env=env, toolkit=toolkit))

    env = ReplayEnv()
    env.step(np.array([1, 0, 0, 0, 0, 0, -1]))
    args = {"xyz": [0.05, 0, 0], "target_yaw": -0.8, "max_steps": 1}
    result = evaluate(env, EvalCase("yaw", args))
    np.testing.assert_allclose(env.actions[-1][:3], 0, atol=1e-7)
    assert env.actions[-1][5] < 0
    signed_error = result.details["final_yaw_error_rad"]
    assert signed_error < 0
    assert result.metrics["yaw_error_rad"] == pytest.approx(-signed_error)

    position_only = evaluate(ReplayEnv(), EvalCase("position", {"xyz": [0, 0, 0]}))
    assert position_only.success
    assert "final_yaw_error_rad" not in position_only.details
    assert "yaw_error_rad" not in position_only.metrics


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


@pytest.mark.parametrize("cancel_after", [0, 1])
def test_move_to_checks_cancellation_before_each_step(cancel_after):
    env = MotionEnv()

    def check_cancelled():
        if len(env.actions) == cancel_after:
            raise ToolCancelled("move cancelled")

    driver = primitives(env, check_cancelled=check_cancelled)
    with pytest.raises(ToolCancelled, match="move cancelled"):
        driver.move_to([0.2, 0, 0], max_steps=4)
    assert len(env.actions) == cancel_after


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


@pytest.mark.parametrize("terminal", ["terminated", "truncated"])
def test_gripper_and_pose_stop_at_episode_end(terminal):
    env = PoseMotionEnv(terminal=terminal)
    driver = primitives(env)
    grip = driver.set_gripper(gripper=1, steps=3).data
    assert grip[terminal] and grip["steps_used"] == len(env.actions) == 1
    assert driver.set_gripper().data["steps_used"] == 0
    pose = driver.move_pose([0.2, 0, 0]).data
    assert pose["move_status"] == "episode_ended" and pose["steps_used"] == 0
    assert len(env.actions) == 1


@pytest.mark.parametrize("method", ["move_to", "move_pose", "move_delta"])
def test_coarse_motion_slows_near_target_and_holds_gripper(method):
    env = PoseMotionEnv()
    move = getattr(primitives(env), method)
    result = move(
        [0.06, 0, 0], step_clip=0.006, coarse_step_clip=0.03, tol=0.003, gripper="hold"
    ).data
    assert result["reached"] and env.xyz[0] == pytest.approx(0.06)
    # At 6, 3 and 1.2 cm remaining, expect the coarse, midpoint and fine caps.
    np.testing.assert_allclose(
        np.asarray(env.actions[:3])[:, 0] * 0.05, [0.03, 0.018, 0.006], atol=1e-8
    )
    assert all(action[6] == 0 for action in env.actions)


@pytest.mark.parametrize(
    "x,budget,status",
    [(0, 0, "reached"), (0.1, 1, "not_reached"), (0.02, 1, "reached")],
)
def test_pose_checks_arrival_even_at_the_step_budget(x, budget, status):
    env = MotionEnv()
    result = primitives(env).move_pose([x, 0, 0], max_steps=budget).data
    assert result["move_status"] == status
    assert result["steps_used"] == len(env.actions) == budget


@pytest.mark.parametrize("sign", [1, -1])
def test_quaternion_pose_rotates_in_place_with_bounded_steps(sign):
    env = PoseMotionEnv()
    env.xyz = np.array([0.1, -0.2, 0.3])
    goal = Rotation.from_rotvec([0.6, -0.4, 0.2]) * env.rotation
    result = (
        primitives(env)
        .move_pose(
            quaternion_xyzw=(sign * goal.as_quat()).tolist(),
            pitch_step=0.04,
            yaw_step=0.06,
            ori_tol=0.001,
        )
        .data
    )
    assert result["reached"] and (goal * env.rotation.inv()).magnitude() < 0.001
    assert result["orientation_error_rad"] < 0.001
    assert result["target_xyz"] == pytest.approx([0.1, -0.2, 0.3])
    np.testing.assert_allclose(env.xyz, result["target_xyz"])
    commands = np.linalg.norm(np.asarray(env.actions)[:, 3:6], axis=1)
    assert commands.max() == pytest.approx(0.04 / 0.10)
    assert result["steps_used"] == len(env.actions)


def test_move_delta_resolves_world_targets_from_the_start_pose():
    initial = Rotation.from_euler("xyz", [2.3, -0.4, 0.6])
    env = PoseMotionEnv(initial)
    env.xyz = np.array([0.1, -0.1, 0.2])
    vector = [0.25, -0.2, 0.3]
    result = (
        primitives(env)
        .move_delta([0.04, -0.02, 0.01], rotation_vector_world=vector, ori_tol=0.001)
        .data
    )
    assert result["reached"] and result["coordinate_frame"] == "world"
    assert result["target_xyz"] == pytest.approx([0.14, -0.12, 0.21])
    np.testing.assert_allclose(env.xyz, result["target_xyz"], atol=0.003)
    goal = Rotation.from_rotvec(vector) * initial
    assert (goal * env.rotation.inv()).magnitude() < 0.001
    assert all(action[6] == 0 for action in env.actions)


@pytest.mark.parametrize(
    "axis,rotation_axis,command",
    [("pitch", "x", [0.8, 0, 0]), ("yaw", "z", [0, 0, 0.8])],
)
def test_move_delta_rotates_only_the_requested_axis(axis, rotation_axis, command):
    initial = Rotation.from_euler(rotation_axis, 0.2) * Rotation.from_euler("x", np.pi)
    env = PoseMotionEnv(initial)
    result = primitives(env).move_delta(**{f"delta_{axis}": 0.3}, ori_tol=0.001).data
    assert result["reached"] and result[f"target_{axis}"] == pytest.approx(0.5)
    assert result[f"final_{axis}"] == pytest.approx(0.5, abs=0.001)
    np.testing.assert_allclose(env.actions[0][3:6], command)


@pytest.mark.parametrize(
    "method,arguments",
    [
        ("move_pose", {}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 2]}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 1], "target_pitch": 0.1}),
        ("move_pose", {"xyz": [np.inf, 0, 0]}),
        ("move_delta", {}),
        ("move_delta", {"dxyz": [0.31, 0, 0]}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "step_clip": 0.03}),
        ("move_delta", {"dxyz": [0.02, 0, 0], "tol": 0.03}),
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


def test_move_delta_checks_cancellation_between_pose_steps():
    env = PoseMotionEnv()

    def cancel():
        if env.actions:
            raise ToolCancelled()

    with pytest.raises(ToolCancelled):
        primitives(env, cancel).move_delta([0.2, 0, 0], delta_yaw=0.3)
    assert len(env.actions) == 1
