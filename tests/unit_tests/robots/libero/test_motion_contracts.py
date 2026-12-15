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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.move_to.eval_spec import get_eval_spec
from robots.libero.tools import LiberoPrimitives
from rpent.evaluation import EvalCase, EvalRuntime
from rpent.robots import get_robot_spec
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


def primitives(env, *, check_cancelled=lambda: None):
    driver = LiberoPrimitives(
        env=env, model=None, sam3_client=None, check_cancelled=check_cancelled
    )
    driver.set_obs(env.observation())
    return driver


def test_replay_move_to_starts_from_latest_observation():
    env = MotionEnv()
    env.step(np.array([1, 0, 0, 0, 0, 0, -1]))
    binding = get_robot_spec("libero").replay.tools["move_to"]
    assert binding.observation_xyz_path == ("states",)
    np.testing.assert_allclose(binding.read_xyz(env, None), [0.05, 0, 0])
    move_to = binding.bind(EvalRuntime(env=env))
    receipt = move_to(xyz=[0.05, 0, 0], target_yaw=0.1, max_steps=1)
    assert receipt.data["reached"] and receipt.data["steps_used"] == 1
    np.testing.assert_allclose(env.actions[-1][:3], 0, atol=1e-7)
    assert env.actions[-1][5] > 0


def test_replay_evaluator_reports_absolute_yaw_error_only_for_yaw_targets():
    evaluator = get_eval_spec().create_evaluator(get_robot_spec("libero"), Namespace())
    args = {"xyz": [0, 0, 0], "target_yaw": -0.8, "max_steps": 1}
    result = evaluator.evaluate_case(
        EvalCase("yaw", args), EvalRuntime(env=MotionEnv())
    )
    signed_error = result.details["final_yaw_error_rad"]
    assert signed_error < 0
    assert result.metrics["yaw_error_rad"] == pytest.approx(-signed_error)

    position_only = evaluator.evaluate_case(
        EvalCase("position", {"xyz": [0, 0, 0]}), EvalRuntime(env=MotionEnv())
    )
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
