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

"""Numerical RoboTwin motion contracts without a planner, model or simulator."""

import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robots.robotwin import robot_spec
from robots.robotwin.primitives import RoboTwinPrimitives
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.toolkit import ToolCancelled


class MotionEnv:
    """Record native commands and return independently specified TCP feedback."""

    def __init__(self):
        self.terminated = self.truncated = False
        self.actions = []
        self.plans = []
        self.path = np.linspace(np.zeros(6), np.ones(6), 4)
        self.feedback = None
        self.timeout_after = None
        self.server_meta = {"task_name": "motion"}
        self.state = {
            "arm_qpos_real12": np.repeat([0.1, 0.2], 6),
            "qpos_target14": np.full(14, 0.7),
        }
        for arm in ("left", "right"):
            self.state[f"{arm}_gripper"] = 0.4
            self.state[f"{arm}_tcp_pose"] = [0.2, 0.3, 0.5, 1, 0, 0, 0]
            self.state[f"{arm}_eef_pose"] = [0.3, 0.3, 0.5, 1, 0, 0, 0]
        self.status = {"take_action_cnt": 0, "step_lim": 100, "eval_success": False}
        self.last_reset_info = self.last_info = {
            "robot_state": self.state,
            "episode_status": self.status,
        }

    def plan_arm_path(self, arm, target):
        self.plans.append((arm, target))
        if self.path is None:
            return {"status": "Fail"}
        start = 0.1 if arm == "left" else 0.2
        return {"status": "Success", "position": self.path + start}

    def step(self, action, *, action_type):
        assert action_type == "qpos"
        if len(self.actions) == self.timeout_after:
            raise TimeoutError("native step timed out")
        self.actions.append(action)
        self.status["take_action_cnt"] += 1
        self.truncated = self.status["take_action_cnt"] >= self.status["step_lim"]
        self.state["qpos_target14"] = action.copy()
        for arm, i in (("left", 6), ("right", 13)):
            self.state[f"{arm}_gripper"] = action[i]
        if self.plans:
            arm, target = self.plans[-1]
            self.state[f"{arm}_eef_pose"] = target
            if self.feedback is not None:
                self.state[f"{arm}_tcp_pose"] = self.feedback
        info = {**self.last_info, "executed_actions": 1}
        return {}, 0.0, self.terminated, self.truncated, info

    def get_task_language(self):
        return "Move one arm"

    def render_camera(self, name, *, depth):
        return np.zeros((2, 2, 3), np.uint8), np.ones((2, 2))

    def get_camera_meta(self, name):
        return {
            "intrinsic_K": np.eye(3),
            "cam2world_gl": np.eye(4),
            "height": 2,
            "width": 2,
        }


@pytest.fixture
def motion():
    return RoboTwinPrimitives(env=MotionEnv(), seed=7, check_cancelled=lambda: None)


@pytest.mark.parametrize(
    "args, target, count",
    [
        ({"val": 0}, 0.0, 10),
        ({"val": 1, "steps": 2}, 1.0, 2),
        ({"gripper": 0}, 0.4, 5),
        ({"gripper": 1}, 0.0, 5),
        ({"gripper": -1}, 1.0, 5),
        ({"gripper": 0.6, "steps": 3}, 0.2, 3),
        ({"gripper": -0.6}, 0.8, 5),
    ],
)
def test_gripper_interpolates_from_current_target(motion, args, target, count):
    result = motion.set_gripper(arm="left", **args).data
    assert result["completed"] and result["executed_steps"] == count
    assert result["gripper_val"] == pytest.approx(target)
    actions = np.array(motion.env.actions)
    np.testing.assert_allclose(actions[:, 6], np.linspace(0.4, target, count + 1)[1:])
    np.testing.assert_allclose(actions[:, 7:], 0.7)
    assert not motion.env.plans


def test_signed_gripper_and_release_default_to_different_step_counts(motion):
    assert motion.set_gripper(gripper=1).data["executed_steps"] == 5
    assert motion.env.actions[-1][13] == 0
    assert motion.release(arm="right").data["executed_steps"] == 10
    assert motion.env.actions[-1][13] == 1
    assert motion.native_actions == 15


@pytest.mark.parametrize("arm, offset", [("left", 0), ("right", 7)])
@pytest.mark.parametrize("max_steps, count", [(1, 1), (3, 3), (120, 25)])
def test_move_delta_uses_measured_start_and_world_rotation(
    motion, arm, offset, max_steps, count
):
    env = motion.env
    env.path = np.linspace(np.zeros(6), np.ones(6), 30)
    # A world Z quarter-turn after a TCP X quarter-turn gives wxyz [1/2]*4.
    half = np.sqrt(0.5)
    env.state[f"{arm}_tcp_pose"] = [0.2, 0.3, 0.5, half, half, 0, 0]
    env.feedback = [0.21, 0.28, 0.53, 0.5, 0.5, 0.5, 0.5]
    result = motion.move_delta(
        arm=arm,
        dxyz=[0.01, -0.02, 0.03],
        rotation_vector_world=[0, 0, np.pi / 2],
        gripper=0.6,
        max_steps=max_steps,
    ).data
    assert env.plans[0][0] == arm
    # Wrist and TCP have different start orientations and an off-axis offset.
    np.testing.assert_allclose(env.plans[0][1], [0.21, 0.38, 0.53, half, 0, 0, half])
    assert result["completed"] and result["reached"]
    assert result["executed_steps"] == motion.native_actions == count
    assert result["final_dist_m"] == pytest.approx(0)
    assert result["orientation_error_rad"] == pytest.approx(0)
    np.testing.assert_allclose(result["final_tcp_xyz"], env.feedback[:3])
    actions = np.array(env.actions)
    np.testing.assert_allclose(
        actions[-1, offset : offset + 6], 1.1 if arm == "left" else 1.2
    )
    np.testing.assert_allclose(actions[:, offset + 6], 0.2)
    np.testing.assert_allclose(actions[:, 7 - offset : 14 - offset], 0.7)


def test_rotate_about_tcp_preserves_grip_and_checks_orientation(motion):
    result = motion.move_delta(
        rotation_vector_world=[0, 0, np.pi / 2], ori_tol=0.01
    ).data
    arm, target = motion.env.plans[0]
    assert arm == "right"
    np.testing.assert_allclose(target[:3], [0.2, 0.4, 0.5])
    assert result["completed"] and not result["reached"]
    assert result["orientation_error_rad"] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(np.array(motion.env.actions)[:, 13], 0.4)


@pytest.mark.parametrize(
    "path, status, reason",
    [
        (None, "Fail", "plan_failed"),
        (np.empty((0, 6)), "invalid_path", "plan_failed"),
        (np.zeros((3, 5)), "invalid_path", "plan_failed"),
        (np.full((2, 6), np.nan), "invalid_path", "plan_failed"),
        (
            np.vstack([np.full(6, 0.002), np.zeros(6)]),
            "invalid_start",
            "plan_start_mismatch",
        ),
    ],
)
def test_move_delta_rejects_plan_before_downsampling(motion, path, status, reason):
    motion.env.path = path
    result = motion.move_delta(dxyz=[0.01, 0, 0], max_steps=1).data
    assert result["plan_status"] == status and result["stop_reason"] == reason
    assert not result["completed"] and not result["reached"]
    assert result["executed_steps"] == motion.native_actions == 0
    if status == "invalid_start":
        assert result["start_error_rad"] == pytest.approx(0.002)
    assert not motion.env.actions


def test_translation_checks_tcp_distance_even_with_zero_rotation(motion):
    result = motion.move_delta(dxyz=[0.005, 0, 0], rotation_vector_world=[0, 0, 0]).data
    assert result["completed"] and not result["reached"]
    assert result["final_dist_m"] == pytest.approx(0.005)
    assert result["orientation_error_rad"] == pytest.approx(0)
    assert motion.move_delta(dxyz=[0.005, 0, 0], tol=0.006).data["reached"]


def test_invalid_measurement_does_not_reach_planner(motion):
    motion.env.state["arm_qpos_real12"][6] = np.nan
    with pytest.raises(ValueError, match="finite right arm joints"):
        motion.move_delta(dxyz=[0, 0, 0.01])
    assert not motion.env.plans and not motion.env.actions


def test_move_delta_retains_receipt_on_truncation_and_bad_feedback(motion):
    motion.env.status["step_lim"] = 2
    motion.env.feedback = [np.nan, 0, 0, 1, 0, 0, 0]
    result = motion.move_delta(dxyz=[0.01, 0, 0]).data
    assert result["executed_steps"] == motion.native_actions == 2
    assert result["requested_steps"] == 4
    assert not result["completed"] and not result["reached"]
    assert result["stop_reason"] == "budget_exhausted"
    assert result["feedback_error"]


@pytest.mark.parametrize("error", [ToolCancelled, TimeoutError])
def test_move_delta_interruption_counts_only_confirmed_steps(error):
    env = MotionEnv()
    if error is TimeoutError:
        env.timeout_after = 2

    def cancel():
        if error is ToolCancelled and len(env.actions) == 2:
            raise ToolCancelled("stop")

    primitive = RoboTwinPrimitives(env=env, seed=7, check_cancelled=cancel)
    with pytest.raises(error):
        primitive.move_delta(dxyz=[0, 0, 0.01])
    assert primitive.native_actions == len(env.actions) == 2


@pytest.fixture
def robot(tmp_path):
    parser = ArgumentParser()
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task-name", "motion", "--seed", "7", "--default-arm", "left"]
    )
    args.no_am, args.output_dir, args.memory_dir = True, tmp_path, None
    config = replace(spec.parse_config(args), use_memory=False)
    assert "move_delta" in spec.resolve_dashboard(args)["primitives"]
    env = MotionEnv()
    toolkit = robot_spec.get_toolkit(
        runtime_kwargs={"env": env, "seed": 7},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        state_output_dir=tmp_path,
    )
    try:
        yield toolkit, env
    finally:
        toolkit.close()


def test_toolkit_records_resolved_arm_and_excludes_failed_plans(robot):
    toolkit, env = robot
    opened = toolkit.execute_tool("set_gripper", {"gripper": -1, "steps": 2})
    assert opened.data["log"]["result"]["completed"]
    assert env.actions[-1][6] == 1
    env.feedback = [0.2, 0.3, 0.51, 1, 0, 0, 0]
    delta = {"dxyz": [0, 0, 0.01], "gripper": 0}
    result = toolkit.execute_tool("move_delta", delta)
    assert result.data["log"]["result"]["reached"]
    assert env.plans[0][0] == "left"
    np.testing.assert_allclose(env.plans[0][1], [0.3, 0.3, 0.51, 1, 0, 0, 0])
    assert env.actions[-1][6] == 1
    env.path = None
    failed = toolkit.execute_tool("move_delta", delta)
    assert not failed.data["log"]["result"]["completed"]
    recipe = Path(toolkit.write_recipe("motion")).read_text().splitlines()
    assert [json.loads(line) for line in recipe] == [
        {"action": "set_gripper", "arm": "left", "gripper": -1, "steps": 2},
        {"action": "move_delta", "arm": "left", **delta},
    ]


@pytest.mark.parametrize(
    "tool, args",
    [
        ("set_gripper", {}),
        ("set_gripper", {"val": 0}),
        ("set_gripper", {"arm": "left", "val": 0, "gripper": 0}),
        ("move_delta", {"ori_tol": 0.01}),
    ],
)
def test_toolkit_preserves_rejected_commands(robot, tmp_path, tool, args):
    toolkit, env = robot
    result = toolkit.execute_tool(tool, args)
    assert result.is_error and not result.execution_uncertain
    assert not env.actions and not env.plans
    command = {"action": tool, **args}
    assert result.data["log"]["command"] == command
    manifest = json.loads((tmp_path / "states.json").read_text())
    assert manifest["steps"][-1]["command"] == command


@pytest.mark.parametrize(
    "tool, args",
    [
        ("set_gripper", {"gripper": 1.1}),
        ("set_gripper", {"gripper": 1, "steps": 0}),
        ("move_delta", {"target": "red cup"}),
        ("move_delta", {"dxyz": [1, 2]}),
        ("move_delta", {"rotation_vector_world": [0, np.inf, 0]}),
        ("move_delta", {"gripper": -2}),
        ("move_delta", {"max_steps": 0}),
        ("move_delta", {"tol": 0}),
    ],
)
def test_toolkit_rejects_bad_commands_without_motion(robot, tool, args):
    toolkit, env = robot
    result = toolkit.execute_tool(tool, args)
    assert result.is_error and not result.execution_uncertain
    assert not env.actions and not env.plans
