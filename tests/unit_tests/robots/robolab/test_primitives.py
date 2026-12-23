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

"""Numeric pose controls, feedback, historical records and mixed execution."""

from contextlib import closing

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robolab.robot_spec import get_robot_spec
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.tools.toolkit import current_tool_operation
from tests.unit_tests.rpent.planner.stateless.conftest import unsandboxed_worker_command


def test_pose_round_trip_uses_one_record_per_tool(toolkit, plant):
    start = toolkit.execute_tool("view_env_state", {}).data
    xyz = start["state"]["robot"]["eef_position_world_m"]
    moved = toolkit.execute_tool("move_delta", {"dxyz": [0.02, 0, 0]})
    feedback = moved.data["tool_result"]
    assert feedback["ok"] and feedback["stop_reason"] == "reached"
    assert feedback["steps_used"] == len(plant.actions) == 3
    assert moved.data["step"] == 1
    assert moved.data["state"]["state_id"] == feedback["state_id"]
    assert moved.data["state"]["robot_state"][0] == pytest.approx(0.02)
    assert toolkit.state.get(1).result["steps_used"] == 3
    assert len(moved.images) == 2 and plant.renders == 4
    assert "obs" not in feedback
    returned = toolkit.execute_tool(
        "move_pose", {"xyz": xyz, "tol": 0.003, "gripper": "hold"}
    )
    assert returned.data["tool_result"]["steps_used"] > 0
    assert returned.data["tool_result"]["final_dist_m"] <= 0.003
    assert returned.data["state"]["robot"]["eef_quaternion_xyzw"] == [0, 1, 0, 0]
    assert returned.data["step"] == 2
    assert returned.data["state"]["success"] is None
    calls = len(plant.calls)
    for step, x in [(0, 0.0), (1, 0.02), (2, 0.0)]:
        record = toolkit.execute_tool("view_env_state", {"step": step})
        assert record.data["state"]["robot_state"][0] == pytest.approx(x)
    assert len(plant.calls) == calls


def test_world_axis_rotation_and_partial_goals(toolkit, plant):
    delta = [0.1, 0.2, 0.0]
    goal = Rotation.from_rotvec(delta) * Rotation.from_quat(plant.joints[3:])
    moved = toolkit.execute_tool(
        "move_delta", {"rotation_vector_world": delta, "ori_tol": 1e-4}
    )
    assert moved.data["tool_result"]["ok"]
    np.testing.assert_allclose(plant.joints[:3], [0, 0, 0.3])
    np.testing.assert_allclose(plant.joints[3:], goal.as_quat(), atol=1e-8)
    pose = toolkit.execute_tool(
        "move_pose", {"quaternion_xyzw": [0, 1, 0, 0], "ori_tol": 1e-4}
    )
    assert pose.data["tool_result"]["final_orientation_error_rad"] < 1e-4
    assert plant.joints[:3] == [0, 0, 0.3]
    both = toolkit.execute_tool(
        "move_pose", {"xyz": [0, 0, 0.4], "quaternion_xyzw": goal.as_quat().tolist()}
    )
    assert both.data["tool_result"]["ok"]
    assert abs(plant.joints[2] - 0.4) <= 0.012


@pytest.mark.parametrize(
    "args",
    [
        {"xyz": [0.0, 1.0]},
        {"xyz": [0, 0, float("inf")]},
        {"target": "banana"},
        {"quaternion_xyzw": [0, 0, 0, 0]},
        {"quaternion_xyzw": [0, 0, 1, 1]},
        {"tol": 0},
        {"max_steps": 1001},
        {"gripper": 2},
        {"step_clip": -1},
    ],
)
def test_invalid_schema_never_runs_handler(toolkit, plant, args):
    assert toolkit.execute_tool("move_pose", args).is_error
    assert not plant.actions and "env.solve_ik" not in plant.calls
    assert toolkit.state.latest_record().step_idx == 0


def test_unknown_hold_and_empty_pose_do_not_write(plant, make_toolkit):
    plant.grip = None
    kit = make_toolkit()
    for args in ({}, {"xyz": [0, 0, 0.31]}):
        result = kit.execute_tool("move_pose", args)
        assert result.is_error and not result.execution_uncertain
    assert "env.solve_ik" not in plant.calls
    for grip, target in [(1.0, 1), ("hold", 1), (0, 1), (-0.5, 0)]:
        result = kit.execute_tool("move_delta", {"gripper": grip, "dxyz": [0, 0, 0.01]})
        assert result.data["tool_result"]["ok"]
        assert plant.actions[-1][-1] == target


def test_budget_no_progress_and_limit_feedback(toolkit, plant):
    def move(**kwargs):
        return toolkit.execute_tool("move_delta", kwargs).data["tool_result"]

    assert move()["steps_used"] == 0
    assert move(dxyz=[0.01, 0, 0], max_steps=1)["ok"]
    partial = move(dxyz=[0.03, 0, 0], max_steps=1)
    assert partial["stop_reason"] == "budget_exhausted" and partial["steps_used"] == 1
    plant.reject_ik = True
    rejected = move(dxyz=[0.04, 0, 0])
    assert (
        rejected["stop_reason"] == "ik_joint_limit" and not rejected["motion_attempted"]
    )
    plant.reject_ik = False
    plant.stalled = True
    stalled = move(dxyz=[0.14, 0, 0.09], gripper=1)
    assert stalled["stop_reason"] == "no_progress" and stalled["steps_used"] == 15
    assert plant.actions[-15][0] == plant.actions[-16][0]
    assert plant.actions[-15][2] > plant.actions[-16][2]


def test_interleave_pose_policy_and_direct_actions(plant, make_toolkit):
    class Policy:
        def predict(self, obs):
            np.testing.assert_allclose(obs["states"][:7], plant.joints)
            assert obs["main_images"][0, 0, 0] == len(plant.actions)
            assert "_rpent_droid_motion" not in obs
            return [[0.04, 0, 0.3, 0, 1, 0, 0, 0]]

    kit = make_toolkit(Policy())
    assert not kit.execute_tool("move_delta", {"dxyz": [0.02, 0, 0]}).is_error
    closed = kit.execute_tool("set_gripper", {"gripper": 1})
    assert closed.data["tool_result"]["settled"]
    assert not kit.execute_tool("pi05_act", {"steps": 1}).is_error
    assert kit.state.get().state["robot"]["eef_position_world_m"][0] == pytest.approx(
        0.04
    )
    direct = kit.execute_tool(
        "execute_action", {"values": [0.05, 0, 0.3, 0, 1, 0, 0, 1]}
    )
    assert direct.data["state"]["gripper_target_native"] == 1
    held = kit.execute_tool("set_gripper", {"gripper": 0, "steps": 1})
    assert held.data["tool_result"]["gripper_target_native"] == 1
    assert plant.actions[-1][0] == pytest.approx(0.05)
    end = kit.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]})
    assert end.data["tool_result"]["final_eef_pos"][0] == pytest.approx(0.06, abs=0.003)
    assert end.data["state"]["control_steps"] == len(plant.actions)


@pytest.mark.parametrize("success", [True, False])
def test_terminal_step_keeps_native_outcome(toolkit, plant, success):
    plant.finish_at, plant.success = 1, success
    result = toolkit.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]})
    assert result.data["tool_result"]["stop_reason"] == "episode_ended"
    assert result.data["terminated"] is success
    assert result.data["truncated"] is not success
    assert toolkit.solved() is success
    assert toolkit.evaluation_metrics(success=None) == {"success": success}
    assert (
        toolkit.execute_tool("move_pose", {"xyz": [0, 0, 0.3]}).data["tool_result"][
            "steps_used"
        ]
        == 0
    )
    assert len(plant.actions) == 1


@pytest.mark.parametrize(
    ("tool", "args", "x"),
    [("move_delta", {"dxyz": [0.02, 0, 0]}, 0.008), ("set_gripper", {"gripper": 1}, 0)],
)
def test_cancel_after_one_ack_preserves_record(
    toolkit, plant, monkeypatch, tool, args, x
):
    step = plant.step

    def cancel(action):
        result = step(action)
        current_tool_operation().cancel_event.set()
        return result

    monkeypatch.setattr(plant, "step", cancel)
    result = toolkit.execute_tool(tool, args)
    assert result.data["interrupted"]
    assert result.data["code"] == "tool_cancelled" and not result.execution_uncertain
    assert result.data["steps_used"] == result.data["state"]["control_steps"] == 1
    assert result.data["state"]["robot_state"][0] == pytest.approx(x)
    assert len(plant.actions) == 1


@pytest.mark.parametrize("supported", [True, False])
def test_motion_visibility_matches_endpoint(plant, make_toolkit, supported):
    import argparse

    plant.supports_droid_motion = supported
    kit = make_toolkit()
    spec = get_robot_spec()
    args = argparse.Namespace(policy_backend="none")
    variables = spec.prepare_prompt_vars(args, None, {"env": kit.env})
    variables["policy_backend"] = "none"
    controls = spec.resolve_dashboard(args)["primitives"]
    code_prompt = spec.prompts.render(
        "system", variables={**variables, "policy_mode": "code", "code_policy_api": ""}
    )
    for name in ("move_pose", "move_delta", "set_gripper"):
        assert name in controls
        assert (kit.get_tool(name) is not None) == supported
        assert (name in spec.prompts.render("system", variables=variables)) == supported
        assert (f"robo.{name}" in code_prompt) == supported
    assert kit.get_tool("pi05_act") is None
    assert kit.get_tool("execute_action") is not None
    assert ("robot" in kit.state.get().state) == supported
    assert ("env.motion_state" in plant.calls) == supported
    assert "env.solve_ik" not in plant.calls


@pytest.mark.parametrize("policy", [CodePolicyTools, StatelessCodePolicyTools])
@pytest.mark.parametrize(
    ("action", "steps"),
    [("robo.move_delta(dxyz=[0.02, 0, 0])", 3), ("robo.set_gripper(gripper=1)", 6)],
)
def test_motion_in_python_counts_as_one_call(
    toolkit, tmp_path, monkeypatch, policy, action, steps
):
    monkeypatch.setattr(
        "rpent.code_policy.runtime.worker_command", unsandboxed_worker_command
    )
    with closing(policy(toolkit, output_dir=tmp_path, max_calls=1)) as code:
        names = {tool.name for tool in code.robot_tools()}
        assert {"move_delta", "move_pose", "set_gripper"} <= names
        assert "ground" not in names
        result = code.execute_tool("python", {"code": action})
        assert result.data["primitive_call_count"] == 1
        assert result.data["last_tool_result"]["tool_result"]["steps_used"] == steps
        assert len(toolkit.state.records()) == 2
