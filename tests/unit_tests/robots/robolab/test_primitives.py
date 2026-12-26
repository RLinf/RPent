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

"""DROID controls exercised through the registered toolkit."""

import argparse

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.models.openpi.client import Pi05VLAClient
from robots.robolab.robot_spec import get_robot_spec
from rpent.tools.toolkit import current_tool_operation


def test_pose_and_gripper_share_one_record_per_command(plant, make_toolkit):
    plant.finger_angles = [0.0] * 3 + [0.15] * 3 + [0.30]
    kit = make_toolkit()
    xyz = kit.state.get().state["robot"]["eef_position_world_m"]
    moved = kit.execute_tool("move_delta", {"dxyz": [0.016, 0, 0]})
    closed = kit.execute_tool("set_gripper", {"gripper": 1})
    returned = kit.execute_tool(
        "move_pose", {"xyz": xyz, "tol": 0.003, "gripper": "hold"}
    )

    steps = 0
    for index, reply in enumerate((moved, closed, returned), start=1):
        state, result = reply.data["state"], reply.data["tool_result"]
        steps += result["steps_used"]
        assert result["ok"] and state["control_steps"] == steps
        assert state["state_id"] == result["state_id"]
        assert reply.data["step"] == index and len(reply.images) == 2
        record = kit.execute_tool("view_env_state", {"step": index})
        assert record.data["state"] == state
    assert moved.data["state"]["robot_state"][0] == pytest.approx(0.016)
    assert closed.data["tool_result"]["steps_used"] == 7
    assert closed.data["state"]["robot"]["gripper_joint_positions_rad"] == [0.3]
    assert returned.data["tool_result"]["final_dist_m"] <= 0.003
    assert plant.joints[3:] == [0, 1, 0, 0] and plant.actions[-1][-1] == 1


def test_world_axis_rotation_preserves_position(toolkit, plant):
    delta = [0.1, 0.2, 0.0]
    goal = Rotation.from_rotvec(delta) * Rotation.from_quat(plant.joints[3:])
    toolkit.execute_tool(
        "move_delta", {"rotation_vector_world": delta, "ori_tol": 1e-4}
    )
    np.testing.assert_allclose(plant.joints[3:], goal.as_quat(), atol=1e-8)
    pose = toolkit.execute_tool(
        "move_pose", {"quaternion_xyzw": [0, 1, 0, 0], "ori_tol": 1e-4}
    )
    assert pose.data["tool_result"]["final_orientation_error_rad"] < 1e-4
    assert plant.joints[:3] == [0, 0, 0.3]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("move_pose", {}),
        ("move_pose", {"target": "banana"}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 1, 1]}),
        ("move_delta", {}),
        ("move_delta", {"gripper": 1}),
        ("move_delta", {"dxyz": [0, 1]}),
        ("set_gripper", {"gripper": "hold"}),
        ("set_gripper", {"gripper": 2}),
        ("set_gripper", {"gripper": 1, "steps": 0}),
    ],
)
def test_invalid_commands_never_move(toolkit, plant, tool, args):
    assert toolkit.execute_tool(tool, args).is_error
    assert not plant.actions and "env.solve_ik" not in plant.calls
    if tool == "move_delta":
        assert toolkit.tool_calls_used == 0
        assert len(toolkit.state.records()) == 1


def test_unknown_gripper_target_requires_direction(plant, make_toolkit):
    plant.grip = None
    kit = make_toolkit()
    for tool, args in [
        ("move_pose", {"xyz": [0, 0, 0.4]}),
        ("set_gripper", {"gripper": 0}),
    ]:
        error = kit.execute_tool(tool, args)
        assert error.data["error"]["code"] == "unknown_gripper_target"
    assert not plant.actions
    assert kit.execute_tool("set_gripper", {"gripper": 1}).data["tool_result"]["ok"]


def test_pose_stops_on_budget_joint_limit_or_stall(toolkit, plant):
    def move(**args):
        return toolkit.execute_tool("move_delta", args).data["tool_result"]

    partial = move(dxyz=[0.10, 0, 0], max_steps=1)
    assert partial["stop_reason"] == "budget_exhausted" and partial["steps_used"] == 1
    assert 0 < partial["final_dist_m"] < 0.10
    plant.reject_ik = True
    rejected = move(dxyz=[0.04, 0, 0])
    assert (
        rejected["stop_reason"] == "ik_joint_limit" and not rejected["motion_attempted"]
    )
    plant.reject_ik = False
    plant.stalled = True
    stalled = move(dxyz=[0.14, 0, 0.09], gripper=1)
    assert stalled["stop_reason"] == "no_progress"
    # Lift before moving horizontally while carrying.
    assert plant.actions[1][0] == plant.actions[0][0]
    assert plant.actions[1][2] > plant.actions[0][2]


def test_pose_policy_and_direct_actions_use_latest_observation(plant, make_toolkit):
    class Policy:
        def predict(self, obs):
            np.testing.assert_allclose(obs["states"][:7], plant.joints)
            assert obs["main_images"][0, 0, 0] == len(plant.actions)
            assert "_rpent_droid_motion" not in obs
            return [[0.04, 0, 0.3, 0, 1, 0, 0, 0]]

    kit = make_toolkit(Policy())
    moved = kit.execute_tool("move_delta", {"dxyz": [0.02, 0, 0]})
    assert moved.data["tool_result"]["ok"]
    predicted = kit.execute_tool("pi05_act", {"steps": 1})
    assert predicted.data["state"]["robot"]["eef_position_world_m"][0] == pytest.approx(
        0.04
    )
    kit.execute_tool("execute_action", {"values": [0.05, 0, 0.3, 0, 1, 0, 0, 1]})
    end = kit.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]})
    assert end.data["tool_result"]["final_eef_pos"][0] == pytest.approx(0.06, abs=0.003)
    assert plant.actions[-1][-1] == 1


@pytest.mark.parametrize("success", [True, False])
def test_terminal_close_preserves_outcome_and_blocks_motion(
    plant, make_toolkit, success
):
    plant.finger_angles = [0.0]
    plant.finish_at, plant.success = 4, success
    kit = make_toolkit()
    result = kit.execute_tool("set_gripper", {"gripper": 1})
    assert result.data["tool_result"]["stop_reason"] == "episode_ended"
    assert result.data["terminated"] is success
    assert result.data["truncated"] is not success
    assert kit.solved() is success
    after = kit.execute_tool("move_pose", {"xyz": [0, 0, 0.4]})
    assert after.data["tool_result"]["steps_used"] == 0
    assert len(plant.actions) == 4 and "env.solve_ik" not in plant.calls


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("move_delta", {"dxyz": [0.02, 0, 0]}),
        ("set_gripper", {"gripper": 1}),
    ],
)
def test_cancel_keeps_only_confirmed_steps(toolkit, plant, tool, args):
    def cancel(_):
        current_tool_operation().cancel_event.set()

    plant.after_rpc["env.apply_joint_target"] = cancel
    result = toolkit.execute_tool(tool, args)
    assert result.data["code"] == "tool_cancelled" and not result.execution_uncertain
    assert result.data["steps_used"] == result.data["state"]["control_steps"] == 1
    assert len(plant.actions) == 1


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("backend", ["none", "pi05"])
def test_motion_visibility_matches_endpoint(plant, make_toolkit, supported, backend):
    plant.supports_droid_motion = supported
    model = Pi05VLAClient(object(), embodiment="robolab") if backend == "pi05" else None
    kit = make_toolkit(model)
    spec = get_robot_spec()
    args = argparse.Namespace(policy_backend=backend)
    variables = spec.prepare_prompt_vars(args, None, {"env": kit.env})
    variables["policy_backend"] = backend
    controls = spec.resolve_dashboard(args)["primitives"]
    prompt = spec.prompts.render("system", variables=variables)
    code = spec.prompts.render(
        "system", variables={**variables, "policy_mode": "code", "code_policy_api": ""}
    )
    assert "execute_action" in prompt and "robo.execute_action" in code
    assert (kit.get_tool("pi05_act") is not None) == (backend == "pi05")
    assert ("pi05_act" in prompt) == ("robo.pi05_act" in code) == (backend == "pi05")
    for name in ("move_pose", "move_delta", "set_gripper"):
        assert name in controls
        assert (kit.get_tool(name) is not None) == supported
        assert (name in prompt) == (f"robo.{name}" in code) == supported
    assert ("env.motion_state" in plant.calls) == supported
