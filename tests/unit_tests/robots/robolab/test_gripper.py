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

"""Independent DROID gripper commands through the registered Toolkit."""

import numpy as np
import pytest


def test_gripper_schema_keeps_pose_defaults(toolkit):
    schema = toolkit.get_tool("set_gripper").input_schema
    assert schema["required"] == ["gripper"]
    assert schema["properties"]["gripper"]["type"] == "number"
    assert schema["properties"]["steps"]["default"] == 25
    for name in ("move_pose", "move_delta"):
        fields = toolkit.get_tool(name).input_schema["properties"]
        assert fields["max_steps"]["default"] == 120
        assert fields["gripper"]["default"] == 0


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"gripper": "hold"},
        {"gripper": True},
        {"gripper": float("nan")},
        {"gripper": -1.01},
        {"gripper": 2},
        {"gripper": 1, "steps": 1.5},
        {"gripper": 1, "steps": 0},
        {"gripper": 1, "steps": 1001},
        {"gripper": 1, "arm": "left"},
    ],
)
def test_invalid_gripper_never_runs_handler(toolkit, plant, args):
    assert toolkit.execute_tool("set_gripper", args).is_error
    assert not plant.actions and toolkit.state.latest_record().step_idx == 0


@pytest.mark.parametrize(
    ("command", "angle", "target"), [(-0.5, 0.0, 0), (0.5, 0.3, 1)]
)
def test_gripper_holds_initial_joints_and_settles(
    plant, make_toolkit, command, angle, target
):
    plant.finger_angles = [angle]
    plant.grip = target
    kit = make_toolkit()
    initial = plant.joints.copy()
    result = kit.execute_tool("set_gripper", {"gripper": command})
    feedback = result.data["tool_result"]
    assert (
        feedback["ok"] and feedback["settled"] and feedback["stop_reason"] == "reached"
    )
    assert feedback["step_budget"] == 25 and feedback["steps_used"] == 6
    np.testing.assert_allclose(plant.actions, [[*initial, target]] * 6)
    assert "env.solve_ik" not in plant.calls
    assert result.data["state"]["success"] is None
    assert len(result.images) == 2 and plant.renders == 4


def test_finger_feedback_and_pose_share_one_observation_per_action(plant, make_toolkit):
    plant.finger_angles = [0.0] * 3 + [0.15, 0.15, 0.15, 0.30]
    kit = make_toolkit()
    moved = kit.execute_tool("move_delta", {"dxyz": [0.016, 0, 0]})
    before = moved.data["state"]
    result = kit.execute_tool("set_gripper", {"gripper": 1})
    state, feedback = result.data["state"], result.data["tool_result"]
    assert feedback["settled"] and feedback["steps_used"] == 7
    assert state["control_steps"] - before["control_steps"] == 7
    assert state["state_id"] == feedback["state_id"]
    assert (
        state["robot_state"][-1]
        == state["robot"]["gripper_joint_positions_rad"][0]
        == 0.3
    )
    assert result.data["step"] == 2 and kit.state.get(2).result["steps_used"] == 7
    assert kit.execute_tool("view_env_state", {}).images == result.images
    after = kit.execute_tool("move_pose", {"xyz": [0.04, 0, 0.3], "gripper": "hold"})
    assert after.data["tool_result"]["ok"] and after.data["step"] == 3
    assert plant.actions[-1][-1] == 1
    assert kit.execute_tool("view_env_state", {"step": 1}).data["state"] == before


@pytest.mark.parametrize(("command", "steps"), [(1, 1), (1, 9), (0, 25)])
def test_short_commands_and_hold_run_exact_duration(
    plant, make_toolkit, command, steps
):
    plant.grip = 1
    plant.finger_angles = [0.0]
    result = make_toolkit().execute_tool(
        "set_gripper", {"gripper": command, "steps": steps}
    )
    feedback = result.data["tool_result"]
    assert feedback["ok"] and feedback["stop_reason"] == "steps_completed"
    assert feedback["settled"] is None and feedback["steps_used"] == steps
    assert all(action[-1] == 1 for action in plant.actions)
    assert "env.solve_ik" not in plant.calls


def test_unknown_command_requires_direction(plant, make_toolkit):
    plant.grip = None
    kit = make_toolkit()
    error = kit.execute_tool("set_gripper", {"gripper": 0})
    assert error.data["error"]["code"] == "unknown_gripper_target"
    assert not plant.actions
    assert kit.execute_tool("set_gripper", {"gripper": 1}).data["tool_result"]["ok"]


@pytest.mark.parametrize(
    ("angle", "retracts", "used", "reason"),
    [(0.06, 1, 10, "reached"), (0.0, 2, 33, "budget_exhausted")],
)
def test_stalled_close_limits_retraction_by_measured_progress(
    plant, make_toolkit, angle, retracts, used, reason
):
    plant.finger_angles = [angle]
    kit = make_toolkit()
    result = kit.execute_tool("set_gripper", {"gripper": 1})
    feedback = result.data["tool_result"]
    assert feedback["stop_reason"] == reason
    assert feedback["ok"] is feedback["settled"] is (angle > 0)
    assert feedback["retract_locked"] and feedback["retract_count"] == retracts
    assert feedback["steps_used"] == len(plant.actions) == used
    assert feedback["step_budget"] == 25 + 4 * retracts
    assert feedback["tcp_delta_z_m"] == pytest.approx(0.003 * retracts)
    assert plant.calls.count("env.solve_ik") == retracts
    assert all(action[-1] == 1 for action in plant.actions)
    assert (
        kit.execute_tool("set_gripper", {"gripper": 0, "steps": 1}).data["tool_result"][
            "retract_count"
        ]
        == 0
    )


def test_retraction_targets_stop_at_nine_mm(plant, make_toolkit):
    plant.finger_angles = [0.0] * 5 + [0.055] * 4 + [0.108] * 4 + [0.18] * 3 + [0.06]
    kit = make_toolkit()
    result = kit.execute_tool("set_gripper", {"gripper": 1})
    feedback = result.data["tool_result"]
    assert feedback["ok"] and feedback["retract_count"] == 3
    assert not feedback["retract_locked"]
    np.testing.assert_allclose(
        np.array(plant.actions)[:, 2],
        [0.3] * 4 + [0.303] * 4 + [0.306] * 4 + [0.309] * 7,
    )
    assert feedback["tcp_delta_z_m"] == pytest.approx(0.009)
    assert feedback["final_dist_m"] == pytest.approx(0)


def test_stalled_arm_cannot_extend_budget_indefinitely(plant, make_toolkit):
    plant.stalled = True
    plant.finger_angles = [0.0] * 5 + [0.06, 0.06, 0.06, 0.0, 0.0] * 5
    result = make_toolkit().execute_tool("set_gripper", {"gripper": 1, "steps": 10})
    feedback = result.data["tool_result"]
    assert feedback["stop_reason"] == "budget_exhausted"
    assert feedback["steps_used"] == feedback["step_budget"] == 26
    assert feedback["tcp_delta_z_m"] == 0
    assert plant.calls.count("env.solve_ik") == feedback["retract_count"] == 4


def test_slow_open_requires_settled_measurement(plant, make_toolkit):
    plant.finger_angles = [0.5 - i * 0.01 for i in range(26)]
    result = make_toolkit().execute_tool("set_gripper", {"gripper": -1})
    feedback = result.data["tool_result"]
    assert not feedback["ok"] and not feedback["settled"]
    assert (
        feedback["stop_reason"] == "budget_exhausted" and feedback["steps_used"] == 25
    )
    assert "env.solve_ik" not in plant.calls


def test_rejected_retraction_stops_at_last_confirmed_step(plant, make_toolkit):
    plant.finger_angles = [0.0]
    plant.reject_ik = True
    result = make_toolkit().execute_tool("set_gripper", {"gripper": 1})
    feedback = result.data["tool_result"]
    assert not feedback["ok"] and feedback["stop_reason"] == "ik_joint_limit"
    assert feedback["ik"]["state_id"] == result.data["state"]["state_id"]
    assert feedback["steps_used"] == len(plant.actions) == 4
    assert feedback["retract_count"] == 0 and feedback["step_budget"] == 25
    assert plant.calls.count("env.solve_ik") == 1


@pytest.mark.parametrize("success", [False, True])
def test_terminal_close_never_requests_retraction(plant, make_toolkit, success):
    plant.finger_angles = [0.0]
    plant.finish_at, plant.success = 4, success
    kit = make_toolkit()
    for steps in (4, 0):
        result = kit.execute_tool("set_gripper", {"gripper": 1})
        feedback = result.data["tool_result"]
        assert feedback["stop_reason"] == "episode_ended" and not feedback["ok"]
        assert feedback["steps_used"] == steps
        assert result.data["terminated"] is success
        assert result.data["truncated"] is not success
    assert len(plant.actions) == 4 and "env.solve_ik" not in plant.calls


@pytest.mark.parametrize(
    ("angle", "drift", "target", "reason"),
    [
        (0.3, 0, 0, "gripper_target_mismatch"),
        (0.3, 0.015, 1, "arm_drift"),
        (0.06, 0.015, 1, "reached"),
        (0.06, 0.026, 1, "arm_drift"),
    ],
)
def test_arm_drift_and_target_checks(
    plant, make_toolkit, monkeypatch, angle, drift, target, reason
):
    plant.finger_angles = [angle]
    step = plant.step

    def drift_after_step(action):
        result = step(action)
        plant.grip = target
        plant.joints[0] += drift
        return result

    monkeypatch.setattr(plant, "step", drift_after_step)
    result = make_toolkit().execute_tool("set_gripper", {"gripper": 1})
    feedback = result.data["tool_result"]
    assert feedback["stop_reason"] == reason and feedback["ok"] is (reason == "reached")
    assert feedback["final_dist_m"] == pytest.approx(drift)
    assert all(action[0] == 0 for action in plant.actions[:4])
