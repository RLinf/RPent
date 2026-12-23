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

"""Measured DROID finger motion and bounded retraction."""

import numpy as np
import pytest


def _grip(kit, command, **args):
    reply = kit.execute_tool("set_gripper", {"gripper": command, **args})
    return reply.data["tool_result"]


def test_open_holds_arm_until_fingers_settle(plant, make_toolkit):
    plant.finger_angles = [0.3, 0.2, 0.1, 0.05, 0.0]
    kit = make_toolkit()
    initial = plant.joints.copy()
    result = _grip(kit, -0.5)
    assert result["settled"] and result["stop_reason"] == "reached"
    assert result["step_budget"] == 25 and result["steps_used"] == 7
    np.testing.assert_allclose(plant.actions, [[*initial, 0]] * 7)
    assert "env.solve_ik" not in plant.calls


@pytest.mark.parametrize(("command", "steps"), [(1, 9), (0, 25)])
def test_short_close_and_hold_run_exact_duration(plant, make_toolkit, command, steps):
    plant.grip = 1
    plant.finger_angles = [0.0]
    result = _grip(make_toolkit(), command, steps=steps)
    assert result["stop_reason"] == "steps_completed" and result["settled"] is None
    assert result["steps_used"] == len(plant.actions) == steps
    assert all(action[-1] == 1 for action in plant.actions)
    assert "env.solve_ik" not in plant.calls


@pytest.mark.parametrize(
    ("angle", "retracts", "used", "reason"),
    [
        (0.06, 1, 10, "reached"),
        (0.0, 2, 33, "budget_exhausted"),
    ],
)
def test_blocked_close_locks_retraction(
    plant, make_toolkit, angle, retracts, used, reason
):
    plant.finger_angles = [angle]
    result = _grip(make_toolkit(), 1)
    assert result["stop_reason"] == reason and result["ok"] is (reason == "reached")
    assert result["retract_locked"] and result["retract_count"] == retracts
    assert result["steps_used"] == len(plant.actions) == used
    assert result["step_budget"] == 25 + 4 * retracts
    assert result["tcp_delta_z_m"] == pytest.approx(0.003 * retracts)


def test_retraction_stops_at_nine_mm(plant, make_toolkit):
    plant.finger_angles = [0.0] * 5 + [0.055] * 4 + [0.108] * 4 + [0.18] * 3 + [0.06]
    result = _grip(make_toolkit(), 1)
    assert result["ok"] and result["retract_count"] == 3
    assert max(action[2] for action in plant.actions) == pytest.approx(0.309)


def test_stalled_arm_gets_at_most_sixteen_extra_steps(plant, make_toolkit):
    plant.stalled = True
    plant.finger_angles = [0.0] * 5 + [0.06, 0.06, 0.06, 0.0, 0.0] * 5
    result = _grip(make_toolkit(), 1, steps=10)
    assert result["stop_reason"] == "budget_exhausted"
    assert result["steps_used"] == result["step_budget"] == 26
    assert result["tcp_delta_z_m"] == 0


def test_rejected_retraction_does_not_extend_budget(plant, make_toolkit):
    plant.finger_angles = [0.0]
    plant.reject_ik = True
    result = _grip(make_toolkit(), 1)
    assert result["stop_reason"] == "ik_joint_limit" and result["retract_count"] == 0
    assert result["steps_used"] == len(plant.actions) == 4
    assert result["step_budget"] == 25


@pytest.mark.parametrize(
    ("drift", "target", "reason"),
    [
        (0, 0, "gripper_target_mismatch"),
        (0.015, 1, "arm_drift"),
    ],
)
def test_close_checks_measured_arm_and_target(
    toolkit, plant, monkeypatch, drift, target, reason
):
    step = plant.step

    def drift_after_step(action):
        result = step(action)
        plant.grip = target
        plant.joints[0] += drift
        return result

    monkeypatch.setattr(plant, "step", drift_after_step)
    result = _grip(toolkit, 1)
    assert result["stop_reason"] == reason and not result["ok"]
    assert result["settled"] is False
    assert result["final_dist_m"] == pytest.approx(drift)
