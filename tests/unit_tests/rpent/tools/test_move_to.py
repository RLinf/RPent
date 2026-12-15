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

"""Offline CPU contracts for ``rpent.tools.move_to``."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rpent.tools import ToolResult
from rpent.tools.move_to import planned_move_to, servo_move_to
from rpent.tools.move_to.orientation import (
    quat_angle_rad,
    quat_to_rotmat,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from rpent.tools.toolkit import ToolCancelled


def test_orientation_math_matches_scipy_and_flags_singularity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(3):
        r1 = Rotation.random(random_state=rng)
        r2 = Rotation.random(random_state=rng)
        q1, q2 = to_wxyz(r1.as_quat(), "xyzw"), to_wxyz(r2.as_quat(), "xyzw")
        np.testing.assert_allclose(quat_to_rotmat(q1), r1.as_matrix(), atol=1e-12)
        assert quat_angle_rad(q1, q2) == pytest.approx(
            (r1.inv() * r2).magnitude(), abs=1e-12
        )
        assert quat_angle_rad(q1, -q1) == pytest.approx(0.0, abs=1e-12)

    rot = Rotation.from_euler("z", -2.4) * Rotation.from_euler("x", np.pi)
    yaw = yaw_from_quat_wxyz(to_wxyz(rot.as_quat(), "xyzw"))
    assert yaw is not None and abs(wrap_angle_rad(yaw - (-2.4))) < 1e-12
    assert (
        yaw_from_quat_wxyz(
            to_wxyz(Rotation.from_euler("y", np.pi / 2).as_quat(), "xyzw")
        )
        is None
    )


def test_servo_passes_measured_errors_and_grades_the_last_step() -> None:
    target = np.array([0.3, 0.4, 0.0])
    position = np.zeros(3)
    yaw_error = 0.2
    steps = []

    def step_towards(error: np.ndarray, dyaw: float | None) -> None:
        nonlocal yaw_error
        steps.append((error, dyaw))
        position[:] += error
        yaw_error -= 0.1

    result = servo_move_to(
        target,
        read_position=lambda: position,
        step_towards=step_towards,
        max_steps=2,
        pos_tol=0.01,
        read_yaw_error=lambda: yaw_error,
        yaw_tol=0.01,
    )
    assert result.reached and result.steps_used == len(steps) == 2
    np.testing.assert_allclose([error for error, _ in steps], [target, np.zeros(3)])
    np.testing.assert_allclose([dyaw for _, dyaw in steps], [0.2, 0.1])
    np.testing.assert_allclose(result.final_xyz, target)
    assert result.position_error_m == result.yaw_error_rad == 0.0


@pytest.mark.parametrize(
    ("budget", "terminal_after", "status", "expected_steps"),
    [
        (0, None, "not_reached", 0),
        (2, None, "not_reached", 2),
        (3, 0, "episode_ended", 0),
        (3, 1, "episode_ended", 1),
    ],
)
def test_position_servo_stops_at_budget_or_episode_end(
    budget: int, terminal_after: int | None, status: str, expected_steps: int
) -> None:
    steps = []
    result = servo_move_to(
        [0.2, 0, 0],
        read_position=lambda: np.zeros(3),
        step_towards=lambda error, dyaw: steps.append(dyaw),
        max_steps=budget,
        pos_tol=0.01,
        is_done=lambda: len(steps) == terminal_after,
    )
    assert not result.reached and result.status == status
    assert result.steps_used == expected_steps and steps == [None] * expected_steps
    assert result.yaw_error_rad is None


def test_servo_propagates_cancellation_without_retrying_the_step() -> None:
    step = Mock(side_effect=ToolCancelled("cancelled before step"))
    with pytest.raises(ToolCancelled, match="cancelled before step"):
        servo_move_to(
            [0.2, 0, 0],
            read_position=lambda: np.zeros(3),
            step_towards=step,
            max_steps=3,
            pos_tol=0.01,
        )
    step.assert_called_once()


def test_servo_rejects_invalid_pos_tol_before_reading_position() -> None:
    with pytest.raises(ValueError, match=r"^pos_tol\b"):
        servo_move_to(
            [0, 0, 0],
            read_position=pytest.fail,
            step_towards=pytest.fail,
            max_steps=1,
            pos_tol=0,
        )


@pytest.mark.parametrize("use_current", [True, False])
def test_planned_hooks_hold_or_normalize_orientation_and_sample_path(use_current):
    events = []
    path = np.arange(24).reshape(4, 6)
    expected_quat = [1, 0, 0, 0] if use_current else [0, 0, 0, 1]

    def read_pose():
        events.append("read")
        return np.array([0, 0, 0, 2, 0, 0, 0])

    def plan(pose):
        events.append("plan")
        np.testing.assert_array_equal(pose, [1, 2, 3, *expected_quat])
        return {"status": "Success", "position": path}

    def execute(sampled):
        events.append("execute")
        np.testing.assert_array_equal(sampled, path[-1:])
        return ToolResult(data={"completed": True}), False

    result = planned_move_to(
        [1, 2, 3],
        None if use_current else [0, 0, 0, 3],
        substeps=1,
        read_pose=read_pose,
        plan_path=plan,
        execute_path=execute,
        check_cancelled=lambda: events.append("check"),
    )
    assert result.data["move_status"] == "not_reached"
    assert events == ["check"] + (["read"] if use_current else []) + [
        "plan",
        "check",
        "execute",
        "read",
    ]


@pytest.mark.parametrize(
    "plan", [{"status": "Failed", "position": [[1, 2]]}, {"status": "Success"}]
)
def test_failed_or_empty_plan_skips_execution(plan):
    data = planned_move_to(
        [0, 0, 0],
        [1, 0, 0, 0],
        substeps=1,
        read_pose=pytest.fail,
        plan_path=lambda pose: plan,
        execute_path=pytest.fail,
        check_cancelled=lambda: None,
    ).data
    assert data["move_status"] == "plan_failed" and data["executed_steps"] == 0
    assert data["plan_status"] == plan["status"]


@pytest.mark.parametrize(
    "completed,ended,distance,angle,tolerances,expected",
    [
        (True, True, 0.02, 0.09, {}, "reached"),
        (True, False, 0.021, 0.09, {}, "not_reached"),
        (True, False, 0.02, 0.11, {}, "not_reached"),
        (True, False, 0.02, 0.09, {"pos_tol": 0.01}, "not_reached"),
        (True, False, 0.02, 0.11, {"rot_tol": 0.12}, "reached"),
        (False, True, 0.02, 0.0, {}, "episode_ended"),
        (False, False, 0.02, 0.0, {}, "not_reached"),
    ],
)
def test_planned_arrival(completed, ended, distance, angle, tolerances, expected):
    pose = np.array([distance, 0, 0, np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
    receipt = ToolResult(data={"completed": completed})
    result = planned_move_to(
        [0, 0, 0],
        [1, 0, 0, 0],
        substeps=1,
        read_pose=lambda: pose,
        plan_path=lambda target: {"status": "Success", "position": [[1]]},
        execute_path=lambda path: (receipt, ended),
        check_cancelled=lambda: None,
        **tolerances,
    )
    assert result is receipt
    assert result.data["move_status"] == expected and result.data["reached"] == (
        expected == "reached"
    )
    assert result.data["final_eef_xyz"] == [distance, 0, 0]
    assert result.data["final_dist_m"] == distance
    assert result.data["orientation_error_rad"] == pytest.approx(angle)


@pytest.mark.parametrize(
    "pose,error",
    [
        ([0, 0, 0, 0, 0, 0, 0], "quaternion"),
        ([0, 0, 0, np.nan, 0, 0, 0], "quaternion"),
        ([np.inf, 0, 0, 1, 0, 0, 0], "xyz"),
    ],
)
def test_planned_move_keeps_receipt_on_invalid_final_pose(pose, error):
    receipt = ToolResult(data={"completed": True, "executed_steps": 1})
    result = planned_move_to(
        [0, 0, 0],
        [1, 0, 0, 0],
        substeps=1,
        read_pose=lambda: np.array(pose),
        plan_path=lambda target: {"status": "Success", "position": [[1]]},
        execute_path=lambda path: (receipt, False),
        check_cancelled=lambda: None,
    )
    assert result is receipt
    data = result.data
    assert data["completed"] and data["executed_steps"] == 1
    assert data["reached"] is False and data["move_status"] == "not_reached"
    assert error in data["feedback_error"]
    assert {"final_eef_xyz", "final_dist_m", "orientation_error_rad"}.isdisjoint(data)


@pytest.mark.parametrize("name", ["pos_tol", "rot_tol"])
@pytest.mark.parametrize("value", [0.0, -0.01, np.inf, np.nan])
def test_planned_move_rejects_invalid_tolerance_before_planning(
    name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=name):
        planned_move_to(
            [0, 0, 0],
            None,
            substeps=1,
            read_pose=pytest.fail,
            plan_path=pytest.fail,
            execute_path=pytest.fail,
            check_cancelled=pytest.fail,
            **{name: value},
        )


def test_cancellation_during_planning_prevents_execution():
    planned = False

    def plan(pose):
        nonlocal planned
        planned = True
        return {"status": "Success", "position": [[1]]}

    def cancel():
        if planned:
            raise ToolCancelled("cancelled while planning")

    with pytest.raises(ToolCancelled, match="while planning"):
        planned_move_to(
            [0, 0, 0],
            [1, 0, 0, 0],
            substeps=0,
            read_pose=pytest.fail,
            plan_path=plan,
            execute_path=pytest.fail,
            check_cancelled=cancel,
        )


def test_cancellation_during_last_step_preserves_receipt_and_feedback():
    receipt = ToolResult(data={"completed": True, "executed_steps": 1})
    cancelled = False

    def execute(path):
        nonlocal cancelled
        cancelled = True
        return receipt, False

    def check_cancelled():
        if cancelled:
            raise ToolCancelled("cancelled during last step")

    result = planned_move_to(
        [1, 2, 3],
        [1, 0, 0, 0],
        substeps=1,
        read_pose=lambda: np.array([1, 2, 3, 1, 0, 0, 0]),
        plan_path=lambda pose: {"status": "Success", "position": [[1]]},
        execute_path=execute,
        check_cancelled=check_cancelled,
    )
    assert result is receipt
    assert result.data["executed_steps"] == 1
    assert result.data["move_status"] == "reached"
    assert result.data["final_eef_xyz"] == [1, 2, 3]
