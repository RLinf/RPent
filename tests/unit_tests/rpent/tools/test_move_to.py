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

from functools import partial

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rpent.tools import ToolResult
from rpent.tools.move_to import ServoConvergence, planned_move_to, servo_move_to
from rpent.tools.move_to.gripper import resolve_gripper_args, signed_opening
from rpent.tools.move_to.orientation import (
    quat_angle_rad,
    quat_multiply_wxyz,
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)
from rpent.tools.toolkit import ToolCancelled


@pytest.mark.parametrize(
    "command, expected",
    [(-1, 1), (0, 0.23), ("hold", 0.23), (0.5, 0.25), (1, 0)],
)
def test_signed_opening_uses_the_supplied_hold_reference(command, expected):
    assert signed_opening(command, previous=0.23) == expected


@pytest.mark.parametrize("command", [-1.01, 1.01, np.nan])
def test_signed_opening_rejects_invalid_commands(command):
    with pytest.raises(ValueError, match="gripper"):
        signed_opening(command, previous=0.4)


def test_gripper_steps_use_the_callers_defaults_and_require_one_command():
    resolve = partial(resolve_gripper_args, native_steps=17, signed_steps=3)
    assert resolve(val=0, gripper=None, steps=None) == 17
    assert resolve(val=None, gripper=0, steps=None) == 3
    assert resolve(val=None, gripper=-1, steps=12) == 12
    for val, gripper in [(None, None), (0, 0)]:
        with pytest.raises(ValueError, match="exactly one"):
            resolve(val=val, gripper=gripper, steps=1)


def test_orientation_math_matches_scipy_and_flags_singularity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(3):
        r1 = Rotation.random(random_state=rng)
        r2 = Rotation.random(random_state=rng)
        q1, q2 = to_wxyz(r1.as_quat(), "xyzw"), to_wxyz(r2.as_quat(), "xyzw")
        np.testing.assert_allclose(quat_to_rotmat(q1), r1.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(
            quat_multiply_wxyz(q1, q2), to_wxyz((r1 * r2).as_quat(), "xyzw"), atol=1e-12
        )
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


@pytest.mark.parametrize("reader", ["read_position", "read_pose"])
@pytest.mark.parametrize("max_steps", [-1, True, 1.0, np.int64(1), np.nan, np.inf])
def test_servo_rejects_invalid_step_budget_before_reading_state(
    reader, max_steps
) -> None:
    with pytest.raises(ValueError, match=r"^max_steps\b"):
        servo_move_to(
            [0, 0, 0],
            **{reader: pytest.fail},
            step_towards=pytest.fail,
            max_steps=max_steps,
            pos_tol=0.01,
        )


@pytest.mark.parametrize("steps", [0, 1])
def test_servo_reports_undefined_yaw_even_at_target(steps: int) -> None:
    actions = []
    result = servo_move_to(
        [0, 0, 0],
        read_position=lambda: np.zeros(3),
        read_yaw_error=lambda: 0.2 if len(actions) < steps else None,
        step_towards=lambda _, yaw: actions.append(yaw),
        max_steps=steps,
        pos_tol=0.01,
    )
    assert result.status == result.stop_reason == "degenerate_orientation"
    assert not result.reached and result.steps_used == len(actions) == steps


def test_servo_rejects_invalid_pos_tol_before_reading_position() -> None:
    with pytest.raises(ValueError, match=r"^pos_tol\b"):
        servo_move_to(
            [0, 0, 0],
            read_position=pytest.fail,
            step_towards=pytest.fail,
            max_steps=1,
            pos_tol=0,
        )


@pytest.mark.parametrize(
    "vector",
    [np.zeros(3), [1e-10, -2e-10, 3e-10], *list(np.pi * np.eye(3)), [2, -3, 4]],
)
def test_shortest_rotation_vector_and_quaternion_match_scipy(vector) -> None:
    rotation = Rotation.from_rotvec(vector)
    matrix = rotation.as_matrix()
    np.testing.assert_allclose(
        quat_to_rotmat(rotmat_to_wxyz(matrix)), matrix, atol=1e-12
    )
    correction = rotmat_to_rotvec(matrix)
    np.testing.assert_allclose(
        Rotation.from_rotvec(correction).as_matrix(), matrix, atol=1e-12
    )
    assert np.linalg.norm(correction) == pytest.approx(rotation.magnitude(), abs=1e-12)


def test_pose_servo_applies_world_frame_errors_and_reads_once_per_step() -> None:
    xyz = np.zeros(3)
    rotation = Rotation.from_euler("x", 0.5).as_matrix()
    goal = Rotation.from_euler("yz", [0.3, -0.2]).as_matrix()
    reads = 0

    def read_pose():
        nonlocal reads
        reads += 1
        return xyz, rotation

    def step_towards(delta, turn):
        xyz[:] += delta
        rotation[:] = Rotation.from_rotvec(turn).as_matrix() @ rotation

    result = servo_move_to(
        [0.1, 0.2, 0.3],
        rotation=goal,
        read_pose=read_pose,
        step_towards=step_towards,
        max_steps=1,
        pos_tol=0.001,
        rot_tol=0.001,
    )
    assert result.reached and result.steps_used == 1 and reads == 2
    assert result.yaw_error_rad is None and result.stop_reason is None
    assert result.rotation_error_rad == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(result.final_xyz, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(quat_to_rotmat(result.final_quat_wxyz), goal, atol=1e-12)


@pytest.mark.parametrize("hold_position", [True, False])
def test_pose_servo_corrects_drift_in_omitted_target(hold_position: bool) -> None:
    xyz = np.array([0.1, 0.0, 0.0])
    rotation = np.eye(3)
    goal = Rotation.from_euler("y", 0.2).as_matrix()
    corrections = []

    def step_towards(delta, turn):
        corrections.append((delta, turn))
        if len(corrections) == 1:
            # The simulator reuses both buffers and disturbs the held component.
            xyz[:] = [0.2, 0.0, 0.0]
            rotation[:] = goal
        else:
            xyz[:] += delta
            rotation[:] = Rotation.from_rotvec(turn).as_matrix() @ rotation

    result = servo_move_to(
        None if hold_position else [0.2, 0, 0],
        rotation=goal if hold_position else None,
        read_pose=lambda: (xyz, rotation),
        step_towards=step_towards,
        max_steps=2,
        pos_tol=0.001,
    )
    assert result.reached and result.steps_used == 2
    delta, turn = corrections[1]
    np.testing.assert_allclose(delta, [-0.1 if hold_position else 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(turn, [0, 0 if hold_position else -0.2, 0], atol=1e-12)


@pytest.mark.parametrize("budget, reached", [(1, False), (2, True)])
@pytest.mark.parametrize("angular", [False, True])
def test_servo_requires_settling_even_on_the_last_step(
    budget, reached, angular
) -> None:
    xyz, rotation = np.zeros(3), np.eye(3)
    goal = Rotation.from_euler("z", 0.1).as_matrix()

    def step_towards(delta, turn):
        xyz[:] += delta
        rotation[:] = goal

    feedback = (
        {
            "read_pose": lambda: (xyz, rotation),
            "rotation": goal,
            "convergence": ServoConvergence(settle_rot_speed=0.01),
        }
        if angular
        else {
            "read_position": lambda: xyz,
            "convergence": ServoConvergence(settle_pos_speed=0.002),
        }
    )
    result = servo_move_to(
        [0.1, 0, 0],
        **feedback,
        step_towards=step_towards,
        max_steps=budget,
        pos_tol=0.004,
    )
    assert result.reached is reached
    assert result.steps_used == budget
    assert result.stop_reason == (None if reached else "max_steps")


@pytest.mark.parametrize(
    "ended, budget, reason",
    [(False, 4, "stalled"), (False, 2, "max_steps"), (True, 2, "episode_ended")],
)
def test_servo_stop_priority_at_stall_window(ended, budget, reason) -> None:
    actions = []
    result = servo_move_to(
        [1, 0, 0],
        read_position=lambda: np.zeros(3),
        step_towards=lambda *args: actions.append(args),
        max_steps=budget,
        pos_tol=0.004,
        convergence=ServoConvergence(
            stall_steps=2, stall_pos_progress=0, stall_rot_progress=0
        ),
        is_done=lambda: ended and len(actions) == 2,
    )
    assert result.stop_reason == reason and len(actions) == result.steps_used == 2


def test_servo_respects_both_custom_progress_thresholds() -> None:
    positions = iter([0.1, 0.09])
    yaw_errors = iter([0.2, 0.18])
    result = servo_move_to(
        [0, 0, 0],
        read_position=lambda: np.array([next(positions), 0, 0]),
        read_yaw_error=lambda: next(yaw_errors),
        step_towards=lambda *_: None,
        max_steps=2,
        pos_tol=0.004,
        convergence=ServoConvergence(
            stall_steps=1, stall_pos_progress=0.015, stall_rot_progress=0.025
        ),
    )
    assert result.stop_reason == "stalled" and result.steps_used == 1


def test_yaw_settling_measures_motion_across_the_target() -> None:
    yaw_errors = iter([0.1, -0.01, 0.01, 0.01])
    result = servo_move_to(
        [0, 0, 0],
        read_position=lambda: np.zeros(3),
        read_yaw_error=lambda: next(yaw_errors),
        step_towards=lambda *_: None,
        max_steps=3,
        pos_tol=0.004,
        yaw_tol=0.02,
        convergence=ServoConvergence(settle_rot_speed=0.015),
    )
    assert result.reached and result.steps_used == 3
    assert result.yaw_error_rad == 0.01 and result.rotation_error_rad is None


def test_servo_angular_progress_prevents_stall_until_motion_stops() -> None:
    angles = iter([0.4, 0.3, 0.2, 0.2, 0.2])
    result = servo_move_to(
        None,
        rotation=np.eye(3),
        read_pose=lambda: (
            np.zeros(3),
            Rotation.from_euler("x", next(angles)).as_matrix(),
        ),
        step_towards=lambda *_: None,
        pos_tol=0.01,
        max_steps=5,
        convergence=ServoConvergence(stall_steps=2),
    )
    assert result.stop_reason == "stalled" and result.steps_used == 4
    assert result.rotation_error_rad == pytest.approx(0.2)


def test_pose_servo_initial_arrival_takes_priority_over_episode_end() -> None:
    drifted = 1.00003 * np.eye(3)
    result = servo_move_to(
        None,
        rotation=drifted,
        read_pose=lambda: (np.zeros(3), drifted),
        step_towards=pytest.fail,
        max_steps=0,
        pos_tol=0.01,
        is_done=lambda: True,
        convergence=ServoConvergence(settle_rot_speed=0.01),
    )
    assert result.status == "reached" and result.stop_reason is None
    assert result.steps_used == 0


@pytest.mark.parametrize(
    "xyz, kwargs, message",
    [
        (None, {"read_pose": pytest.fail}, "xyz"),
        (
            [0] * 3,
            {"read_position": pytest.fail, "read_pose": pytest.fail},
            "exactly one",
        ),
        ([0] * 3, {"read_position": pytest.fail, "rotation": np.eye(3)}, "rotation"),
        (
            [0] * 3,
            {"read_pose": pytest.fail, "read_yaw_error": pytest.fail},
            "read_yaw_error",
        ),
        (
            None,
            {"read_pose": pytest.fail, "rotation": np.diag([1, 1, -1])},
            "orthogonal",
        ),
        (
            None,
            {"read_pose": pytest.fail, "rotation": np.eye(3), "rot_tol": 0},
            "rot_tol",
        ),
    ],
)
def test_servo_invalid_targets_fail_before_reading_state(xyz, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        servo_move_to(
            xyz, **kwargs, step_towards=pytest.fail, max_steps=1, pos_tol=0.01
        )


@pytest.mark.parametrize(
    "name, value",
    [
        ("settle_rot_speed", 0),
        ("settle_pos_speed", np.nan),
        ("stall_steps", 2.0),
        ("stall_pos_progress", -1),
        ("stall_rot_progress", np.inf),
    ],
)
def test_servo_rejects_invalid_convergence_settings(name, value) -> None:
    with pytest.raises(ValueError, match=name):
        ServoConvergence(**{name: value})


def test_position_only_servo_rejects_angular_settling_before_reading_state() -> None:
    with pytest.raises(ValueError, match="settle_rot_speed"):
        servo_move_to(
            [0, 0, 0],
            read_position=pytest.fail,
            step_towards=pytest.fail,
            max_steps=1,
            pos_tol=0.01,
            convergence=ServoConvergence(settle_rot_speed=0.01),
        )


def test_planned_move_reports_the_measured_tcp_without_replacing_the_receipt():
    receipt = ToolResult(data={"completed": True, "executed_steps": 1})
    result = planned_move_to(
        [0.1, 0.2, 0.3],
        [1, 0, 0, 0],
        substeps=1,
        read_pose=lambda: np.array([0.1, 0.2, 0.31, 1, 0, 0, 0]),
        plan_path=lambda _: {"status": "Success", "position": np.zeros((1, 6))},
        execute_path=lambda _: (receipt, False),
        check_cancelled=lambda: None,
        final_position_key="final_tcp_xyz",
    )
    assert result is receipt
    assert result.data["final_tcp_xyz"] == [0.1, 0.2, 0.31]
    assert "final_eef_xyz" not in result.data
    assert result.data["final_dist_m"] == pytest.approx(0.01)
    assert result.data["reached"] is True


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
