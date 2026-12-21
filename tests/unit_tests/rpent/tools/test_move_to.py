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

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rpent.tools import ToolResult
from rpent.tools.move_to import (
    MoveTarget,
    PoseServoConfig,
    planned_move_to,
    pose_servo_move_to,
    servo_move_to,
)
from rpent.tools.move_to.orientation import (
    quat_angle_rad,
    quat_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_wxyz,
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


def test_rotmat_to_wxyz_and_rotvec_match_scipy_including_pi_and_zero() -> None:
    rng = np.random.default_rng(19)
    rotations = [
        Rotation.identity(),
        Rotation.from_euler("x", np.pi),
        Rotation.from_euler("y", np.pi),
        Rotation.from_euler("z", np.pi),
        Rotation.from_rotvec([1e-8, -2e-8, 3e-8]),
        *[Rotation.random(random_state=rng) for _ in range(8)],
    ]
    for rot in rotations:
        mat = rot.as_matrix()
        q = rotmat_to_wxyz(mat)
        np.testing.assert_allclose(quat_to_rotmat(q), mat, atol=1e-12)
        rv = rotmat_to_rotvec(mat)
        np.testing.assert_allclose(
            Rotation.from_rotvec(rv).as_matrix(), mat, atol=1e-12
        )
        assert np.linalg.norm(rv) == pytest.approx(rot.magnitude(), abs=1e-12)

    for bad_matrix in (
        np.zeros((3, 3)),
        2.0 * np.eye(3),
        np.diag([1.0, 1.0, -1.0]),
    ):
        with pytest.raises(ValueError, match="proper 3x3 orthogonal"):
            rotmat_to_wxyz(bad_matrix)
        with pytest.raises(ValueError, match="proper 3x3 orthogonal"):
            rotmat_to_rotvec(bad_matrix)


def test_move_target_subclassing_and_controller_integration() -> None:
    @dataclass(frozen=True)
    class RobotMoveTarget(MoveTarget):
        arm: str = "left"
        gripper: float = -1.0

    rot = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_matrix()
    target = RobotMoveTarget.from_rotmat([0.1, 0.2, 0.3], rot, arm="right", gripper=1.0)
    assert isinstance(target, RobotMoveTarget)
    assert target.arm == "right" and target.gripper == 1.0
    np.testing.assert_allclose(target.xyz_array(), [0.1, 0.2, 0.3])
    np.testing.assert_allclose(target.rotation_matrix(), rot, atol=1e-12)

    # servo_move_to accepts MoveTarget subclasses directly.
    pos = np.zeros(3)
    res = servo_move_to(
        target,
        read_position=lambda: pos,
        step_towards=lambda err, _: pos.__iadd__(err),
        max_steps=2,
        pos_tol=0.01,
    )
    assert res.reached and res.steps_used == 1

    # planned_move_to accepts MoveTarget with or without quat_wxyz.
    planned_poses: list[np.ndarray] = []
    cur_quat = np.array([1.0, 0.0, 0.0, 0.0])

    def record_plan(pose: np.ndarray) -> dict[str, object]:
        planned_poses.append(pose)
        return {"status": "Success", "position": [[1.0]]}

    res_6dof = planned_move_to(
        target,
        substeps=1,
        read_pose=lambda: np.concatenate([[0.1, 0.2, 0.3], target.quat_wxyz]),
        plan_path=record_plan,
        execute_path=lambda path: (ToolResult(data={"completed": True}), False),
        check_cancelled=lambda: None,
    )
    assert res_6dof.data["move_status"] == "reached"
    np.testing.assert_allclose(
        planned_poses[-1], [0.1, 0.2, 0.3, *target.quat_wxyz], atol=1e-12
    )

    pos_only = RobotMoveTarget(xyz=(0.1, 0.2, 0.3))
    res_pos = planned_move_to(
        pos_only,
        substeps=1,
        read_pose=lambda: np.concatenate([[0.1, 0.2, 0.3], cur_quat]),
        plan_path=record_plan,
        execute_path=lambda path: (ToolResult(data={"completed": True}), False),
        check_cancelled=lambda: None,
    )
    assert res_pos.data["move_status"] == "reached"
    np.testing.assert_allclose(
        planned_poses[-1], [0.1, 0.2, 0.3, *cur_quat], atol=1e-12
    )

    with pytest.raises(ValueError, match="MoveTarget.xyz is required"):
        servo_move_to(
            MoveTarget(xyz=None),
            read_position=pytest.fail,
            step_towards=pytest.fail,
            max_steps=1,
            pos_tol=0.01,
        )
    with pytest.raises(ValueError, match="MoveTarget.xyz is required"):
        planned_move_to(
            MoveTarget(quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            substeps=1,
            read_pose=pytest.fail,
            plan_path=pytest.fail,
            execute_path=pytest.fail,
            check_cancelled=pytest.fail,
        )
    with pytest.raises(ValueError, match="not both"):
        planned_move_to(
            target,
            [1.0, 0.0, 0.0, 0.0],
            substeps=1,
            read_pose=pytest.fail,
            plan_path=pytest.fail,
            execute_path=pytest.fail,
            check_cancelled=pytest.fail,
        )
    with pytest.raises(ValueError, match="requires xyz, quat_wxyz, or both"):
        pose_servo_move_to(
            MoveTarget(),
            read_pose=pytest.fail,
            step_towards=pytest.fail,
        )
    with pytest.raises(ValueError, match="proper 3x3 orthogonal"):
        pose_servo_move_to(
            MoveTarget(xyz=(0.1, 0.0, 0.0)),
            read_pose=lambda: (np.zeros(3), np.diag([1.0, 1.0, -1.0])),
            step_towards=pytest.fail,
        )


def test_pose_servo_move_to_converges_6dof_with_settle_and_rotation_only() -> None:
    goal_xyz = np.array([0.2, -0.1, 0.3])
    goal_rot = Rotation.from_euler("xyz", [0.2, -0.15, 0.4]).as_matrix()
    cur_xyz = np.zeros(3)
    cur_rot = np.eye(3)

    def step_towards(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        nonlocal cur_rot
        cur_xyz[:] += 0.5 * pos_err
        cur_rot = Rotation.from_rotvec(0.5 * rot_err).as_matrix() @ cur_rot

    cfg = PoseServoConfig(
        max_steps=40,
        pos_tol=0.004,
        rot_tol=0.02,
        settle_pos_speed=0.002,
        settle_rot_speed=0.01,
    )
    res = pose_servo_move_to(
        MoveTarget.from_rotmat(goal_xyz, goal_rot),
        read_pose=lambda: (cur_xyz, cur_rot),
        step_towards=step_towards,
        config=cfg,
    )
    assert res.reached and res.status == "reached" and res.stop_reason is None
    assert res.position_error_m < cfg.pos_tol and res.rotation_error_rad < cfg.rot_tol
    assert res.steps_used > 1

    # Rotation-only target preserves current xyz.
    rot_only_goal = Rotation.from_euler("z", 0.5).as_matrix()
    fixed_xyz = cur_xyz.copy()
    rot_res = pose_servo_move_to(
        MoveTarget.from_rotmat(None, rot_only_goal),
        read_pose=lambda: (cur_xyz, cur_rot),
        step_towards=step_towards,
        config=PoseServoConfig(max_steps=30, pos_tol=0.004, rot_tol=0.01),
    )
    assert rot_res.reached and rot_res.stop_reason is None
    np.testing.assert_allclose(rot_res.final_xyz, fixed_xyz, atol=1e-12)

    # Settle speed prevents early exit even when read_pose returns a mutable buffer.
    buf_xyz = np.array([0.0, 0.0, 0.0])
    step_count = 0

    def fast_jump(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        nonlocal step_count
        step_count += 1
        # Jump directly into tolerance on step 1 (speed=0.05 > settle_pos_speed=0.002),
        # then hold still on step 2 (speed=0 < 0.002) so settle triggers on step 2.
        if step_count == 1:
            buf_xyz[:] = [0.05, 0.0, 0.0]

    settle_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.05, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (buf_xyz, np.eye(3)),
        step_towards=fast_jump,
        config=PoseServoConfig(
            max_steps=5, pos_tol=0.01, rot_tol=0.02, settle_pos_speed=0.002
        ),
    )
    assert settle_res.reached and settle_res.stop_reason is None
    assert settle_res.steps_used == 2


def test_pose_servo_move_to_handles_stall_budget_and_episode_end() -> None:
    # Stall detection stops before max_steps when progress freezes.
    stalled_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.5, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (np.zeros(3), np.eye(3)),
        step_towards=lambda pos_err, rot_err: None,
        config=PoseServoConfig(max_steps=20, stall_steps=3),
    )
    assert not stalled_res.reached
    assert stalled_res.status == "not_reached"
    assert stalled_res.stop_reason == "stalled"
    assert stalled_res.steps_used == 3

    # max_steps stops when stall detection is disabled.
    budget_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.5, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (np.zeros(3), np.eye(3)),
        step_towards=lambda pos_err, rot_err: None,
        config=PoseServoConfig(max_steps=2),
    )
    assert not budget_res.reached
    assert budget_res.status == "not_reached"
    assert budget_res.stop_reason == "max_steps"
    assert budget_res.steps_used == 2

    # check_ended_first prioritizes episode_ended even if already at target.
    ended_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.0, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (np.zeros(3), np.eye(3)),
        step_towards=pytest.fail,
        config=PoseServoConfig(max_steps=5, check_ended_first=True),
        is_done=lambda: True,
    )
    assert not ended_res.reached
    assert ended_res.status == "episode_ended"
    assert ended_res.stop_reason == "episode_ended"
    assert ended_res.steps_used == 0

    with pytest.raises(ValueError, match="stall_steps"):
        PoseServoConfig(stall_steps=0)
    with pytest.raises(ValueError, match="settle_pos_speed"):
        PoseServoConfig(settle_pos_speed=0.0)


def test_pose_servo_reorthogonalizes_drifted_matrices_and_handles_zero_stall() -> None:
    # Slightly drifted valid matrices (within atol=1e-4) must not crash when
    # composed in goal_rot @ cur_rot.T or cur_rot @ prev_rot.T.
    drifted = 1.00003 * np.eye(3)
    res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.0, 0.0, 0.0], drifted),
        read_pose=lambda: (np.zeros(3), drifted),
        step_towards=pytest.fail,
        config=PoseServoConfig(
            max_steps=5,
            pos_tol=0.01,
            rot_tol=0.01,
            settle_rot_speed=0.01,
        ),
    )
    assert res.reached and res.status == "reached" and res.steps_used == 0

    # Zero stall thresholds still trigger on a frozen robot.
    zero_stall = pose_servo_move_to(
        MoveTarget.from_rotmat([0.5, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (np.zeros(3), np.eye(3)),
        step_towards=lambda pos_err, rot_err: None,
        config=PoseServoConfig(
            max_steps=10,
            stall_steps=2,
            stall_pos_progress=0.0,
            stall_rot_progress=0.0,
        ),
    )
    assert not zero_stall.reached and zero_stall.stop_reason == "stalled"
    assert zero_stall.steps_used == 2


def test_pose_servo_move_to_remaining_contract_paths() -> None:
    # Position-only MoveTarget preserves initial orientation.
    cur_xyz = np.array([0.0, 0.0, 0.0])
    init_rot = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_matrix()

    def step_pos(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        assert np.allclose(rot_err, 0.0, atol=1e-12)
        cur_xyz[:] += 0.5 * pos_err

    pos_only = pose_servo_move_to(
        MoveTarget(xyz=(0.1, -0.05, 0.02)),
        read_pose=lambda: (cur_xyz, init_rot),
        step_towards=step_pos,
        config=PoseServoConfig(max_steps=30, pos_tol=1e-3, rot_tol=1e-2),
    )
    assert pos_only.reached and pos_only.stop_reason is None
    np.testing.assert_allclose(
        pos_only.final_quat_wxyz, rotmat_to_wxyz(init_rot), atol=1e-9
    )

    # settle_rot_speed delays exit until angular step speed settles below threshold.
    buf_rot = np.eye(3)
    rot_steps = 0
    rot_goal = Rotation.from_euler("z", 0.2).as_matrix()

    def fast_rot_jump(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        nonlocal rot_steps
        rot_steps += 1
        if rot_steps == 1:
            buf_rot[:] = rot_goal

    rot_settle = pose_servo_move_to(
        MoveTarget.from_rotmat(None, rot_goal),
        read_pose=lambda: (np.zeros(3), buf_rot),
        step_towards=fast_rot_jump,
        config=PoseServoConfig(
            max_steps=5, pos_tol=0.01, rot_tol=0.02, settle_rot_speed=0.01
        ),
    )
    assert rot_settle.reached and rot_settle.steps_used == 2

    # Default check_ended_first=False prefers reached when already at target and is_done() is True.
    reached_first = pose_servo_move_to(
        MoveTarget.from_rotmat([0.0, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (np.zeros(3), np.eye(3)),
        step_towards=pytest.fail,
        config=PoseServoConfig(max_steps=5, check_ended_first=False),
        is_done=lambda: True,
    )
    assert reached_first.reached and reached_first.status == "reached"
    assert reached_first.stop_reason is None

    # Non-MoveTarget input and empty MoveTarget raise TypeError / ValueError.
    with pytest.raises(TypeError, match="MoveTarget"):
        pose_servo_move_to(
            [0.0, 0.0, 0.0],  # type: ignore[arg-type]
            read_pose=lambda: (np.zeros(3), np.eye(3)),
            step_towards=lambda *_: None,
        )
    with pytest.raises(ValueError, match="xyz, quat_wxyz, or both"):
        pose_servo_move_to(
            MoveTarget(),
            read_pose=lambda: (np.zeros(3), np.eye(3)),
            step_towards=lambda *_: None,
        )

    # Integral floats are rejected for integer step limits.
    with pytest.raises(ValueError, match="max_steps"):
        PoseServoConfig(max_steps=3.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stall_steps"):
        PoseServoConfig(stall_steps=2.0)  # type: ignore[arg-type]


def test_pose_servo_enforces_velocity_settle_on_stall_and_max_steps() -> None:
    # Flying through tolerance on the final step faster than settle_pos_speed
    # must report not_reached (max_steps), not reached.
    fly_xyz = np.array([0.0, 0.0, 0.0])

    def fly_step(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        fly_xyz[:] = [0.05, 0.0, 0.0]

    fly_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.05, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (fly_xyz, np.eye(3)),
        step_towards=fly_step,
        config=PoseServoConfig(
            max_steps=1, pos_tol=0.01, rot_tol=0.02, settle_pos_speed=0.002
        ),
    )
    assert not fly_res.reached
    assert fly_res.status == "not_reached"
    assert fly_res.stop_reason == "max_steps"
    assert fly_res.position_error_m == 0.0

    # Oscillating inside pos_tol faster than settle_pos_speed triggers stall, not reached.
    osc_xyz = np.array([0.05, 0.0, 0.0])
    osc_step_idx = 0

    def osc_step(pos_err: np.ndarray, rot_err: np.ndarray) -> None:
        nonlocal osc_step_idx
        osc_step_idx += 1
        osc_xyz[0] = 0.003 if osc_step_idx % 2 == 1 else -0.003

    osc_res = pose_servo_move_to(
        MoveTarget.from_rotmat([0.0, 0.0, 0.0], np.eye(3)),
        read_pose=lambda: (osc_xyz, np.eye(3)),
        step_towards=osc_step,
        config=PoseServoConfig(
            max_steps=10,
            pos_tol=0.01,
            rot_tol=0.02,
            settle_pos_speed=0.002,
            stall_steps=2,
        ),
    )
    assert not osc_res.reached
    assert osc_res.status == "not_reached"
    assert osc_res.stop_reason == "stalled"
    assert osc_res.steps_used == 3
