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

"""Offline CPU contracts for ``components.tools.move_to``."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.move_to import (
    ExecutionFeedback,
    MoveRequest,
    MoveToSpec,
    PlanResult,
    Pose,
    resample_path,
    run_move_to,
)
from components.tools.move_to.orientation import (
    quat_angle_rad,
    quat_to_rotmat,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)


class FakeServoAdapter:
    """Minimal closed-loop incremental adapter."""

    def __init__(self, *, yaw: float = 0.0, done_after: int | None = None) -> None:
        self.xyz = np.zeros(3, dtype=np.float64)
        self.yaw = yaw
        self.done_after = done_after
        self.steps = 0
        self.orientation_reads = 0
        self.step_dxyzs: list[np.ndarray] = []

    def get_position(self) -> np.ndarray:
        return self.xyz.copy()

    def get_orientation(self) -> np.ndarray:
        self.orientation_reads += 1
        rot = Rotation.from_euler("z", self.yaw) * Rotation.from_euler("x", np.pi)
        return rot.as_quat()  # xyzw

    def is_done(self) -> bool:
        return self.done_after is not None and self.steps >= self.done_after

    def step_towards(
        self,
        step_dxyz: np.ndarray,
        *,
        step_dyaw: float | None,
        action_scale: float,
        yaw_action_scale: float,
        gripper: float | str | None,
    ) -> None:
        del gripper
        self.steps += 1
        self.step_dxyzs.append(step_dxyz.copy())
        self.xyz += np.clip(step_dxyz / action_scale, -1.0, 1.0) * action_scale
        if step_dyaw is not None:
            self.yaw += (
                float(np.clip(step_dyaw / yaw_action_scale, -1.0, 1.0))
                * yaw_action_scale
            )

    def check_cancelled(self) -> None:
        pass

    def diagnostics(self) -> dict[str, bool]:
        return {"done": self.is_done()}


class FakePlannedAdapter:
    """Minimal plan-and-execute adapter."""

    def __init__(
        self,
        *,
        final_pose: Pose | None = None,
        plan_status: str = "Success",
        plan_length: int = 20,
        end_after: int | None = None,
        failed: bool = False,
    ) -> None:
        self.pose = Pose(
            xyz=np.array([0.0, 0.0, 0.5]),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.final_pose = final_pose
        self.plan_status = plan_status
        self.plan_length = plan_length
        self.end_after = end_after
        self.failed = failed
        self.planned_targets: list[tuple[str, np.ndarray]] = []
        self.executed_waypoints: list[np.ndarray] = []

    def get_pose(self, arm: str) -> Pose:
        del arm
        return self.pose

    def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
        self.planned_targets.append((arm, target_pose_wxyz.copy()))
        if self.plan_status != "Success":
            return PlanResult(status=self.plan_status, path=None, reason="unreachable")
        path = np.linspace(0.0, 1.0, self.plan_length)[:, None] * np.ones((1, 6))
        return PlanResult(status="Success", path=path)

    def execute_path(
        self,
        arm: str,
        waypoints: np.ndarray,
        *,
        gripper: float | str | None,
    ) -> ExecutionFeedback:
        del arm, gripper
        self.executed_waypoints.append(waypoints.copy())
        if self.final_pose is not None:
            self.pose = self.final_pose
        else:
            target = self.planned_targets[-1][1]
            self.pose = Pose(xyz=target[:3].copy(), quat_wxyz=target[3:].copy())
        executed = (
            min(len(waypoints), self.end_after)
            if self.end_after is not None
            else len(waypoints)
        )
        details: dict[str, object] = {"executed_actions": executed}
        if self.failed:
            details["error"] = "sync lost"
        return ExecutionFeedback(
            requested_steps=len(waypoints),
            executed_steps=executed,
            episode_ended=self.end_after is not None,
            failed=self.failed,
            details=details,
        )

    def check_cancelled(self) -> None:
        pass


def test_orientation_math_matches_scipy_and_flags_singularity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(10):
        r1 = Rotation.random(random_state=rng)
        r2 = Rotation.random(random_state=rng)
        q1 = to_wxyz(r1.as_quat(), "xyzw")
        q2 = to_wxyz(r2.as_quat(), "xyzw")
        np.testing.assert_allclose(quat_to_rotmat(q1), r1.as_matrix(), atol=1e-12)
        assert quat_angle_rad(q1, q2) == pytest.approx(
            (r1.inv() * r2).magnitude(), abs=1e-12
        )
        assert quat_angle_rad(q1, -q1) == pytest.approx(0.0, abs=1e-12)

    rot = Rotation.from_euler("z", -2.4) * Rotation.from_euler("x", np.pi)
    yaw = yaw_from_quat_wxyz(to_wxyz(rot.as_quat(), "xyzw"))
    assert yaw is not None and abs(wrap_angle_rad(yaw - (-2.4))) < 1e-12

    vertical = Rotation.from_euler("y", np.pi / 2)
    assert yaw_from_quat_wxyz(to_wxyz(vertical.as_quat(), "xyzw")) is None


def test_resample_path_downsampling() -> None:
    path = np.arange(120, dtype=np.float64).reshape(20, 6)
    np.testing.assert_array_equal(resample_path(path, 0), path)
    np.testing.assert_array_equal(resample_path(path, 1), path[-1:])
    sampled = resample_path(path, 5)
    assert sampled.shape == (5, 6)
    np.testing.assert_array_equal(sampled[[0, -1]], path[[0, -1]])


def test_servo_converges_and_reports_unfinished_outcomes() -> None:
    spec = MoveToSpec(mode="servo", quat_order="xyzw", orientation_mode="yaw")

    pos_only = FakeServoAdapter()
    ok = run_move_to(spec, pos_only, MoveRequest(xyz=[0.05, 0.0, 0.0]))
    assert ok.reached is True and ok.status == "reached"
    assert ok.yaw_error_rad is None and pos_only.orientation_reads == 0

    with_yaw = FakeServoAdapter(yaw=np.pi - 0.03)
    yaw_ok = run_move_to(
        spec, with_yaw, MoveRequest(xyz=[0.0, 0.0, 0.0], target_yaw=-np.pi + 0.03)
    )
    assert yaw_ok.reached is True and yaw_ok.steps_used == 1

    budget = run_move_to(
        spec, FakeServoAdapter(), MoveRequest(xyz=[0.2, 0.0, 0.0], max_steps=2)
    )
    assert budget.reached is False and budget.status == "not_reached"

    ended = run_move_to(
        spec, FakeServoAdapter(done_after=1), MoveRequest(xyz=[0.2, 0.0, 0.0])
    )
    assert ended.reached is False and ended.status == "episode_ended"

    already_done = FakeServoAdapter(done_after=0)
    pre_ended = run_move_to(spec, already_done, MoveRequest(xyz=[0.2, 0.0, 0.0]))
    assert pre_ended.reached is False and pre_ended.status == "episode_ended"
    assert pre_ended.steps_used == 0 and already_done.steps == 0

    # L2 step norm caps Euclidean step length along diagonals instead of per-axis.
    l2_adapter = FakeServoAdapter()
    run_move_to(
        MoveToSpec(mode="servo", step_norm="l2", step_clip_m=0.02),
        l2_adapter,
        MoveRequest(xyz=[0.3, 0.4, 0.0], max_steps=1),
    )
    assert float(np.linalg.norm(l2_adapter.step_dxyzs[0])) == pytest.approx(
        0.02, abs=1e-9
    )


def test_planned_executes_downsampled_path_and_checks_arrival() -> None:
    spec = MoveToSpec(
        mode="planned",
        arms=("left", "right"),
        orientation_mode="quat",
        pos_tol_m=0.02,
        rot_tol_rad=0.1,
    )

    adapter = FakePlannedAdapter(plan_length=20)
    ok = run_move_to(
        spec, adapter, MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", substeps=5)
    )
    assert ok.reached is True and ok.status == "reached" and ok.waypoints == 5
    np.testing.assert_allclose(adapter.planned_targets[0][1][3:], [1.0, 0.0, 0.0, 0.0])

    drifted = Pose(
        xyz=np.array([0.2, -0.1, 0.65]), quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0])
    )
    missed = run_move_to(
        spec,
        FakePlannedAdapter(final_pose=drifted),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="right", substeps=4),
    )
    assert missed.steps_used == 4
    assert missed.reached is False and missed.status == "not_reached"

    ended = run_move_to(
        spec,
        FakePlannedAdapter(final_pose=drifted, end_after=2),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="right", substeps=4),
    )
    assert ended.steps_used == 2
    assert ended.reached is False and ended.status == "episode_ended"

    failed_exec = run_move_to(
        spec,
        FakePlannedAdapter(failed=True),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left"),
    )
    assert failed_exec.reached is False and failed_exec.status == "not_reached"
    assert failed_exec.error == "sync lost"


def test_planned_plan_failed_is_json_safe() -> None:
    spec = MoveToSpec(mode="planned", arms=("left", "right"), orientation_mode="quat")
    adapter = FakePlannedAdapter(plan_status="Failed")

    outcome = run_move_to(spec, adapter, MoveRequest(xyz=[5.0, 5.0, 5.0], arm="left"))

    assert outcome.reached is False and outcome.status == "plan_failed"
    assert outcome.final_xyz is None and outcome.position_error_m is None
    assert adapter.executed_waypoints == []
    json.dumps(asdict(outcome), allow_nan=False)
