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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.move_to import (
    ExecutionFeedback,
    MoveRequest,
    MoveToSpec,
    PlanResult,
    Pose,
    run_move_to,
)
from components.tools.move_to.orientation import (
    quat_angle_rad,
    quat_to_rotmat,
    to_wxyz,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)


class _FakeServoAdapter:
    def __init__(self, *, yaw: float = 0.0, done_after: int | None = None) -> None:
        self.xyz = np.zeros(3, dtype=np.float64)
        self.yaw = yaw
        self.done_after = done_after
        self.steps = 0
        self.prepare_calls = 0
        self.orientation_reads = 0
        self.step_dxyzs: list[np.ndarray] = []

    def prepare(self, *, gripper: float | str | None) -> None:
        del gripper
        self.prepare_calls += 1

    def get_position(self) -> np.ndarray:
        return self.xyz.copy()

    def get_orientation(self) -> np.ndarray:
        self.orientation_reads += 1
        return (
            Rotation.from_euler("z", self.yaw) * Rotation.from_euler("x", np.pi)
        ).as_quat()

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


class _FakePlannedAdapter:
    def __init__(
        self,
        *,
        final_pose: Pose | None = None,
        plan_status: str = "Success",
        end_after: int | None = None,
        fail_feedback: bool = False,
        cancelled: bool = False,
    ) -> None:
        self.pose = Pose(
            xyz=np.array([0.0, 0.0, 0.5]),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.final_pose = final_pose
        self.plan_status = plan_status
        self.end_after = end_after
        self.fail_feedback = fail_feedback
        self.cancelled = cancelled
        self._executed = False
        self.cancel_checks = 0
        self.planned_targets: list[tuple[str, np.ndarray]] = []
        self.executed_waypoints: list[np.ndarray] = []

    def get_pose(self, arm: str) -> Pose:
        del arm
        if self.fail_feedback and self._executed:
            raise ConnectionError("feedback read lost")
        return self.pose

    def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
        self.planned_targets.append((arm, target_pose_wxyz.copy()))
        if self.plan_status != "Success":
            return PlanResult(status=self.plan_status, path=None, reason="unreachable")
        path = np.linspace(0.0, 1.0, 20)[:, None] * np.ones((1, 6))
        return PlanResult(status="Success", path=path)

    def execute_path(
        self,
        arm: str,
        waypoints: np.ndarray,
        *,
        gripper: float | str | None,
    ) -> ExecutionFeedback:
        del arm, gripper
        self._executed = True
        self.executed_waypoints.append(waypoints.copy())
        target = self.planned_targets[-1][1]
        self.pose = self.final_pose or Pose(
            xyz=target[:3].copy(), quat_wxyz=target[3:].copy()
        )
        executed = (
            min(len(waypoints), self.end_after)
            if self.end_after is not None
            else len(waypoints)
        )
        return ExecutionFeedback(
            requested_steps=len(waypoints),
            executed_steps=executed,
            episode_ended=self.end_after is not None,
            cancelled=self.cancelled,
        )

    def check_cancelled(self) -> None:
        self.cancel_checks += 1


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


def test_servo_converges_and_reports_unfinished_outcomes() -> None:
    spec = MoveToSpec(mode="servo", quat_order="xyzw", orientation_mode="yaw")

    pos_only = _FakeServoAdapter()
    ok = run_move_to(spec, pos_only, MoveRequest(xyz=[0.05, 0.0, 0.0]))
    assert ok.reached is True and ok.status == "reached"
    assert ok.yaw_error_rad is None and pos_only.orientation_reads == 0

    yaw_ok = run_move_to(
        spec,
        _FakeServoAdapter(yaw=np.pi - 0.03),
        MoveRequest(xyz=[0.0, 0.0, 0.0], target_yaw=-np.pi + 0.03),
    )
    assert yaw_ok.reached is True and yaw_ok.steps_used == 1

    budget = run_move_to(
        spec, _FakeServoAdapter(), MoveRequest(xyz=[0.2, 0.0, 0.0], max_steps=2)
    )
    assert budget.reached is False and budget.status == "not_reached"

    ended = run_move_to(
        spec, _FakeServoAdapter(done_after=1), MoveRequest(xyz=[0.2, 0.0, 0.0])
    )
    assert ended.reached is False and ended.status == "episode_ended"

    already_done = _FakeServoAdapter(done_after=0)
    pre_ended = run_move_to(spec, already_done, MoveRequest(xyz=[0.2, 0.0, 0.0]))
    assert pre_ended.reached is False and pre_ended.status == "episode_ended"
    assert pre_ended.steps_used == 0
    assert already_done.steps == 0 and already_done.prepare_calls == 0

    l2_adapter = _FakeServoAdapter()
    run_move_to(
        MoveToSpec(mode="servo", step_norm="l2", step_clip_m=0.02),
        l2_adapter,
        MoveRequest(xyz=[0.3, 0.4, 0.0], max_steps=1),
    )
    assert float(np.linalg.norm(l2_adapter.step_dxyzs[0])) == pytest.approx(
        0.02, abs=1e-9
    )

    with pytest.raises(ValueError, match="target_yaw is not supported"):
        run_move_to(
            MoveToSpec(mode="servo", orientation_mode="none"),
            _FakeServoAdapter(),
            MoveRequest(xyz=[0.0, 0.0, 0.0], target_yaw=0.2),
        )
    with pytest.raises(ValueError, match="quat_wxyz is not supported"):
        run_move_to(
            spec,
            _FakeServoAdapter(),
            MoveRequest(xyz=[0.0, 0.0, 0.0], quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
        )
    for bad_yaw in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target_yaw must be finite"):
            run_move_to(
                spec,
                _FakeServoAdapter(),
                MoveRequest(xyz=[0.0, 0.0, 0.0], target_yaw=bad_yaw),
            )
    for field_name, kwargs in (
        ("arm", {"arm": "left"}),
        ("substeps", {"substeps": 5}),
    ):
        with pytest.raises(ValueError, match=f"{field_name} is not supported"):
            run_move_to(
                spec, _FakeServoAdapter(), MoveRequest(xyz=[0.0, 0.0, 0.0], **kwargs)
            )
    with pytest.raises(ValueError, match="quat_wxyz is not supported"):
        run_move_to(
            MoveToSpec(mode="servo", orientation_mode="quat"),
            _FakeServoAdapter(),
            MoveRequest(xyz=[0.0, 0.0, 0.0], quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
        )


def test_planned_executes_downsampled_path_and_handles_failures() -> None:
    spec = MoveToSpec(
        mode="planned",
        arms=("left", "right"),
        orientation_mode="quat",
        pos_tol_m=0.02,
        rot_tol_rad=0.1,
    )

    adapter = _FakePlannedAdapter()
    ok = run_move_to(
        spec, adapter, MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", substeps=5)
    )
    assert ok.reached is True and ok.status == "reached" and ok.waypoints == 5
    assert adapter.cancel_checks == 3
    np.testing.assert_allclose(adapter.planned_targets[0][1][3:], [1.0, 0.0, 0.0, 0.0])

    drifted = Pose(
        xyz=np.array([0.2, -0.1, 0.65]), quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0])
    )
    missed = run_move_to(
        spec,
        _FakePlannedAdapter(final_pose=drifted),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="right", substeps=4),
    )
    assert missed.status == "not_reached" and missed.steps_used == 4

    ended = run_move_to(
        spec,
        _FakePlannedAdapter(final_pose=drifted, end_after=2),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="right", substeps=4),
    )
    assert ended.status == "episode_ended" and ended.steps_used == 2

    no_fb = run_move_to(
        spec,
        _FakePlannedAdapter(fail_feedback=True),
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", substeps=3),
    )
    assert no_fb.reached is False and no_fb.steps_used == 3
    assert no_fb.diagnostics["feedback_error"] == "feedback read lost"

    plan_fail_adapter = _FakePlannedAdapter(plan_status="Failed")
    plan_failed = run_move_to(
        spec, plan_fail_adapter, MoveRequest(xyz=[5.0, 5.0, 5.0], arm="left")
    )
    assert plan_failed.status == "plan_failed" and plan_failed.final_xyz is None
    assert plan_fail_adapter.executed_waypoints == []

    cancelled_adapter = _FakePlannedAdapter(cancelled=True)
    cancelled_out = run_move_to(
        spec,
        cancelled_adapter,
        MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", substeps=3),
    )
    assert cancelled_out.reached is False and cancelled_out.status == "not_reached"
    assert cancelled_adapter.cancel_checks == 2

    for field_name, kwargs in (
        ("max_steps", {"max_steps": 10}),
        ("step_clip_m", {"step_clip_m": 0.02}),
        ("yaw_step_clip_rad", {"yaw_step_clip_rad": 0.1}),
        ("action_scale", {"action_scale": 0.05}),
    ):
        with pytest.raises(ValueError, match=f"{field_name} is not supported"):
            run_move_to(
                spec,
                _FakePlannedAdapter(),
                MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", **kwargs),
            )
    with pytest.raises(ValueError, match="target_yaw is not supported"):
        run_move_to(
            MoveToSpec(mode="planned", arms=("left", "right"), orientation_mode="yaw"),
            _FakePlannedAdapter(),
            MoveRequest(xyz=[0.2, -0.1, 0.6], arm="left", target_yaw=0.2),
        )
