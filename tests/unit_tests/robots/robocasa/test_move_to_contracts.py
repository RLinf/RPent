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

"""Offline CPU contracts for RoboCasa motion primitives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robocasa.primitives import RoboCasaPrimitives


class _FakeRoboCasaEnv:
    """PandaOmron with independent mobile base, controller and TCP frames."""

    def __init__(
        self, *, base_yaw: float = np.pi / 2, step0_rebound: np.ndarray | None = None
    ) -> None:
        self.actions: list[np.ndarray] = []
        self.eef_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.tcp_rotation = Rotation.from_euler("y", 0.4)
        self.arm_frame = Rotation.from_euler("z", np.pi / 2)
        self.output_max = np.array([0.04] * 3 + [0.4] * 3)
        self.arm_reads = 0
        self.gripper_qpos = np.array([0.025, -0.025], dtype=np.float64)
        self.base_pos = np.zeros(3)
        self.forward_step = 0.01
        self.stop_after: int | None = None
        self._step0_rebound = step0_rebound
        self.set_base_yaw(base_yaw)

    def set_base_yaw(self, yaw: float) -> None:
        self.base_quat = Rotation.from_euler("z", yaw).as_quat()

    @property
    def current_raw_obs(self):
        return {"robot0_base_pos": self.base_pos, "robot0_base_quat": self.base_quat}

    @property
    def motion_stopped(self):
        return self.stop_after is not None and len(self.actions) >= self.stop_after

    def reset(self):
        self.actions.clear()
        self.base_pos.fill(0)
        return self.current_raw_obs

    def _arm_pose(self):
        return {
            "tcp_pos": self.eef_pos.tolist(),
            "tcp_ori": self.tcp_rotation.as_matrix().tolist(),
            "origin_ori": self.arm_frame.as_matrix().tolist(),
        }

    def get_arm_control_state(self):
        self.arm_reads += 1
        return {"pose": self._arm_pose(), "output_max": self.output_max.tolist()}

    def step(self, action: np.ndarray, *, motion_feedback=False, pose_feedback=False):
        arr = np.asarray(action, dtype=np.float64).copy()
        self.actions.append(arr)
        base_rot = Rotation.from_quat(self.base_quat).as_matrix()
        self.base_pos += base_rot[:, 0] * arr[7] * self.forward_step
        if pose_feedback:
            assert motion_feedback
            command = arr[:6] * self.output_max
            delta = self.arm_frame.apply(command[:3])
            twist = self.arm_frame.apply(command[3:])
            self.tcp_rotation = Rotation.from_rotvec(twist) * self.tcp_rotation
        else:
            delta = base_rot @ (arr[:3] * 0.015)
        if len(self.actions) == 1 and self._step0_rebound is not None:
            delta = delta + self._step0_rebound
        self.eef_pos = self.eef_pos + delta
        # Add passive finger drift so gripper="hold" must actively servo back to target_q.
        self.gripper_qpos[0] = float(
            np.clip(self.gripper_qpos[0] + 0.0003 - arr[6] * 0.004, 0.0, 0.04)
        )
        info = {"arm_pose": self._arm_pose()} if pose_feedback else {}
        return self.current_raw_obs, 0.0, self.motion_stopped, info


def test_robocasa_move_to_tracks_live_base_orientation_without_probing(
    tmp_path: Path,
) -> None:
    env = _FakeRoboCasaEnv(
        base_yaw=np.pi / 2,
        step0_rebound=np.array([-0.04, 0.03, 0.0], dtype=np.float64),
    )
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)
    prim._vla_desync = False

    # Converges with zero probing steps despite rotated base and step-0 rebound.
    res = prim.move_to([0.08, -0.06, 0.84], gripper="hold", max_steps=40).data
    assert prim._vla_desync is True
    assert len(env.actions) == res["steps"]
    assert res["ok"] is True and res["reached"] is True
    assert res["move_status"] == "reached" and res["final_dist"] < 0.012
    assert res["gripper_qpos"] == pytest.approx(0.025, abs=0.002)

    # Rotating the base mid-episode (as move_base / rldx_skill do) requires no cache reset.
    env.set_base_yaw(-1.1)
    steps_before = len(env.actions)
    delta_res = prim.move_delta([0.05, 0.07, -0.03], gripper=-1.0, max_steps=20).data
    assert delta_res["ok"] is True and delta_res["reached"] is True
    assert len(env.actions) - steps_before == delta_res["steps"]
    assert all(action[6] == -1.0 for action in env.actions[steps_before:])
    np.testing.assert_allclose(env.eef_pos, [0.13, 0.01, 0.81], atol=0.012)

    miss = prim.move_to([1.0, 1.0, 0.84], max_steps=2).data
    assert miss["ok"] is False and miss["reached"] is False
    assert miss["move_status"] == "not_reached" and miss["steps"] == 2


def test_move_to_holds_current_width_and_reaches_on_last_step(
    tmp_path: Path,
) -> None:
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)

    for target_x, opening in [(0.015, 0.025), (0.030, 0.036)]:
        env.gripper_qpos[0] = opening
        before = len(env.actions)
        result = prim.move_to([target_x, 0, 0.8], gripper="hold", max_steps=1).data
        assert result["steps"] == len(env.actions) - before == 1
        assert result["ok"] and result["reached"] and result["move_status"] == "reached"
        np.testing.assert_allclose(env.eef_pos, [target_x, 0, 0.8], atol=1e-8)
        assert env.actions[-1][6] == pytest.approx(0.0)
        assert result["gripper_qpos"] == pytest.approx(opening, abs=0.002)


def test_move_to_limits_world_displacement_before_base_frame_scaling(
    tmp_path: Path,
) -> None:
    env = _FakeRoboCasaEnv(base_yaw=np.pi / 2)
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)
    prim.move_to([0.03, 0.04, 0.8], step_clip=0.01, max_steps=1)
    np.testing.assert_allclose(env.eef_pos, [0.006, 0.008, 0.8])


def test_move_to_names_invalid_step_clip(tmp_path: Path) -> None:
    prim = RoboCasaPrimitives(_FakeRoboCasaEnv(), str(tmp_path), False, None)
    with pytest.raises(ValueError, match=r"^step_clip\b"):
        prim.move_to([0, 0, 0.8], step_clip=0)


@pytest.mark.parametrize("gripper", [float("nan"), float("inf")])
@pytest.mark.parametrize("target_x,max_steps", [(0.05, 1), (0.0, 1), (0.05, 0)])
def test_invalid_move_to_gripper_sends_no_action(
    tmp_path: Path, gripper: float, target_x: float, max_steps: int
) -> None:
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)
    with pytest.raises(ValueError, match="gripper must be finite"):
        prim.move_to([target_x, 0, 0.8], gripper=gripper, max_steps=max_steps)
    assert not env.actions


def test_move_delta_accepts_tighter_tolerance_for_small_adjustments(tmp_path: Path):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    prim._vla_desync = False
    delta = [0.005, 0, 0]
    original = prim.move_delta(delta, "hold", 0.02, 80).data
    assert original["ok"] and original["steps"] == 0
    assert original["final_dist"] == pytest.approx(0.005)
    assert not prim._vla_desync

    env.stop_after = 1
    fine = prim.move_delta(delta, step_clip=0.008, max_steps=120, tol=0.003).data
    assert fine["reached"] and fine["episode_terminal"]
    assert fine["steps"] == len(env.actions) == 1
    np.testing.assert_allclose(fine["eef"], [0.005, 0, 0.8], atol=1e-8)
    assert prim._vla_desync
    assert env.arm_reads == 0 and "orientation_error_rad" not in fine


def test_move_delta_rotates_about_world_axis_and_corrects_drift(tmp_path: Path):
    env = _FakeRoboCasaEnv(base_yaw=0, step0_rebound=np.array([0.004, 0, 0]))
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    target = Rotation.from_euler("x", 0.06) * env.tcp_rotation
    env.stop_after = 2
    result = prim.move_delta(
        rotation_vector_world=[0.06, 0, 0], ori_tol=0.01, tol=0.001, max_steps=2
    ).data

    assert result["ok"] and result["reached"] and result["episode_terminal"]
    assert result["move_status"] == "reached"
    assert result["steps"] == len(env.actions) == 2 and env.arm_reads == 1
    np.testing.assert_allclose(env.actions[0][:6], [0, 0, 0, 0, -0.15, 0], atol=1e-12)
    np.testing.assert_allclose(env.actions[1][:6], [0, 0.1, 0, 0, 0, 0], atol=1e-12)
    assert env.actions[0][6] == 0 and env.actions[1][6] > 0
    np.testing.assert_allclose(result["eef"], [0, 0, 0.8], atol=1e-12)
    assert result["final_dist"] < 1e-12 and result["orientation_error_rad"] < 1e-12
    measured = Rotation.from_quat(result["target_quaternion_xyzw"])
    assert (measured * target.inv()).magnitude() < 1e-12
    assert (env.tcp_rotation * target.inv()).magnitude() < 1e-12


def test_move_delta_tracks_both_errors_and_limits_native_commands(tmp_path: Path):
    env = _FakeRoboCasaEnv(base_yaw=0)
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    result = prim.move_delta(
        [0.006, 0.008, 0],
        0,
        0.005,
        2,
        tol=0.001,
        rotation_vector_world=[0.20, -0.16, 0.12],
        ori_tol=0.01,
    ).data
    assert not result["ok"] and result["move_status"] == "not_reached"
    assert result["steps"] == 2 and result["final_dist"] < 0.001
    assert result["orientation_error_rad"] > 0.01
    np.testing.assert_allclose(env.actions[0][:6], [0.1, -0.075, 0, -0.2, -0.2, 0.2])
    for action in env.actions:
        np.testing.assert_array_equal(action[6:], [0, 0, 0, 0, 0, -1])


@pytest.mark.parametrize(
    ("angle", "budget", "stop_after", "status"),
    [
        (0.04, 1, None, "reached"),
        (0.1, 0, None, "not_reached"),
        (0.1, 1, 0, "episode_ended"),
    ],
)
def test_move_delta_zero_steps(tmp_path, angle, budget, stop_after, status):
    env = _FakeRoboCasaEnv()
    env.stop_after = stop_after
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    prim._vla_desync = False
    result = prim.move_delta(rotation_vector_world=[0, 0, angle], max_steps=budget).data
    assert result["move_status"] == status
    assert result["orientation_error_rad"] == pytest.approx(angle)
    assert result["steps"] == 0 and not env.actions and not prim._vla_desync


@pytest.mark.parametrize(
    "arguments",
    [
        {"dxyz": [1]},
        {"rotation_vector_world": [1, 2]},
        {"rotation_vector_world": [0, np.nan, 0]},
        {"ori_tol": 0},
        {"step_clip": 0},
        {"tol": np.inf},
        {"max_steps": -1},
        {"gripper": np.inf},
    ],
)
def test_invalid_move_delta_pose_never_steps(tmp_path, arguments):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    with pytest.raises(ValueError):
        prim.move_delta(**{"rotation_vector_world": [0.1, 0, 0], **arguments})
    assert not env.actions


def test_move_delta_requires_a_target_and_pairs_ori_tol_with_rotation(tmp_path):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    assert "error" in prim.move_delta().data
    assert "error" in prim.move_delta([0.1, 0, 0], ori_tol=0.01).data
    assert not env.actions and not env.arm_reads
    result = prim.move_delta([0.012, 0, 0], rotation_vector_world=[0, 0, 0]).data
    assert result["reached"] and result["steps"] == 0 and env.arm_reads == 1


def test_zero_rotation_corrects_orientation_drift_during_translation(tmp_path: Path):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    start = env.tcp_rotation
    step = env.step

    def step_with_drift(action, **kwargs):
        if not env.actions:
            env.tcp_rotation = Rotation.from_euler("z", 0.06) * start
        return step(action, **kwargs)

    env.step = step_with_drift
    result = prim.move_delta(
        [0, 0, 0.02], rotation_vector_world=[0, 0, 0], ori_tol=0.01
    ).data
    assert result["reached"] and result["steps"] == 2
    assert env.actions[1][5] == pytest.approx(-0.15)
    assert (env.tcp_rotation * start.inv()).magnitude() < 1e-12


@pytest.mark.parametrize("stop_after", [2, 5])
def test_gripper_counts_executed_steps_until_episode_end(
    tmp_path: Path, stop_after: int
):
    env = _FakeRoboCasaEnv()
    env.stop_after = stop_after
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    result = prim.release(steps=5).data
    assert result["requested_steps"] == 5
    assert result["steps"] == len(env.actions) == stop_after
    assert result["ok"] == result["completed"] == (stop_after == 5)
    assert result["episode_terminal"] and result["stop_reason"] == "episode_terminal"
    assert result["gripper_qpos"] == env.gripper_qpos.tolist()
    assert all(a[6] == -1 and a[11] == -1 for a in env.actions)
    assert prim.set_gripper().data["steps"] == 0
    assert prim.move_delta([0.1, 0, 0]).data["move_status"] == "episode_ended"
    assert prim.navigate_to([1, 0]).data["control_steps"] == 0
    assert len(env.actions) == stop_after


@pytest.mark.parametrize("motion", ["move_base", "rotate_pitch"])
@pytest.mark.parametrize("stop_after", [None, 0, 2, 5])
def test_base_and_pitch_report_executed_steps(
    tmp_path: Path, motion: str, stop_after: int | None
):
    env = _FakeRoboCasaEnv(base_yaw=0)
    env.stop_after = stop_after
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    prim._vla_desync = False
    used = 5 if stop_after is None else stop_after

    if motion == "move_base":
        result = prim.move_base(forward=0.4, lateral=-0.2, turn=0.1, steps=5).data
        assert result["base_pos"] == pytest.approx([used * 0.004, 0, 0])
        assert result["base_moved"] == pytest.approx(result["base_pos"])
        for action in env.actions:
            np.testing.assert_allclose(action[7:], [0.4, -0.2, 0.1, 0, 1])
        if used >= 2:
            assert env.actions[0][6] == 0 and env.actions[1][6] > 0
    else:
        result = prim.rotate_pitch(target_pitch=-0.5, gripper=-1, n=5).data
        assert result["eef"] == env.eef_pos.tolist()
        for action in env.actions:
            np.testing.assert_allclose(
                action, [0, 0, 0, -0.2, 0, 0, -1, 0, 0, 0, 0, -1]
            )

    assert result["requested_steps"] == 5
    assert result["steps"] == len(env.actions) == used
    assert result["ok"] == result["completed"] == (used == 5)
    assert result["episode_terminal"] == (stop_after is not None)
    assert result["stop_reason"] == (
        "completed" if stop_after is None else "episode_terminal"
    )
    assert prim._vla_desync == (used > 0)


def test_set_gripper_preserves_command_and_rejects_invalid_steps(tmp_path: Path):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    with pytest.raises(ValueError, match="steps"):
        prim.set_gripper(steps=0)
    with pytest.raises(ValueError, match="gripper"):
        prim.set_gripper(float("nan"))
    assert not env.actions
    result = prim.set_gripper().data
    assert result["steps"] == result["requested_steps"] == 10
    assert result["completed"] and result["stop_reason"] == "completed"
    assert all(a[6] == 1 for a in env.actions)
    prim.set_gripper(0, 1)
    assert env.actions[-1][6] == 0


@pytest.mark.parametrize(
    ("stop_after", "stage"), [(2, "open"), (4, "open"), (5, "close"), (18, "close")]
)
def test_scripted_grasp_stops_at_interrupted_stage(
    tmp_path: Path, stop_after: int, stage: str
):
    env = _FakeRoboCasaEnv()
    env.stop_after = stop_after
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    result = prim.scripted_grasp([0, 0, 0.8], approach_z=0).data
    assert not result["ok"] and result["stage"] == stage
    assert result["episode_terminal"] and len(env.actions) == stop_after


@pytest.mark.parametrize("stop_after", [None, 8])
def test_navigate_to_measures_last_step_and_tracks_calibration(
    tmp_path: Path, stop_after: int | None
):
    env = _FakeRoboCasaEnv(base_yaw=0)
    env.stop_after = stop_after
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    result = prim.navigate_to([0.08, 0], tol=0.001, max_steps=2).data
    assert result["ok"] and not result["stuck"]
    assert result["stop_reason"] == (
        "episode_terminal" if stop_after else "goal_reached"
    )
    assert result["steps"] == 2 and result["calibration_controls"] == 6
    assert result["control_steps"] == len(env.actions) == 8
    assert result["start_pos"] == pytest.approx([0.06, 0])
    assert result["base_pos"] == pytest.approx([0.08, 0, 0])
    assert result["moved"] == pytest.approx(0.02)
    assert result["final_dist"] < 0.001
    assert env.actions[0][6] == 0 and env.actions[1][6] > 0


def test_navigation_stops_when_calibration_reaches_the_target(tmp_path: Path):
    env = _FakeRoboCasaEnv(base_yaw=0)
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    result = prim.navigate_to([0.03, 0], tol=0.001, max_steps=2).data
    assert result["ok"] and result["steps"] == 0
    assert (
        result["calibration_controls"]
        == result["control_steps"]
        == len(env.actions)
        == 3
    )
    assert result["base_pos"] == pytest.approx([0.03, 0, 0])


def test_navigate_to_retries_blocked_calibration_and_resets_it(tmp_path: Path):
    env = _FakeRoboCasaEnv(base_yaw=0)
    prim = RoboCasaPrimitives(env, str(tmp_path), False, allow_reset=True)
    env.forward_step = 0.0
    blocked = prim.navigate_to([0.2, 0], tol=0.2, max_steps=1).data
    assert not blocked["ok"] and blocked["stuck"]
    assert blocked["stop_reason"] == "control_budget_exhausted"
    assert blocked["control_steps"] == 7
    env.forward_step = 0.01
    retry = prim.navigate_to([0.07, 0], tol=0.001, max_steps=1).data
    assert retry["ok"] and retry["calibration_controls"] == 6
    cached = prim.navigate_to([0.08, 0], tol=0.001, max_steps=1).data
    assert cached["ok"] and cached["control_steps"] == 1
    prim.reset()
    assert prim.navigate_to([1, 0], max_steps=1).data["calibration_controls"] == 6


def test_navigate_to_skips_unnecessary_probes_and_stops_during_calibration(
    tmp_path: Path,
):
    env = _FakeRoboCasaEnv(base_yaw=0)
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    assert prim.navigate_to([0, 0], tol=0.001).data["ok"]
    no_budget = prim.navigate_to([1, 0], max_steps=0).data
    assert not no_budget["ok"] and not no_budget["stuck"]
    assert no_budget["control_steps"] == 0 and not env.actions

    env.stop_after = 2
    result = prim.navigate_to([1, 0]).data
    assert not result["ok"] and not result["stuck"]
    assert result["steps"] == 0 and result["episode_terminal"]
    assert (
        result["calibration_controls"]
        == result["control_steps"]
        == len(env.actions)
        == 2
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"xy": [np.nan, 0]},
        {"xy": [1, 0], "tol": 0},
        {"xy": [1, 0], "max_steps": -1},
        {"xy": [1, 0], "gripper": np.inf},
    ],
)
def test_invalid_navigation_does_not_probe(tmp_path: Path, arguments: dict):
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False)
    with pytest.raises(ValueError):
        prim.navigate_to(**arguments)
    assert not env.actions


@pytest.mark.parametrize("motion", ["navigate_to", "move_delta"])
def test_motion_cancellation_stops_before_next_step(tmp_path: Path, motion: str):
    env = _FakeRoboCasaEnv()

    def cancel_after_one_step():
        if env.actions:
            raise InterruptedError

    prim = RoboCasaPrimitives(
        env, str(tmp_path), False, check_cancelled=cancel_after_one_step
    )
    with pytest.raises(InterruptedError):
        if motion == "move_delta":
            prim.move_delta(rotation_vector_world=[0.2, 0, 0])
        else:
            prim.navigate_to([1, 0])
    assert len(env.actions) == 1
