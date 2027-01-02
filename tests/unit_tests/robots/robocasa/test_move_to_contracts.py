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

"""Offline CPU contracts for RoboCasa Cartesian motion."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robocasa.primitives import RoboCasaPrimitives
from rpent.evaluation import EvalCase, ReplayBundle, run_tool_eval
from rpent.evaluation.motion import get_move_to_eval_spec
from rpent.robots import get_robot_spec
from rpent.tools.toolkit import ToolCancelled


class _FakeRoboCasaEnv:
    """Minimal PandaOmron env with base-frame OSC_POSE position control."""

    terminated = False

    def __init__(
        self, *, base_yaw: float = np.pi / 2, step0_rebound: np.ndarray | None = None
    ) -> None:
        self.actions: list[np.ndarray] = []
        self.resets = 0
        self.eef_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper_qpos = np.array([0.025, -0.025], dtype=np.float64)
        self._step0_rebound = step0_rebound
        self.set_base_yaw(base_yaw)

    def set_base_yaw(self, yaw: float) -> None:
        self.base_quat = Rotation.from_euler("z", yaw).as_quat()
        self.current_raw_obs = {
            "robot0_base_pos": np.zeros(3),
            "robot0_base_quat": self.base_quat,
        }

    def reset(self):
        self.resets += 1
        return {}

    def get_task_language(self):
        return "Move the gripper."

    def check_success(self):
        return False

    def get_task_progress(self):
        return {}

    def get_success_criteria_text(self):
        return "Move the gripper to the target."

    def render_camera(self, camera_name, height=16, width=16, *, depth):
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        return (rgb, np.ones((height, width))) if depth else rgb

    def world_map(self, camera_name):
        return np.zeros((16, 16, 3))

    def get_camera_meta(self, camera_name):
        return {"camera": camera_name}

    def step(self, action: np.ndarray):
        arr = np.asarray(action, dtype=np.float64).copy()
        self.actions.append(arr)
        base_rot = Rotation.from_quat(self.base_quat).as_matrix()
        delta = base_rot @ (arr[:3] * 0.015)
        if len(self.actions) == 1 and self._step0_rebound is not None:
            delta = delta + self._step0_rebound
        self.eef_pos = self.eef_pos + delta
        # Add passive finger drift so gripper="hold" must actively servo back to target_q.
        self.gripper_qpos[0] = float(
            np.clip(self.gripper_qpos[0] + 0.0003 - arr[6] * 0.004, 0.0, 0.04)
        )
        return {}, 0.0, False, {}


def test_runner_restores_each_robocasa_prefix_with_one_reset(tmp_path):
    envs = []

    def init_runtime(args, workdir, _events, components):
        assert components == {"env"} and args.seed == 7
        env = _FakeRoboCasaEnv(base_yaw=0)
        envs.append(env)
        return [], {"env_client": env, "workdir": workdir, "hi_res": None}

    cases = tuple(
        EvalCase(
            case_id=f"move-{direction}",
            episode_id="kitchen",
            prefix_actions=(
                {"format": "robocasa.action", "data": [direction] + [0] * 11},
            ),
            expected={"before_xyz": [direction * 0.015, 0, 0.8]},
            tool_args={"xyz": [direction * 0.030, 0, 0.8]},
        )
        for direction in (1, -1)
    )
    invalid = EvalCase("invalid", {"xyz": [0, 0, 0.8], "max_steps": True}, "kitchen")
    report = run_tool_eval(
        get_move_to_eval_spec(),
        ReplayBundle(
            "move_to",
            "robocasa",
            {"kitchen": {"env_config": {"seed": 7}}},
            (invalid, *cases),
        ),
        robot_spec=replace(get_robot_spec("robocasa"), init_runtime=init_runtime),
        args=Namespace(seed=0),
        log_dir=tmp_path,
    )

    assert [env.resets for env in envs] == [1, 1, 1]
    assert report.failure_breakdown == {"exception:ToolValidationError": 1}
    assert report.cases[0].details["error"] == "bad arguments for move_to"
    assert any(
        error["loc"] == ["max_steps"] for error in report.cases[0].details["errors"]
    )
    assert not envs[0].actions
    assert report.succeeded == 2
    for env, case in zip(envs[1:], report.cases[1:], strict=True):
        assert not {"state", "images", "log"}.intersection(case.details)
        assert case.metrics["replay_before_error_m"] == pytest.approx(0)
        assert case.metrics["position_error_m"] == pytest.approx(0)
        assert case.metrics["steps_used"] == 1
        assert len(env.actions) == 2 and env.actions[-1][6] == pytest.approx(0)


@pytest.mark.parametrize("cancel_after", [0, 1])
def test_move_to_checks_cancellation_before_each_step(
    tmp_path: Path, cancel_after: int
) -> None:
    env = _FakeRoboCasaEnv()

    def check_cancelled() -> None:
        if len(env.actions) == cancel_after:
            raise ToolCancelled("move cancelled")

    prim = RoboCasaPrimitives(
        env, str(tmp_path), False, check_cancelled=check_cancelled
    )
    with pytest.raises(ToolCancelled, match="move cancelled"):
        prim.move_to([0.2, 0, 0.8], max_steps=4)
    assert len(env.actions) == cancel_after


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


@pytest.mark.parametrize(
    "rpy",
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, np.pi / 2),
        (0.0, 0.0, -2.4),
        (0.15, -0.25, 1.3),
        (-0.4, 0.3, -1.9),
    ],
)
def test_robocasa_base_yaw_matches_scipy_xyz_euler(
    tmp_path: Path, rpy: tuple[float, float, float]
) -> None:
    env = _FakeRoboCasaEnv()
    quat = Rotation.from_euler("xyz", rpy).as_quat()
    env.current_raw_obs = {"robot0_base_quat": quat}
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)
    expected = float(Rotation.from_quat(quat).as_euler("xyz")[2])
    assert prim._yaw() == pytest.approx(expected, abs=1e-12)
