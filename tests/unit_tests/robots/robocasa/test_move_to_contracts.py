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

"""Offline CPU contracts for RoboCasa ``move_to`` and declarative tool specs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.move_to import MoveRequest, run_move_to
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robocasa.robot_spec import replay_robocasa_actions
from robots.robocasa.tool_spec import ROBOCASA_MOVE_TO_SPEC


class _FakeRoboCasaEnv:
    """Minimal PandaOmron env with base-frame OSC_POSE position control."""

    def __init__(
        self, *, base_yaw: float = np.pi / 2, step0_rebound: np.ndarray | None = None
    ) -> None:
        self.actions: list[np.ndarray] = []
        self.eef_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper_qpos = np.array([0.025, -0.025], dtype=np.float64)
        self._step0_rebound = step0_rebound
        self.set_base_yaw(base_yaw)

    def set_base_yaw(self, yaw: float) -> None:
        self.base_quat = Rotation.from_euler("z", yaw).as_quat()

    def reset(self):
        return {}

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
    np.testing.assert_allclose(env.eef_pos, [0.13, 0.01, 0.81], atol=0.012)

    miss = prim.move_to([1.0, 1.0, 0.84], max_steps=2).data
    assert miss["ok"] is False and miss["reached"] is False
    assert miss["move_status"] == "not_reached" and miss["steps"] == 2

    # Standalone bind_adapter (used by rpent-tool-eval) uses the same analytic transform.
    sa_env = _FakeRoboCasaEnv(base_yaw=2.3)
    sa_adapter = ROBOCASA_MOVE_TO_SPEC.bind_adapter(env=sa_env)
    sa_out = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        sa_adapter,
        MoveRequest(xyz=[0.08, -0.06, 0.84], gripper="hold", max_steps=40),
    )
    assert sa_out.reached is True and len(sa_env.actions) == sa_out.steps_used

    # Reusing the adapter for gripper="hold" refreshes target_q to the current opening.
    sa_env.gripper_qpos[0] = 0.036
    sa_out2 = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        sa_adapter,
        MoveRequest(xyz=[0.14, -0.06, 0.84], gripper="hold", max_steps=20),
    )
    assert sa_out2.reached is True
    assert sa_out2.diagnostics["gripper_qpos"] == pytest.approx(0.036, abs=0.002)

    for bad_gripper in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gripper must be finite"):
            run_move_to(
                ROBOCASA_MOVE_TO_SPEC,
                sa_adapter,
                MoveRequest(xyz=[0.20, -0.06, 0.84], gripper=bad_gripper, max_steps=2),
            )


def test_replay_robocasa_actions_steps_and_validates_format() -> None:
    env = _FakeRoboCasaEnv(base_yaw=0.0)
    replay_robocasa_actions(
        env,
        [
            {"format": "robocasa.action", "data": [1.0, 0.0, 0.0] + [0.0] * 8 + [-1.0]},
            {
                "format": "robocasa.action",
                "data": [0.0, -0.5, 0.0] + [0.0] * 8 + [-1.0],
            },
        ],
    )
    assert len(env.actions) == 2
    np.testing.assert_allclose(env.eef_pos, [0.015, -0.0075, 0.8], atol=1e-9)
    with pytest.raises(ValueError, match="expected 'robocasa.action'"):
        replay_robocasa_actions(env, [{"format": "libero.action", "data": [0.0] * 7}])
