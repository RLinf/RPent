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

from components.tools.move_to import MoveRequest, run_move_to
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robocasa.tool_spec import ROBOCASA_MOVE_TO_SPEC


class _FakeRoboCasaEnv:
    """Minimal PandaOmron env with a 90-deg Z-rotated arm frame."""

    def __init__(self) -> None:
        self.actions: list[np.ndarray] = []
        self.eef_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper_qpos = np.array([0.025, -0.025], dtype=np.float64)

    def reset(self):
        return {}

    def step(self, action: np.ndarray):
        arr = np.asarray(action, dtype=np.float64).copy()
        self.actions.append(arr)
        delta = np.array([-arr[1], arr[0], arr[2]], dtype=np.float64)
        self.eef_pos = self.eef_pos + delta * 0.05
        # Add passive finger drift so gripper="hold" must actively servo back to target_q.
        self.gripper_qpos[0] = float(
            np.clip(self.gripper_qpos[0] + 0.0003 - arr[6] * 0.004, 0.0, 0.04)
        )
        return {}, 0.0, False, {}


def test_robocasa_move_to_jacobian_hold_and_standalone_adapter(tmp_path: Path) -> None:
    env = _FakeRoboCasaEnv()
    prim = RoboCasaPrimitives(env, str(tmp_path), False, None)
    prim._vla_desync = False

    # First call calibrates the rotated Jacobian and converges with carry-safe hold.
    res = prim.move_to([0.08, -0.06, 0.84], gripper="hold", max_steps=40).data
    assert prim._vla_desync is True and prim._pos_jac is not None
    # Calibration (9 steps) lands at z=0.86 above target_z=0.84; step 0 must step down.
    assert env.actions[9][2] < 0.0
    assert len(env.actions) == 9 + res["steps"]
    assert res["ok"] is True and res["reached"] is True
    assert res["move_status"] == "reached" and res["final_dist"] < 0.012
    assert res["gripper_qpos"] == pytest.approx(0.025, abs=0.002)

    # Cached Jacobian is reused without recalibrating; budget miss reports not_reached.
    steps_before = len(env.actions)
    res2 = prim.move_to([0.10, -0.06, 0.84], gripper=-1.0, max_steps=10).data
    assert res2["ok"] is True and len(env.actions) - steps_before == res2["steps"]

    miss = prim.move_to([1.0, 1.0, 0.84], max_steps=2).data
    assert miss["ok"] is False and miss["reached"] is False
    assert miss["move_status"] == "not_reached" and miss["steps"] == 2

    # Standalone bind_adapter (used by rpent-tool-eval) calibrates and converges.
    sa_env = _FakeRoboCasaEnv()
    sa_out = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        ROBOCASA_MOVE_TO_SPEC.bind_adapter(env=sa_env),
        MoveRequest(xyz=[0.08, -0.06, 0.84], gripper="hold", max_steps=40),
    )
    assert sa_out.reached is True and sa_env.actions[9][2] < 0.0
