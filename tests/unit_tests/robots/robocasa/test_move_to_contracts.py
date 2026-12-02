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

import numpy as np
import pytest

from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robocasa.tool_spec import replay_robocasa_actions


class _FakeRoboCasaEnv:
    """Minimal PandaOmron env with optional 90-deg Z-rotated arm frame."""

    def __init__(self, *, rot_z_90: bool = True) -> None:
        self.rot_z_90 = rot_z_90
        self.actions: list[np.ndarray] = []
        self.eef_pos = np.array([0.0, 0.0, 0.8], dtype=np.float64)
        self.eef_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper_qpos = np.array([0.025, -0.025], dtype=np.float64)

    def step(self, action: np.ndarray):
        arr = np.asarray(action, dtype=np.float64).copy()
        self.actions.append(arr)
        delta = (
            np.array([-arr[1], arr[0], arr[2]], dtype=np.float64)
            if self.rot_z_90
            else arr[:3]
        )
        self.eef_pos = self.eef_pos + delta * 0.05
        # Add passive finger drift so gripper="hold" must actively servo back to target_q.
        self.gripper_qpos[0] = float(
            np.clip(self.gripper_qpos[0] + 0.0003 - arr[6] * 0.004, 0.0, 0.04)
        )
        return {}, 0.0, False, {}


def _make_primitives(env: _FakeRoboCasaEnv) -> RoboCasaPrimitives:
    prim = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
    prim.env = env
    prim._check_cancelled = None
    prim._pos_jac = None
    prim._vla_desync = False
    prim._recording = False
    prim._frames = []
    return prim


def test_robocasa_move_to_jacobian_hold_and_replay() -> None:
    env = _FakeRoboCasaEnv(rot_z_90=True)
    prim = _make_primitives(env)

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

    # replay_robocasa_actions steps 12-D actions and rejects foreign formats.
    replay_env = _FakeRoboCasaEnv(rot_z_90=False)
    replay_robocasa_actions(
        replay_env,
        [
            {"format": "robocasa.action", "data": [0.2, 0.0, 0.0] + [0.0] * 8 + [-1.0]},
            {"format": "robocasa.action", "data": [0.0, 0.4, 0.0] + [0.0] * 8 + [-1.0]},
        ],
    )
    np.testing.assert_allclose(replay_env.eef_pos, [0.01, 0.02, 0.8], atol=1e-9)
    with pytest.raises(ValueError, match="expected 'robocasa.action'"):
        replay_robocasa_actions(
            replay_env, [{"format": "libero.action", "data": [0.0] * 7}]
        )

    # Standalone bind_adapter (used by rpent-tool-eval) calibrates and caches internally.
    from components.tools.move_to import MoveRequest, run_move_to
    from robots.robocasa.tool_spec import ROBOCASA_MOVE_TO_SPEC

    sa_env = _FakeRoboCasaEnv(rot_z_90=True)
    sa_adapter = ROBOCASA_MOVE_TO_SPEC.bind_adapter(env=sa_env)
    sa_out = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        sa_adapter,
        MoveRequest(xyz=[0.08, -0.06, 0.84], gripper="hold", max_steps=40),
    )
    assert sa_out.reached is True and sa_env.actions[9][2] < 0.0
    steps_after_first = len(sa_env.actions)
    sa_out2 = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        sa_adapter,
        MoveRequest(xyz=[0.10, -0.06, 0.84], gripper=-1.0, max_steps=10),
    )
    assert sa_out2.reached is True
    assert len(sa_env.actions) - steps_after_first == sa_out2.steps_used

    # Reusing the adapter for gripper="hold" refreshes target_q to the current opening.
    sa_env.gripper_qpos[0] = 0.036
    sa_out3 = run_move_to(
        ROBOCASA_MOVE_TO_SPEC,
        sa_adapter,
        MoveRequest(xyz=[0.14, -0.06, 0.84], gripper="hold", max_steps=15),
    )
    assert sa_out3.reached is True
    assert sa_out3.diagnostics["gripper_qpos"] == pytest.approx(0.036, abs=0.002)

    with pytest.raises(ValueError, match="gripper must be finite"):
        run_move_to(
            ROBOCASA_MOVE_TO_SPEC,
            sa_adapter,
            MoveRequest(xyz=[0.16, -0.06, 0.84], gripper=float("nan"), max_steps=2),
        )
