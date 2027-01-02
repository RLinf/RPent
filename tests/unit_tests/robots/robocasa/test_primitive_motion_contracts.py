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

"""Offline contracts for RoboCasa motion primitives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from robots.robocasa.primitives import RoboCasaPrimitives


class _FakeNavigationEnv:
    def __init__(
        self, *, initial: Sequence[float], after_step: Sequence[float]
    ) -> None:
        self.current_raw_obs = {
            "robot0_base_pos": np.asarray(initial, dtype=np.float64),
            "robot0_base_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
        }
        self.gripper_qpos = np.asarray([0.04])
        self._after_step = np.asarray(after_step, dtype=np.float64)
        self.actions: list[np.ndarray] = []

    def step(self, action: np.ndarray) -> None:
        self.actions.append(action.copy())
        self.current_raw_obs["robot0_base_pos"] = self._after_step.copy()


def _make_navigation_primitives(env: _FakeNavigationEnv) -> RoboCasaPrimitives:
    primitives = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
    primitives.env = env
    primitives._check_cancelled = None
    primitives._recording = False
    primitives._fwd_offset = 0.0
    primitives._pos_jac = np.eye(3)
    primitives._yaw = lambda: 0.0
    return primitives


def _run_budget_exit(
    *, target: Sequence[float], after_step: Sequence[float], tol: float
):
    env = _FakeNavigationEnv(initial=(0.0, 0.0, 0.0), after_step=after_step)
    primitives = _make_navigation_primitives(env)
    result = primitives.navigate_to(xy=target, tol=tol, max_steps=1)
    return result, env


def test_navigate_to_accepts_arrival_on_final_permitted_step() -> None:
    result, env = _run_budget_exit(
        target=(0.020001, 0.0), after_step=(0.005126, 0.0, 0.0), tol=0.02
    )

    assert len(env.actions) == 1
    assert result.data["steps"] == 1
    assert result.data["final_dist"] == pytest.approx(0.014875)
    assert result.data["ok"] is True
    assert result.data["stuck"] is False


@pytest.mark.parametrize(
    ("target", "after_step", "tol", "expected_stuck"),
    [
        ((0.1, 0.0), (0.01, 0.0, 0.0), 0.02, True),
        ((0.02, 0.0), (0.0, 0.0, 0.0), 0.02, True),
        ((0.5, 0.0), (0.2, 0.0, 0.0), 0.02, False),
    ],
    ids=["outside-tolerance", "exactly-at-tolerance", "progressed-without-arrival"],
)
def test_navigate_to_rejects_non_arrival_at_budget_exit(
    target: Sequence[float],
    after_step: Sequence[float],
    tol: float,
    expected_stuck: bool,
) -> None:
    result, env = _run_budget_exit(target=target, after_step=after_step, tol=tol)

    assert len(env.actions) == 1
    assert result.data["steps"] == 1
    assert result.data["ok"] is False
    assert result.data["stuck"] is expected_stuck


def test_navigate_to_skips_step_when_already_at_target() -> None:
    env = _FakeNavigationEnv(initial=(0.0, 0.0, 0.0), after_step=(1.0, 0.0, 0.0))
    primitives = _make_navigation_primitives(env)

    result = primitives.navigate_to(xy=(0.01, 0.0), tol=0.02, max_steps=1)

    assert env.actions == []
    assert result.data["ok"] is True
    assert result.data["steps"] == 0
    assert result.data["final_dist"] == pytest.approx(0.01)
