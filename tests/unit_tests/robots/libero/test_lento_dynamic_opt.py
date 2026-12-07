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

"""Unit tests for opt-in dynamic manipulation optimizations (coarse-to-fine, lead, prompt)."""

from __future__ import annotations

import numpy as np
import pytest

from robots.libero.lento.motion import (
    DynamicMotionConfig,
    effective_step_clip,
    move_to_lento,
)
from robots.libero.lento.prompts import stateless_code_prompt
from robots.libero.lento.surface import compute_xy_velocity_lead


def test_effective_step_clip_profile() -> None:
    assert effective_step_clip(0.20, 0.02, coarse_step_clip=None) == pytest.approx(0.02)
    assert effective_step_clip(0.20, 0.025, coarse_step_clip=0.02) == pytest.approx(
        0.025
    )
    assert effective_step_clip(0.10, 0.02, coarse_step_clip=0.045) == pytest.approx(
        0.045
    )
    assert effective_step_clip(0.045, 0.02, coarse_step_clip=0.045) == pytest.approx(
        0.045
    )
    assert effective_step_clip(0.015, 0.02, coarse_step_clip=0.045) == pytest.approx(
        0.02
    )
    assert effective_step_clip(0.005, 0.02, coarse_step_clip=0.045) == pytest.approx(
        0.02
    )
    # Midpoint of [0.015, 0.045] -> 0.030m should yield 0.0325m
    assert effective_step_clip(0.030, 0.02, coarse_step_clip=0.045) == pytest.approx(
        0.0325
    )


def test_move_to_lento_coarse_step_clip_reduces_steps() -> None:
    class _Env:
        def __init__(self) -> None:
            self.pos = np.array([0.0, 0.0, 0.2], dtype=np.float64)
            self.terminated = False
            self.truncated = False

        def raw_obs(self) -> dict[str, np.ndarray]:
            return {"robot0_eef_pos": self.pos.copy()}

    class _Prim:
        def __init__(self) -> None:
            self.env = _Env()
            self._last_obs_eef_pos = None

        def _step_env(self, action: np.ndarray) -> None:
            self.env.pos = (
                self.env.pos + np.asarray(action[:3], dtype=np.float64) * 0.05
            )
            self._last_obs_eef_pos = self.env.pos.copy()

    p_base = _Prim()
    r_base = move_to_lento(
        p_base, [0.30, 0.0, 0.2], step_clip=0.02, tol=0.01, max_steps=80
    )
    p_fast = _Prim()
    r_fast = move_to_lento(
        p_fast,
        [0.30, 0.0, 0.2],
        step_clip=0.02,
        coarse_step_clip=0.045,
        tol=0.01,
        max_steps=80,
    )
    assert r_base["ok"] is True and r_fast["ok"] is True
    assert r_fast["steps_used"] < r_base["steps_used"]


def test_compute_xy_velocity_lead() -> None:
    # Out-of-range dt
    out_dt = compute_xy_velocity_lead(
        [0.0, 0.0, 0.05], [0.05, 0.0, 0.05], 0.10, [0.0, 0.0, 0.25]
    )
    assert out_dt["applied"] is False and out_dt["reason"] == "dt_out_of_range"

    # Below static deadzone (0.005 m/s)
    static = compute_xy_velocity_lead(
        [0.0, 0.0, 0.05], [0.005, 0.0, 0.05], 1.0, [0.0, 0.0, 0.25]
    )
    assert static["applied"] is False and static["reason"] == "below_min_speed"

    # Above outlier ceiling (0.40 m/s)
    outlier = compute_xy_velocity_lead(
        [0.0, 0.0, 0.05], [0.40, 0.0, 0.05], 1.0, [0.0, 0.0, 0.25]
    )
    assert outlier["applied"] is False and outlier["reason"] == "above_max_speed"

    # Valid moving target at 0.06 m/s in +X
    moving = compute_xy_velocity_lead(
        [0.0, 0.0, 0.05], [0.09, 0.0, 0.05], 1.5, [0.0, -0.22, 0.30]
    )
    assert moving["applied"] is True
    assert moving["vel_xy_mps"][0] == pytest.approx(0.06, abs=1e-4)
    assert moving["lead_xy_m"][0] > 0.01
    assert abs(moving["lead_xy_m"][1]) < 1e-6

    # Clamped at max_lead_m
    capped = compute_xy_velocity_lead(
        [0.0, 0.0, 0.05],
        [0.20, 0.0, 0.05],
        1.0,
        [0.0, -1.0, 1.0],
        lead_gain=2.0,
        max_lead_m=0.07,
    )
    assert capped["applied"] is True
    assert float(np.linalg.norm(capped["lead_xy_m"])) == pytest.approx(0.07, abs=1e-6)


def test_dynamic_motion_config_validation_and_preset() -> None:
    default_cfg = DynamicMotionConfig()
    assert default_cfg.coarse_step_clip is None
    assert default_cfg.dynamic_feedforward is False
    assert default_cfg.compact_grasp_prompt is False

    preset = DynamicMotionConfig.preset_dynamic_opt()
    assert preset.coarse_step_clip == pytest.approx(0.045)
    assert preset.dynamic_feedforward is True
    assert preset.compact_grasp_prompt is True

    clamped = DynamicMotionConfig(coarse_step_clip=0.2)
    assert clamped.coarse_step_clip == pytest.approx(0.05)

    for bad in (0.0, -0.01, float("nan"), True):
        with pytest.raises(ValueError, match="coarse_step_clip"):
            DynamicMotionConfig(coarse_step_clip=bad)


def test_compact_grasp_prompt_opt_in() -> None:
    base_prompt = stateless_code_prompt(
        {"pointing_mode": "molmo", "task": "pick up cup"}
    )
    assert "DYNAMIC / CONVEYOR EFFICIENCY RULES" not in base_prompt.sections["GENERAL"]

    opt_prompt = stateless_code_prompt(
        {
            "pointing_mode": "molmo",
            "task": "pick up cup",
            "dynamic_motion": DynamicMotionConfig.preset_dynamic_opt(),
        }
    )
    assert "DYNAMIC / CONVEYOR EFFICIENCY RULES" in opt_prompt.sections["GENERAL"]
