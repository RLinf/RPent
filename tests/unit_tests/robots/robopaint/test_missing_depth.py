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

"""Unit tests for RoboPaint depth omission when validate_depth is disabled."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robots.robopaint.lento.observation import ROBOPAINT_CAMERAS, prepare_step_capture


def _make_missing_depth_env() -> SimpleNamespace:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    cam_spec = {
        "intrinsic_cv": np.eye(3, dtype=float).tolist(),
        "extrinsic_cv": np.eye(4, dtype=float)[:3, :4].tolist(),
    }
    obs = SimpleNamespace(
        last=dict.fromkeys(ROBOPAINT_CAMERAS, rgb),
        last_depth={},
        extrinsic_cv={},
        meta={
            "control_steps": 0,
            "proprio": {"now": [0.0] * 14},
            "cameras": {},
        },
    )
    return SimpleNamespace(
        spec=lambda: {
            "proprio_groups": {"tcp_pose": [0, 7], "joint_pos": [7, 7]},
            "cameras": dict.fromkeys(ROBOPAINT_CAMERAS, cam_spec),
            "static": {"brush": "flat"},
        },
        get_obs=lambda **_kw: obs,
    )


def test_robopaint_omits_missing_depth_when_validation_disabled() -> None:
    cap = prepare_step_capture(
        _make_missing_depth_env(), task_id="t1", validate_depth=False
    )
    for cam in ROBOPAINT_CAMERAS:
        assert cam in cap["arrays"]
        assert "depth" not in cap["arrays"][cam]


def test_robopaint_rejects_missing_depth_when_validation_enabled() -> None:
    with pytest.raises(ValueError, match="missing metric depth"):
        prepare_step_capture(
            _make_missing_depth_env(), task_id="t1", validate_depth=True
        )
