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

"""Unit tests for RoboLab wrist-limit symmetry using Isaac Lab soft limits."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from robots.robolab.lento.primitives import RoboLabPrimitives


def test_robolab_servo_uses_arm_limits_rad_soft_limits() -> None:
    start_rot = Rotation.from_euler("x", math.pi)
    # j7=1.4 + 0.9 rad twist -> 2.3 rad:
    # - Under Isaac Lab soft limits ±2.607, margin is 0.307 < 0.35 (with 0.9 >= 45 deg) -> flips.
    # - Under fallback hard limits ±2.8973, margin is 0.5973 > 0.35 -> stays unflipped.
    goal_rot = start_rot * Rotation.from_euler("z", 0.9)
    base_state = {
        "episode_id": "ep1",
        "state_id": "s1",
        "control_steps": 0,
        "gripper_target_native": 0,
        "task_status": {"terminated": True, "truncated": False, "task_success": False},
        "robot": {
            "eef_position_world_m": [0.3, 0.0, 0.4],
            "eef_quaternion_xyzw": start_rot.as_quat().tolist(),
            "arm_joint_positions_rad": [0.0] * 6 + [1.4],
            "gripper_joint_positions_rad": [0.0],
        },
    }

    class _DoneEnv:
        def step_joint_targets(self, **_kw):
            return base_state

    prim = RoboLabPrimitives(env=_DoneEnv(), check_cancelled=lambda: None, execution={})

    soft_state = {**base_state, "arm_limits_rad": [[-2.6, 2.6]] * 6 + [[-2.607, 2.607]]}
    res_soft = prim._servo(
        "move_pose",
        soft_state,
        np.array([0.3, 0.0, 0.4]),
        goal_rot,
        gripper="hold",
        max_steps=5,
        step_clip=0.02,
        tol=0.01,
        ori_tol=0.05,
        adaptive_speed=False,
    )
    assert res_soft["orientation_symmetry_flip_z_pi"] is True

    res_hard = prim._servo(
        "move_pose",
        base_state,
        np.array([0.3, 0.0, 0.4]),
        goal_rot,
        gripper="hold",
        max_steps=5,
        step_clip=0.02,
        tol=0.01,
        ori_tol=0.05,
        adaptive_speed=False,
    )
    assert not res_hard.get("orientation_symmetry_flip_z_pi")
