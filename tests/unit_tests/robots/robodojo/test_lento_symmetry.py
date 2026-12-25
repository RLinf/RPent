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

"""Unit tests for RoboDojo Lento wrist-limit symmetry canonicalization."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.sim.robodojo.lento.sensors import LAYOUT
from robots.robodojo.lento.contracts import DojoDelta, DojoMove
from robots.robodojo.lento.motion import X5Motion
from robots.robodojo.lento.motion import _goal as robodojo_goal
from robots.robodojo.lento.motion import pose_feedback as robodojo_pose_feedback
from robots.robodojo.lento.tcp_calibration import (
    CALIBRATION_HASHES,
    LINK6_FROM_TCP,
    native_from_tcp,
)
from rpent.tools.move_to.gripper_symmetry import flip_goal_local_z_pi

_FRANKA_LIMITS = (-2.8973, 2.8973)


def test_robodojo_symmetry_gating_and_feedback() -> None:
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("x", math.pi).as_matrix()
    pose_wxyz = native_from_tcp(start).tolist()
    flipped_quat = (
        Rotation.from_matrix(start[:3, :3]) * Rotation.from_euler("z", math.pi)
    ).as_quat()

    dojo_delta = DojoDelta(
        arm="right", dxyz=[0.0, 0.0, 0.0], rotation_vector_world=[0.0, 0.0, math.pi]
    )
    dojo_goal, dojo_flipped = robodojo_goal(dojo_delta, None, pose_wxyz)
    assert dojo_flipped is False

    dojo_delta_open = DojoDelta(
        arm="right",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper=-1,
    )
    _, dojo_flipped_lim = robodojo_goal(
        dojo_delta_open,
        None,
        pose_wxyz,
        wrist_joint_rad=-2.6,
        wrist_limits_rad=_FRANKA_LIMITS,
    )
    assert dojo_flipped_lim is True

    # Open-hand hold also flips near wrist limit when gripper_open=True.
    dojo_delta_hold = DojoDelta(
        arm="right",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper="hold",
    )
    _, dojo_flipped_open_hold = robodojo_goal(
        dojo_delta_hold,
        None,
        pose_wxyz,
        wrist_joint_rad=-2.6,
        wrist_limits_rad=_FRANKA_LIMITS,
        gripper_open=True,
    )
    assert dojo_flipped_open_hold is True

    fb = robodojo_pose_feedback(
        dojo_goal,
        {"tol": 0.01, "ori_tol": 0.05, "orientation_symmetry_flip_z_pi": True},
        {
            "eef_position_world_m": dojo_goal[:3, 3].tolist(),
            "eef_quaternion_xyzw": flip_goal_local_z_pi(
                Rotation.from_matrix(dojo_goal[:3, :3])
            )
            .as_quat()
            .tolist(),
        },
    )
    assert fb["reached"] is True and fb["orientation_error_rad"] < 1e-6

    dojo_move = DojoMove(
        arm="right",
        target={"query": "mug"},
        quaternion_xyzw=flipped_quat.tolist(),
    )
    _, dojo_move_flipped = robodojo_goal(
        dojo_move, np.array([0.1, 0.2, 0.3]), pose_wxyz
    )
    assert dojo_move_flipped is False


@pytest.mark.parametrize(
    ("last_target", "expect_flip"), [(1.0, True), (0.5, False), (0.0, False)]
)
def test_robodojo_hold_flips_only_when_last_target_is_open(
    last_target: float, expect_flip: bool
) -> None:
    env = SimpleNamespace(
        control_spec=lambda: {
            "ee_links": {"left": "link6", "right": "link6"},
            "layout": LAYOUT,
            "joint_limits": [[-2.0, 2.0]] * 12,
        },
        runtime_versions=lambda: {"x5_asset_sha256": CALIBRATION_HASHES},
        plan_arm_path=lambda *_args, **_kw: {"status": "Failure"},
        episode_id="ep1",
        control_steps=0,
    )
    pose = native_from_tcp(np.eye(4)).tolist()
    model = {
        "arm_qpos_real12": np.array(([0.0] * 5 + [1.9]) * 2),
        "qpos_target14": np.array([0.0] * 12 + [last_target] * 2),
        "left_eef_pose": pose,
        "right_eef_pose": pose,
    }
    act = DojoDelta(arm="left", rotation_vector_world=[0.0, 0.0, 1.2], gripper="hold")
    prepared = X5Motion(env, lambda: None).prepare_motion(act, None, model, "left")
    flipped = prepared.native_arguments.get("orientation_symmetry_flip_z_pi", False)
    assert flipped is expect_flip


def test_robodojo_x5_last_arm_joint_aligns_with_tcp_z_approach_axis() -> None:
    # X5 joint6 rotates link6 around link6 +X; verify LINK6_FROM_TCP maps TCP +Z
    # directly onto link6 +X so wrist_joint_rad=start[-1] matches approach_axis=(0, 0, 1).
    tcp_z_in_link6 = LINK6_FROM_TCP[:3, 2]
    assert np.allclose(tcp_z_in_link6, [1.0, 0.0, 0.0])
