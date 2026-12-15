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

"""Unit tests for parallel-jaw 180-degree symmetry, edge-snap grounding, and env ACT fixes."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.motion_stall import PlanarStallDetector, PoseStallDetector
from components.sim.robocoliseum.env_server import _override_stage_stepout
from components.tools.lento.gripper_symmetry import (
    FRANKA_WRIST_LIMITS_RAD,
    canonicalize_parallel_jaw_goal,
    flip_goal_local_z_pi,
    fold_parallel_jaw_rotvec_z,
    fold_yaw_half_turn,
    min_parallel_jaw_orientation_error_rad,
)
from components.tools.lento.state_format import snap_foreground_depth_pixel
from robots.robocasa.lento.motion import _goal as robocasa_goal
from robots.robocoliseum.primitives import motion_goal as robocoliseum_goal
from robots.robodojo.lento.contracts import DojoDelta, DojoMove
from robots.robodojo.lento.motion import _goal as robodojo_goal
from robots.robodojo.lento.motion import pose_feedback as robodojo_pose_feedback
from robots.robodojo.lento.tcp_calibration import native_from_tcp


def test_fold_yaw_and_parallel_jaw_rotvec_z() -> None:
    assert math.isclose(fold_yaw_half_turn(math.pi), 0.0, abs_tol=1e-6)
    assert math.isclose(fold_yaw_half_turn(-math.pi), 0.0, abs_tol=1e-6)
    assert math.isclose(fold_yaw_half_turn(2.0), 2.0 - math.pi, abs_tol=1e-6)

    top_down = Rotation.from_euler("x", math.pi)
    folded, changed = fold_parallel_jaw_rotvec_z(top_down, [0.0, 0.0, math.pi])
    assert changed is True
    assert np.allclose(folded, [0.0, 0.0, 0.0], atol=1e-6)

    # Horizontal approach should not fold world-Z.
    horiz = Rotation.from_euler("y", math.pi / 2.0)
    untouched, changed_h = fold_parallel_jaw_rotvec_z(horiz, [0.0, 0.0, math.pi])
    assert changed_h is False
    assert np.allclose(untouched, [0.0, 0.0, math.pi])


def test_canonicalize_parallel_jaw_goal_and_wrist_tiebreak() -> None:
    start = Rotation.from_euler("x", math.pi)
    goal_180 = start * Rotation.from_euler("z", math.pi)
    # Default wrist_limit_only=True preserves exact orientation when no wrist limit is threatened.
    canon_default, flipped_default = canonicalize_parallel_jaw_goal(start, goal_180)
    assert flipped_default is False
    assert (goal_180.inv() * canon_default).magnitude() < 1e-6

    # Explicit wrist_limit_only=False selects shortest rotation.
    canon, flipped = canonicalize_parallel_jaw_goal(
        start, goal_180, wrist_limit_only=False
    )
    assert flipped is True
    assert (start.inv() * canon).magnitude() < 1e-6

    # Near 90 deg with Franka wrist J7 close to upper stop should flip to increase margin.
    goal_90 = start * Rotation.from_euler("z", math.pi / 2.0)
    canon_j7, flipped_j7 = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        wrist_joint_rad=2.5,
        wrist_limits_rad=FRANKA_WRIST_LIMITS_RAD,
    )
    assert flipped_j7 is True
    assert min_parallel_jaw_orientation_error_rad(
        goal_90, canon_j7, symmetry_flipped=True
    ) < 1e-6
    assert (
        flip_goal_local_z_pi(canon_j7).inv() * goal_90
    ).magnitude() < 1e-6

    # Same 90 deg rotation when wrist J7 is centered (0.0 rad) stays unflipped.
    _, flipped_center = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        wrist_joint_rad=0.0,
        wrist_limits_rad=FRANKA_WRIST_LIMITS_RAD,
    )
    assert flipped_center is False

    # Disabling symmetry flip preserves original target even near wrist limit.
    same, flipped_off = canonicalize_parallel_jaw_goal(
        start,
        goal_90,
        wrist_joint_rad=2.5,
        wrist_limits_rad=FRANKA_WRIST_LIMITS_RAD,
        allow_flip=False,
    )
    assert flipped_off is False
    assert (same.inv() * goal_90).magnitude() < 1e-6


def test_snap_foreground_depth_pixel() -> None:
    depth = np.full((64, 64), 1.0, dtype=np.float32)
    depth[30:35, 30:35] = 0.60  # foreground thin object
    # Point slips 1 px onto background (1.0m) right next to foreground (0.6m).
    col, row, snapped = snap_foreground_depth_pixel(depth, 35, 32)
    assert snapped is True
    assert (col, row) == (34, 32)

    # Smooth region stays untouched.
    col2, row2, snapped2 = snap_foreground_depth_pixel(depth, 10, 10)
    assert snapped2 is False
    assert (col2, row2) == (10, 10)

    # Tiny synthetic images (<64px) skip edge snapping.
    tiny = np.full((16, 16), 1.0, dtype=np.float32)
    tiny[2, 5] = 1.5
    col3, row3, snapped3 = snap_foreground_depth_pixel(tiny, 5, 2)
    assert snapped3 is False
    assert (col3, row3) == (5, 2)


def test_robocasa_robocoliseum_robodojo_symmetry_integration() -> None:
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("x", math.pi).as_matrix()
    flipped_quat = (
        Rotation.from_matrix(start[:3, :3]) * Rotation.from_euler("z", math.pi)
    ).as_quat()

    # RoboCasa: preserves orientation by default, flips only when open and near wrist limit
    rc_act_default = SimpleNamespace(
        primitive="move_pose", quaternion_xyzw=flipped_quat.tolist()
    )
    _, rc_flipped_default = robocasa_goal(
        rc_act_default, np.array([0.1, 0.2, 0.3]), start, {"q": [0.0] * 7}
    )
    assert rc_flipped_default is False

    near_lim_quat = (
        Rotation.from_matrix(start[:3, :3]) * Rotation.from_euler("z", 2.35)
    ).as_quat()
    rc_act_open = SimpleNamespace(
        primitive="move_pose", quaternion_xyzw=near_lim_quat.tolist(), gripper=-1.0
    )
    rc_goal, rc_flipped = robocasa_goal(
        rc_act_open, np.array([0.1, 0.2, 0.3]), start, {"q": [0.0] * 6 + [2.6]}
    )
    assert rc_flipped is True
    expected_flipped = Rotation.from_quat(near_lim_quat) * Rotation.from_euler(
        "z", math.pi
    )
    assert (
        Rotation.from_matrix(rc_goal[:3, :3]).inv() * expected_flipped
    ).magnitude() < 1e-6

    # RoboColiseum: preserves exact orientation when within G2 ±pi/2 wrist limit; flips when exceeding limit while open
    small_quat = (
        Rotation.from_matrix(start[:3, :3]) * Rotation.from_euler("z", 0.5)
    ).as_quat()
    col_act = SimpleNamespace(
        primitive="move_pose",
        quaternion_xyzw=small_quat.tolist(),
        gripper="hold",
        max_steps=50,
        tol=0.01,
        ori_tol=0.05,
    )
    col_goal, col_args = robocoliseum_goal(
        col_act,
        np.array([0.1, 0.2, 0.3]),
        start,
        "right",
        allow_symmetry_flip=True,
        wrist_joint_rad=0.0,
    )
    assert "orientation_symmetry_flip_z_pi" not in col_args
    assert (
        Rotation.from_matrix(col_goal[:3, :3]).inv()
        * Rotation.from_quat(small_quat)
    ).magnitude() < 1e-6
    col_near_act = SimpleNamespace(
        primitive="move_pose",
        quaternion_xyzw=(
            Rotation.from_matrix(start[:3, :3]) * Rotation.from_euler("z", 1.2)
        )
        .as_quat()
        .tolist(),
        gripper=-1.0,
        max_steps=50,
        tol=0.01,
        ori_tol=0.05,
    )
    _, col_args_lim = robocoliseum_goal(
        col_near_act,
        np.array([0.1, 0.2, 0.3]),
        start,
        "right",
        allow_symmetry_flip=True,
        wrist_joint_rad=1.4,
    )
    assert col_args_lim.get("orientation_symmetry_flip_z_pi") is True
    _, col_args_hold = robocoliseum_goal(
        col_near_act,
        np.array([0.1, 0.2, 0.3]),
        start,
        "right",
        allow_symmetry_flip=False,
        wrist_joint_rad=1.4,
    )
    assert "orientation_symmetry_flip_z_pi" not in col_args_hold

    # RoboDojo: preserves exact orientation by default; flips near wrist limit when open
    pose_wxyz = native_from_tcp(start).tolist()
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
        wrist_limits_rad=FRANKA_WRIST_LIMITS_RAD,
    )
    assert dojo_flipped_lim is True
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


def test_shared_stall_detectors_and_libero_early_stall() -> None:
    from robots.libero.lento.motion import move_pose_lento, move_to_lento

    pose_det = PoseStallDetector()
    for _ in range(30):
        pose_det.record(np.zeros(3), np.eye(3))
        assert pose_det.is_stalled() is False
    pose_det.record(np.zeros(3), np.eye(3))
    assert pose_det.is_stalled() is True

    base_det = PlanarStallDetector()
    for _ in range(30):
        base_det.record(1.0, 2.0, 0.3)
        assert base_det.is_stalled() is False
    base_det.record(1.0, 2.0, 0.3)
    assert base_det.is_stalled() is True

    # LIBERO move_to_lento and move_pose_lento exit early when stalled
    class _StuckLiberoEnv:
        terminated = False
        truncated = False

        def __init__(self, wrist_j7: float = 0.0) -> None:
            self._q = [0.0] * 6 + [wrist_j7]

        def raw_obs(self) -> dict:
            return {
                "robot0_eef_pos": np.array([0.0, 0.0, 0.8]),
                "robot0_eef_quat": Rotation.from_euler("x", math.pi).as_quat(),
                "robot0_joint_pos": np.array(self._q),
                "robot0_gripper_qpos": np.array([0.04, -0.04]),
            }

    class _StuckPrimitives:
        def __init__(self, wrist_j7: float = 0.0) -> None:
            self.env = _StuckLiberoEnv(wrist_j7=wrist_j7)
            self._last_obs_eef_pos = np.array([0.0, 0.0, 0.8])
            self.steps = 0

        def _step_env(self, action: np.ndarray) -> None:
            self.steps += 1

    res_to = move_to_lento(_StuckPrimitives(), [0.5, 0.0, 0.8], max_steps=120)
    assert res_to["ok"] is False
    assert res_to["stalled"] is True
    assert res_to["stop_reason"] == "arm_stalled_or_unreachable"
    assert res_to["steps_used"] < 40

    near_lim_quat = (
        Rotation.from_euler("x", math.pi) * Rotation.from_euler("z", 2.35)
    ).as_quat()
    res_pose = move_pose_lento(
        _StuckPrimitives(wrist_j7=2.6),
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper=-1.0,
        max_steps=120,
    )
    assert res_pose["ok"] is False
    assert res_pose["stalled"] is True
    assert res_pose["stop_reason"] == "arm_stalled_or_unreachable"
    assert res_pose["orientation_symmetry_flip_z_pi"] is True
    assert res_pose["steps_used"] < 40


def test_robocoliseum_recursive_stepout_override() -> None:
    class StepOut:
        def __init__(self, max_step: int) -> None:
            self.max_step = max_step

    node = StepOut(200)
    nested_dict = {"type": "StepOut", "max_steps": 150}
    env = SimpleNamespace(
        task=SimpleNamespace(nested=[{"checker": node}, nested_dict]),
        execute_action=None,
        api_core=None,
    )
    overrides = _override_stage_stepout(env, 4000)
    assert len(overrides) == 2
    assert node.max_step == 4000
    assert nested_dict["max_steps"] == 4000
