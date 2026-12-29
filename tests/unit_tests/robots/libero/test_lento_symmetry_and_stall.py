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

"""Unit tests for LIBERO Lento wrist-limit symmetry and early stall detection."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from robots.libero.lento.motion import (
    move_pose_lento,
    move_to_lento,
    set_gripper_lento,
)
from robots.libero.lento.surface import LentoLiberoToolkit


def test_libero_early_stall_and_open_hold_symmetry() -> None:
    class _StuckLiberoEnv:
        terminated = False
        truncated = False

        def __init__(
            self,
            wrist_j7: float = 0.0,
            gripper_q: float = 0.04,
            pad_contact: bool | None = False,
        ) -> None:
            self._q = [0.0] * 6 + [wrist_j7]
            self._g = [gripper_q, -gripper_q]
            self._pad_contact = pad_contact

        def raw_obs(self) -> dict:
            return {
                "robot0_eef_pos": np.array([0.0, 0.0, 0.8]),
                "robot0_eef_quat": Rotation.from_euler("x", math.pi).as_quat(),
                "robot0_joint_pos": np.array(self._q),
                "robot0_gripper_qpos": np.array(self._g),
            }

        def get_pad_contacts(self) -> dict:
            if self._pad_contact is None:
                return {"error": "unavailable"}
            hit = [{"token": "obj", "normal_force_n": 1.0}] if self._pad_contact else []
            return {"contacts": {"left": hit, "right": []}}

    class _StuckPrimitives:
        def __init__(
            self,
            wrist_j7: float = 0.0,
            gripper_q: float = 0.04,
            pad_contact: bool | None = False,
        ) -> None:
            self.env = _StuckLiberoEnv(
                wrist_j7=wrist_j7, gripper_q=gripper_q, pad_contact=pad_contact
            )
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
    # Explicit open command near wrist limit flips.
    res_pose = move_pose_lento(
        _StuckPrimitives(wrist_j7=2.6, gripper_q=0.04),
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper=-1.0,
        max_steps=120,
    )
    assert res_pose["orientation_symmetry_flip_z_pi"] is True
    assert res_pose["stalled"] is True
    assert res_pose["steps_used"] < 40

    # Turn-1 hold with confirmed clear pads flips near wrist limit.
    res_open_hold = move_pose_lento(
        _StuckPrimitives(wrist_j7=2.6, gripper_q=0.04, pad_contact=False),
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert res_open_hold["orientation_symmetry_flip_z_pi"] is True

    # Holding a wide object (0.0376 m) after closing must NEVER flip, even if
    # pad contact drops or is unavailable.
    wide_held_prim = _StuckPrimitives(wrist_j7=2.6, gripper_q=0.0376, pad_contact=False)
    set_gripper_lento(wide_held_prim, gripper=1.0, steps=1)
    res_wide_held = move_pose_lento(
        wide_held_prim,
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert not res_wide_held.get("orientation_symmetry_flip_z_pi")

    # An open command that executes no step (already at the target) leaves the
    # gripper closed, so the next hold still must not flip.
    res_noop_open = move_to_lento(wide_held_prim, [0.0, 0.0, 0.8], gripper=-1.0)
    assert res_noop_open["steps_used"] == 0
    res_still_held = move_pose_lento(
        wide_held_prim,
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert not res_still_held.get("orientation_symmetry_flip_z_pi")

    # After an explicit open, hold flips when pads are clear, but pad contact vetoes it.
    set_gripper_lento(wide_held_prim, gripper=-1.0, steps=1)
    res_reopened = move_pose_lento(
        wide_held_prim,
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert res_reopened["orientation_symmetry_flip_z_pi"] is True

    wide_held_prim.env._pad_contact = True
    res_contact_veto = move_pose_lento(
        wide_held_prim,
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert not res_contact_veto.get("orientation_symmetry_flip_z_pi")

    # Without prior command and without contact sensing, hold is fail-safe (no flip).
    res_unknown_hold = move_pose_lento(
        _StuckPrimitives(wrist_j7=2.6, gripper_q=0.04, pad_contact=None),
        [0.5, 0.0, 0.8],
        quaternion_xyzw=near_lim_quat.tolist(),
        gripper="hold",
        max_steps=120,
    )
    assert not res_unknown_hold.get("orientation_symmetry_flip_z_pi")


def test_libero_orientation_check_accepts_symmetry_flipped_goal() -> None:
    orig_rot = Rotation.from_euler("x", math.pi) * Rotation.from_euler("z", 0.4)
    flipped_rot = orig_rot * Rotation.from_euler("z", math.pi)
    after_obs = SimpleNamespace(
        robot=lambda: {"eef_quaternion_xyzw": flipped_rot.as_quat().tolist()}
    )

    res_flipped = {
        "status": "completed",
        "execution": {"orientation_symmetry_flip_z_pi": True},
    }
    LentoLiberoToolkit._apply_orientation_check(
        SimpleNamespace(),
        res_flipped,
        after_obs,
        quaternion_xyzw=orig_rot.as_quat().tolist(),
        target_pitch=None,
        target_yaw=None,
        ori_tol=0.05,
    )
    assert res_flipped["status"] == "completed"
    assert res_flipped["orientation_error_rad"]["geodesic"] < 1e-6

    res_unflipped = {"status": "completed", "execution": {}}
    LentoLiberoToolkit._apply_orientation_check(
        SimpleNamespace(),
        res_unflipped,
        after_obs,
        quaternion_xyzw=orig_rot.as_quat().tolist(),
        target_pitch=None,
        target_yaw=None,
        ori_tol=0.05,
    )
    assert res_unflipped["status"] == "execution_failed"
    assert res_unflipped["orientation_error_rad"]["geodesic"] > 3.0
