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

"""Measured servo behavior without a simulator or VLA."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robocasa.lento.motion import (
    MobileArmControl,
    Motion,
    TorsoControl,
    arm_command,
    relative_goal,
)


def mobile_state(x=0.0, yaw=0.0, height=0.1):
    probes = []
    q = np.array([x, 0.0, yaw])
    for offset in (np.zeros(3), *np.eye(3) * 0.01):
        pose = np.eye(4)
        pose[:2, 3] = (q + offset)[:2]
        pose[:3, :3] = Rotation.from_euler("z", yaw + offset[2]).as_matrix()
        probes.append({"world_from_base": pose, "q": q + offset})
    bias = np.zeros((3, 10))
    bias[:, 2] = -1
    return {
        "world_from_base": probes[0]["world_from_base"],
        "q": q,
        "qvel": np.zeros(3),
        "joint_axes": np.eye(3),
        "probes": probes,
        "drive": {
            "gain": np.ones(3),
            "frictionloss": np.zeros(3),
            "damping": np.zeros(3),
            "bias": bias,
            "gear": np.tile([1, 0, 0, 0, 0, 0], (3, 1)),
            "ctrlrange": np.tile([-1, 1], (3, 1)),
        },
        "controller": {
            "class": "LegacyMobileBaseJointVelocityController",
            "impedance_mode": "fixed",
            "input_min": -np.ones(3),
            "input_max": np.ones(3),
            "init_ori": np.eye(3),
            "control_freq": 20,
        },
        "torso": {
            "state": {
                "available": True,
                "position_m": height,
                "velocity_m_s": 0.0,
                "limits_m": [0.0, 0.34],
            },
            "controller": {
                "class": "JointPositionController",
                "input_type": "delta",
                "impedance_mode": "fixed",
                "input_min": -1,
                "input_max": 1,
                "output_min": -0.01,
                "output_max": 0.01,
            },
        },
    }


class FakeEnv:
    def __init__(self):
        self.actions = []
        self.x = 0.0
        self.height = 0.1
        self.yaw = 0.0
        self.motion_stopped = False
        self.gripper_qpos = np.array([0.02, -0.02])
        self.control_steps = 0

    @property
    def current_raw_obs(self):
        return {
            "robot0_base_pos": np.array([self.x, 0.0, 0.0]),
            "robot0_base_quat": Rotation.from_euler("z", self.yaw).as_quat(),
        }

    def robot_model_state(self):
        pose = np.eye(4)
        pose[:3, 3] = [self.x, 0, self.height]
        return {
            "world_from_base": pose,
            "probes": [{"world_from_tcp": pose}],
            "controller": {
                "input_type": "delta",
                "input_ref_frame": "world",
                "impedance_mode": "fixed",
                "input_min": -1,
                "input_max": 1,
                "output_min": -np.ones(6) * 0.1,
                "output_max": np.ones(6) * 0.1,
            },
            "native_composite": {
                "name": "HYBRID_MOBILE_BASE",
                "action_dim": 12,
                "parts": {
                    "right": [0, 6],
                    "right_gripper": [6, 7],
                    "base": [7, 10],
                    "torso": [10, 11],
                },
            },
        }

    def mobile_model_state(self):
        return mobile_state(self.x, self.yaw, self.height)

    def step_lento(self, action):
        self.actions.append(action.copy())
        self.x += action[7] * 0.01
        self.height += action[10] * 0.005
        self.yaw += action[9] * 0.05
        self.control_steps += 1


def test_world_tcp_compensates_base_and_mount_drift():
    env = FakeEnv()
    acts = {
        "arm": SimpleNamespace(primitive="set_gripper", gripper=1, steps=4),
        "torso": SimpleNamespace(
            primitive="move_torso", delta_m=0.05, tol=0.003, max_steps=2
        ),
        "base": SimpleNamespace(
            primitive="move_base",
            relative_delta=[0.2, 0.0, 0.0],
            steps=5,
            gripper="hold",
        ),
    }
    ctrl = MobileArmControl(Motion(env, lambda: None), acts, {})
    assert not env.actions
    progress = {"executed_actions": 0}
    measured = ctrl.run(progress)
    first, second = env.actions
    assert progress["executed_actions"] == progress["requested_actions"] == 2
    assert first[11] == second[11] == -1
    assert first[6] == first[10] == 1
    assert first[7] == pytest.approx(0.15)
    assert first[0] == first[2] == 0
    assert second[0] < 0 and second[2] < 0
    assert not measured["base"]["reached"] and not measured["torso"]["reached"]


def test_torso_follows_mount_without_world_goal():
    env = FakeEnv()
    ctrl = MobileArmControl(
        Motion(env, lambda: None),
        {
            "torso": SimpleNamespace(
                primitive="move_torso", delta_m=0.01, max_steps=8, tol=0.002
            )
        },
        {},
    )
    progress = {"executed_actions": 0}
    actual = ctrl.run(progress)
    assert actual["torso"]["reached"] and progress["arm_mount_hold"]["reached"]
    assert len(env.actions) > 1
    assert np.allclose(np.array(env.actions)[:, :6], 0)


@pytest.mark.parametrize("target", [-0.001, 0.341])
def test_reject_unreachable_torso(target):
    with pytest.raises(ValueError, match="outside joint limits"):
        TorsoControl(
            SimpleNamespace(
                primitive="move_torso",
                delta_m=None,
                position_m=target,
                tol=0.003,
                max_steps=6,
            ),
            mobile_state()["torso"],
        )


def test_calibrate_once_and_recheck_arrival_on_last_step():
    env = FakeEnv()
    motion = Motion(env, lambda: None)
    act = SimpleNamespace(tol=0.001, max_steps=2, gripper="hold")
    r = motion.navigate(act, np.array([0.08, 0.0, 0.0]), {"executed_actions": 0})
    assert r["ok"] and r["steps"] == 2 and r["calibration_controls"] == 6
    assert r["control_steps"] == 8 and r["stop_reason"] == "goal_reached"
    assert all(a[11] == 1 for a in env.actions)
    r = motion.navigate(act, np.array([0.08, 0.2, 0.0]), {"executed_actions": 0})
    assert r["calibration_controls"] == 0 and not r["ok"]
    assert env.actions[-1][9] > 0 and env.actions[-1][7] == 0


def test_blocked_probe_is_retried_on_next_navigation():
    env = FakeEnv()
    motion = Motion(env, lambda: None)
    act = SimpleNamespace(tol=0.001, max_steps=1, gripper="hold")
    step, env.step_lento = env.step_lento, env.actions.append
    r = motion.navigate(act, np.array([0.08, 0.0, 0.0]), {"executed_actions": 0})
    assert r["calibration_controls"] == 6 and motion.forward_offset is None
    env.step_lento = step
    r = motion.navigate(act, np.array([0.08, 0.0, 0.0]), {"executed_actions": 0})
    assert r["calibration_controls"] == 6 and np.isclose(motion.forward_offset, 0)


def test_start_frame_displacement_and_wrap():
    assert np.allclose(
        relative_goal(np.array([0.0, 1.0, np.pi / 2]), (0.1, 0.2, 0.0)),
        [-0.2, 1.1, np.pi / 2],
    )
    env = FakeEnv()
    env.yaw = np.pi - 0.001
    act = SimpleNamespace(
        primitive="move_base", relative_delta=(0.0, 0.0, 0.05), steps=40, gripper="hold"
    )
    ctrl = MobileArmControl(Motion(env, lambda: None), {"base": act}, {})
    measured = ctrl.run({"executed_actions": 0})["base"]
    assert measured["ok"] and abs(measured["yaw_error_rad"]) < 0.02
    assert measured["final_world_xyyaw"][2] < 0
    assert env.actions[-1][9] == 0 and env.actions[-1][11] == 1


def test_osc_scaling_and_orientation_clip():
    model = FakeEnv().robot_model_state()
    goal = np.eye(4)
    goal[:3, 3] = [0.1, -0.1, 0.0]
    goal[:3, :3] = Rotation.from_euler("y", 0.4).as_matrix()
    assert np.allclose(
        arm_command(np.eye(4), goal, model), [0.2, -0.2, 0.0, 0.0, 0.8, 0.0]
    )
    model["native_composite"]["action_dim"] = 11
    with pytest.raises(ValueError, match="layout"):
        arm_command(np.eye(4), goal, model)


def test_wrist_limit_only_symmetry_and_stall_diagnostics():
    from robots.robocasa.lento.motion import _goal

    pose = np.eye(4)
    # 135 deg rotation with wrist at 0.0 rad -> NO flip even when open!
    act_open = SimpleNamespace(
        primitive="move_delta",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper=-1.0,
    )
    _, flipped = _goal(act_open, None, pose, {"q": [0.0] * 7})
    assert not flipped

    # Same rotation near positive wrist limit (2.6 rad) while open -> flips to save wrist
    _, flipped_near_lim = _goal(act_open, None, pose, {"q": [0.0] * 6 + [2.6]})
    assert flipped_near_lim

    # NumPy array q must not raise ambiguous truth-value errors
    _, flipped_np = _goal(
        act_open,
        None,
        pose,
        {"q": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6], dtype=float)},
    )
    assert flipped_np

    # Open-hand default hold also flips near wrist limit when gripper_open=True
    act_open_hold = SimpleNamespace(
        primitive="move_delta",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper="hold",
    )
    _, flipped_open_hold = _goal(
        act_open_hold, None, pose, {"q": [0.0] * 6 + [2.6]}, gripper_open=True
    )
    assert flipped_open_hold

    # Near limit while holding (gripper=1.0) -> NEVER flips held object
    act_hold = SimpleNamespace(
        primitive="move_delta",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper=1.0,
    )
    _, flipped_hold = _goal(act_hold, None, pose, {"q": [0.0] * 6 + [2.6]})
    assert not flipped_hold

    # Commanded gripper state + pad_contact gate Motion.arm() even on wide held objects
    # (e.g., 0.0376 m bread where finger width alone would falsely look open).
    class WideGraspEnv(FakeEnv):
        def __init__(self) -> None:
            super().__init__()
            self.gripper_qpos = np.array([0.0376, -0.0376])
            self.pad_contact = False

        def robot_model_state(self):
            state = super().robot_model_state()
            state["q"] = [0.0] * 6 + [2.6]
            state["pad_contact"] = self.pad_contact
            return state

        def step_lento(self, action):
            self.actions.append(action.copy())
            self.control_steps += 1

    wenv = WideGraspEnv()
    wmotion = Motion(wenv, lambda: None)
    hold_rot_act = SimpleNamespace(
        primitive="move_delta",
        dxyz=[0.0, 0.0, 0.0],
        rotation_vector_world=[0.0, 0.0, 2.35],
        gripper="hold",
        max_steps=2,
        tol=0.01,
        ori_tol=0.05,
        step_clip=0.02,
    )
    # Close on wide object -> subsequent hold MUST NOT flip even with pad_contact=False.
    wmotion.arm(
        SimpleNamespace(primitive="set_gripper", gripper=1.0, steps=1),
        None,
        {"executed_actions": 0},
    )
    res_wide_held = wmotion.arm(hold_rot_act, None, {"executed_actions": 0})
    assert not res_wide_held.get("orientation_symmetry_flip_z_pi")

    # An open command that executes no step (already at the target) leaves the
    # gripper closed, so the next hold still must not flip.
    noop_open_act = SimpleNamespace(
        primitive="move_pose",
        quaternion_xyzw=None,
        gripper=-1.0,
        max_steps=2,
        tol=0.01,
        ori_tol=0.05,
        step_clip=0.02,
    )
    res_noop_open = wmotion.arm(
        noop_open_act, np.array([0.0, 0.0, 0.1]), {"executed_actions": 0}
    )
    assert res_noop_open["control_steps"] == 0
    res_still_held = wmotion.arm(hold_rot_act, None, {"executed_actions": 0})
    assert not res_still_held.get("orientation_symmetry_flip_z_pi")

    # Open explicitly -> hold flips when pad_contact=False, vetoed when pad_contact=True.
    wmotion.arm(
        SimpleNamespace(primitive="set_gripper", gripper=-1.0, steps=1),
        None,
        {"executed_actions": 0},
    )
    res_wide_open = wmotion.arm(hold_rot_act, None, {"executed_actions": 0})
    assert res_wide_open.get("orientation_symmetry_flip_z_pi") is True

    wenv.pad_contact = True
    res_pad_veto = wmotion.arm(hold_rot_act, None, {"executed_actions": 0})
    assert not res_pad_veto.get("orientation_symmetry_flip_z_pi")

    # Base early stall detection on blocked move_base
    class BlockedEnv(FakeEnv):
        def step_lento(self, action):
            self.actions.append(action.copy())
            self.control_steps += 1

    benv = BlockedEnv()
    bact = SimpleNamespace(
        primitive="move_base", relative_delta=(0.5, 0.0, 0.0), steps=150, gripper="hold"
    )
    bm = MobileArmControl(Motion(benv, lambda: None), {"base": bact}, {}).run(
        {"executed_actions": 0}
    )["base"]
    assert not bm["ok"] and bm["stalled"] is True
    assert bm["stop_reason"] == "base_blocked_or_stalled"
    assert bm["steps"] < 40
    assert bm["actual_delta_in_start_frame"] == [0.0, 0.0, 0.0]

    # Arm early stall detection + kinematic reach diagnostics
    aenv = BlockedEnv()
    aact = SimpleNamespace(
        primitive="move_pose",
        quaternion_xyzw=None,
        gripper=-1.0,
        max_steps=150,
        tol=0.01,
        ori_tol=0.05,
        step_clip=0.02,
    )
    am = Motion(aenv, lambda: None).arm(
        aact, np.array([1.0, -0.2, 0.5]), {"executed_actions": 0}
    )
    assert not am["ok"] and am["stalled"] is True
    assert am["stop_reason"] == "arm_stalled_or_unreachable"
    assert am["control_steps"] < 40
    assert am["target_dist_from_arm_mount_m"] > 0.9
    assert am["target_in_base_frame_xyz"][0] == pytest.approx(1.0, abs=1e-3)

    # Parallel set_gripper(steps=50) + blocked move_base must finish timed grip without early stall break
    blocked_par = BlockedEnv()
    par_prog = {
        "executed_actions": 0,
        "requested_actions": 0,
        "episode_terminal": False,
    }
    ctrl_grip = MobileArmControl(
        Motion(blocked_par, lambda: None),
        {
            "arm": SimpleNamespace(primitive="set_gripper", gripper=1.0, steps=50),
            "base": SimpleNamespace(
                primitive="move_base",
                relative_delta=(1.0, 0.0, 0.0),
                gripper="hold",
                steps=100,
            ),
        },
        {},
    )
    ctrl_grip.run(par_prog)
    assert par_prog["executed_actions"] == 50

    # Parallel move_pose + blocked move_base exits early when both stall
    blocked_par2 = BlockedEnv()
    par_prog2 = {
        "executed_actions": 0,
        "requested_actions": 0,
        "episode_terminal": False,
    }
    ctrl_both = MobileArmControl(
        Motion(blocked_par2, lambda: None),
        {
            "arm": SimpleNamespace(
                primitive="move_pose",
                quaternion_xyzw=None,
                gripper="hold",
                max_steps=120,
                tol=0.01,
                ori_tol=0.05,
                step_clip=0.02,
            ),
            "base": SimpleNamespace(
                primitive="move_base",
                relative_delta=(1.0, 0.0, 0.0),
                gripper="hold",
                steps=120,
            ),
        },
        {"arm": np.array([1.0, 0.0, 0.9])},
    )
    measured_both = ctrl_both.run(par_prog2)
    assert par_prog2["executed_actions"] < 50
    assert measured_both["arm"].get("stalled") is True
    assert measured_both["base"].get("stalled") is True
