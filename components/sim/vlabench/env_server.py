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

"""RPC server owning one VLABench Franka environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import threading
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from components.sim.vlabench.contracts import (
    DEFAULT_EPISODE_STEPS,
    DEFAULT_TRACK,
    VLABENCH_CAMERA_NAMES,
    VLABENCH_NATIVE_CAMERAS,
    env_identity,
)
from rpent.components.env.facade import BaseEnvFacade
from rpent.tools.move_to.gripper_symmetry import flip_goal_local_z_pi
from rpent.tools.move_to.motion_stall import PoseStallDetector
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin

# Official Franka Emika Panda hardware joint limits (rad) and nominal posture.
# VLABench's Franka MJCF leaves arm joints unlimited; enforcing physical stops
# in IK prevents elbow/wrist self-collision knots.
FRANKA_JOINT_LOWER = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float
)
FRANKA_JOINT_UPPER = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float
)
FRANKA_JOINT_NOMINAL = np.array(
    [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.0], dtype=float
)

_GRAV_INIT: dict[str, Any] = {
    "method": "joint_bias_feedforward_via_position_target",
    "steps": 0,
    "force_limited_joint_steps": 0,
    "max_abs_compensation_torque_nm": 0.0,
}


class _PhysicsRecoveredStall(RuntimeError):
    """Internal signal that a MuJoCo PhysicsError was rolled back cleanly."""


class VLABenchEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """Expose task-safe sensors and pose/gripper motion over RPC on the EGL main thread."""

    def __init__(
        self, env: Any, *, metadata: dict[str, Any], max_episode_steps: int
    ) -> None:
        self._env, self._metadata = env, dict(metadata)
        self._max_episode_steps, self._control_steps = int(max_episode_steps), 0
        self._episode_id = "sim_" + uuid.uuid4().hex
        self._terminated = self._truncated = self._motion_started = False
        self._physics_error = self._instruction = self._motion_id = None
        self._physics_recoveries = 0
        self._finger_target_cmd: np.ndarray | None = None
        self._motion_lock, self._motion_cancelled = threading.Lock(), threading.Event()
        self._gravity_layout: dict[str, np.ndarray] | None = None
        self._gravity_stats = dict(_GRAV_INIT)
        super().__init__()

    def get_env_meta(self) -> dict[str, Any]:
        """Return immutable identity for endpoint compatibility checks."""
        return dict(self._metadata)

    def close(self) -> None:
        self._env.close()

    def reset(self) -> dict[str, Any]:
        """Start a new episode and return its identity."""
        self.begin_motion()
        self._env.reset()
        self._control_steps = 0
        self._episode_id = "sim_" + uuid.uuid4().hex
        self._terminated = self._truncated = False
        self._physics_error = self._finger_target_cmd = None
        self._physics_recoveries = 0
        self._instruction = self._env.task.get_instruction()
        self._gravity_stats = dict(_GRAV_INIT)
        return {
            "episode_id": self._episode_id,
            "task_name": self._metadata["task_name"],
        }

    def get_task_language(self) -> str:
        if self._instruction is None:
            self._instruction = self._env.task.get_instruction()
        return str(self._instruction or "")

    def _task_success(self) -> bool:
        if self._physics_error is not None:
            return False
        return bool(self._env.task.should_terminate_episode(self._env.physics))

    def episode_budget(self) -> dict[str, int]:
        """Return the native control-step counters stored with each observation."""
        rem = max(0, self._max_episode_steps - self._control_steps)
        return {
            "step": self._control_steps,
            "step_limit": self._max_episode_steps,
            "remaining_steps": rem,
        }

    def task_status(self) -> dict[str, Any]:
        """Report native success and terminal flags without advancing the env."""
        ok = self._task_success()
        st: dict[str, Any] = {
            "available": True,
            "episode_id": self._episode_id,
            "control_steps": self._control_steps,
            "step_limit": self._max_episode_steps,
            "episode_status": self.episode_budget(),
            "task_success": ok,
            "terminated": bool(self._terminated or ok),
            "episode_terminated": bool(self._terminated),
            "truncated": bool(self._truncated),
        }
        if self._physics_error is not None:
            st["physics_error"] = self._physics_error
        return st

    def _robot_contacts(self) -> dict[str, Any] | None:
        """Read anonymized finger-pad force contacts and arm obstacle contacts.

        Never exposes MuJoCo object, body, or geom names for scene entities.
        """
        phys = self._env.physics
        d, m = getattr(phys, "data", None), getattr(phys, "model", None)
        if not (
            d is not None
            and m is not None
            and hasattr(d, "ncon")
            and hasattr(d, "contact")
            and hasattr(m, "id2name")
            and hasattr(m, "geom_bodyid")
        ):
            return None
        model_ptr = getattr(m, "ptr", getattr(m, "_model", None))
        data_ptr = getattr(d, "ptr", getattr(d, "_data", None))
        mujoco_mod = None
        mj_forward_ok = False
        if model_ptr is not None and data_ptr is not None:
            import mujoco as mujoco_mod

            # Refresh derived forward dynamics (contact list + efc_force) at the
            # current (qpos, qvel, ctrl) without advancing simulation time. After
            # mj_step integration or DLS IK mj_kinematics, mj_contactForce can
            # otherwise return zeros for actively held objects.
            if (
                hasattr(mujoco_mod, "mj_forward")
                and hasattr(d, "qpos")
                and hasattr(d, "qvel")
                and np.isfinite(d.qpos).all()
                and np.isfinite(d.qvel).all()
            ):
                try:
                    mujoco_mod.mj_forward(model_ptr, data_ptr)
                    mj_forward_ok = True
                except Exception:
                    mj_forward_ok = False

        namespace = self._episode_id
        has_weldid = hasattr(m, "body_weldid")
        # Locate left/right finger body centers for inner-fingertip contact gating.
        finger_mid = finger_axis = None
        finger_half_span = 0.0
        xpos = getattr(d, "xpos", None)
        if xpos is not None and hasattr(m, "name2id"):
            lf_id = rf_id = -1
            for cand in ("franka/left_finger", "left_finger"):
                try:
                    lf_id = int(m.name2id(cand, "body"))
                except Exception:
                    continue
                if lf_id >= 0:
                    break
            for cand in ("franka/right_finger", "right_finger"):
                try:
                    rf_id = int(m.name2id(cand, "body"))
                except Exception:
                    continue
                if rf_id >= 0:
                    break
            if lf_id >= 0 and rf_id >= 0:
                p1 = np.asarray(xpos[lf_id], dtype=float)
                p2 = np.asarray(xpos[rf_id], dtype=float)
                if np.isfinite(p1).all() and np.isfinite(p2).all():
                    diff = p1 - p2
                    span = float(np.linalg.norm(diff))
                    if span >= 1e-4:
                        finger_mid = 0.5 * (p1 + p2)
                        finger_axis = diff / span
                        finger_half_span = 0.5 * span

        pad_contact_map: dict[str, dict[str, dict[str, Any]]] = {
            "left": {},
            "right": {},
        }
        arm_map: dict[tuple[str, str], dict[str, Any]] = {}
        for idx in range(int(d.ncon)):
            c = d.contact[idx]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1_id, b2_id = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            b1 = m.id2name(b1_id, "body") or f"body_{b1_id}"
            b2 = m.id2name(b2_id, "body") or f"body_{b2_id}"
            r1, r2 = "franka" in b1.lower(), "franka" in b2.lower()
            if r1 == r2:
                continue
            dist = float(c.dist)
            if not np.isfinite(dist):
                continue

            # 1) Finger-pad and inner-fingertip force contacts (anonymized token).
            if dist <= 0 and mujoco_mod is not None and mj_forward_ok:
                cpos = np.asarray(getattr(c, "pos", (0.0, 0.0, 0.0)), dtype=float)
                for pad_geom, other_geom in ((g1, g2), (g2, g1)):
                    pad_name = m.id2name(pad_geom, "geom") or ""
                    is_tip_mesh = False
                    if pad_name.endswith("finger1_pad_collision"):
                        side = "left"
                    elif pad_name.endswith("finger2_pad_collision"):
                        side = "right"
                    elif pad_name.endswith("finger1_collision"):
                        side = "left"
                        is_tip_mesh = True
                    elif pad_name.endswith("finger2_collision"):
                        side = "right"
                        is_tip_mesh = True
                    else:
                        continue
                    if is_tip_mesh:
                        # Only accept inner grasping-face/fingertip contacts between
                        # the two jaws; reject outer-back finger bumps.
                        if finger_mid is None or not np.isfinite(cpos).all():
                            continue
                        proj = abs(float(np.dot(cpos - finger_mid, finger_axis)))
                        if proj > finger_half_span + 0.004:
                            continue
                    other_body_id = int(m.geom_bodyid[other_geom])
                    other_body_name = m.id2name(other_body_id, "body") or ""
                    if "franka" in other_body_name.lower():
                        continue
                    root = (
                        int(m.body_weldid[other_body_id])
                        if has_weldid
                        else other_body_id
                    )
                    if root == 0:
                        continue  # Fixed scenery is not a movable payload.
                    force = np.zeros(6, dtype=float)
                    try:
                        mujoco_mod.mj_contactForce(model_ptr, data_ptr, idx, force)
                    except Exception:
                        continue
                    if not np.isfinite(force).all() or force[0] <= 0.02:
                        continue
                    token = hashlib.sha256(f"{namespace}:{root}".encode()).hexdigest()
                    entry = {
                        "token": token,
                        "world_contact_xyz": cpos.tolist(),
                        "normal_force_n": float(force[0]),
                    }
                    prev_entry = pad_contact_map[side].get(token)
                    if (
                        prev_entry is None
                        or entry["normal_force_n"] > prev_entry["normal_force_n"]
                    ):
                        pad_contact_map[side][token] = entry

            # 2) Anonymized non-finger arm obstacle diagnostics (no object names).
            robot_body, other_body_id = (b1, b2_id) if r1 else (b2, b1_id)
            if "finger" in robot_body.lower():
                continue
            other_root = (
                int(m.body_weldid[other_body_id]) if has_weldid else other_body_id
            )
            token_src = (
                f"{namespace}:{other_root}"
                if other_root != 0
                else f"{namespace}:static:{other_body_id}"
            )
            token = hashlib.sha256(token_src.encode()).hexdigest()
            key = (robot_body, token)
            prev = arm_map.get(key)
            if prev is None or dist < prev["min_distance_m"]:
                arm_map[key] = {
                    "robot_body": robot_body,
                    "token": token,
                    "min_distance_m": round(dist, 5),
                }

        def _ord(item: dict[str, Any]) -> tuple[float, str, str]:
            return (item["min_distance_m"], item["robot_body"], item["token"])

        pad_contacts = {
            side: sorted(
                entries.values(),
                key=lambda item: (-item["normal_force_n"], item["token"]),
            )
            for side, entries in pad_contact_map.items()
        }
        return {
            "schema_version": "rpent.pad_contacts.v1",
            "contacts": pad_contacts,
            "control_steps": self._control_steps,
            "arm_contacts": sorted(arm_map.values(), key=_ord)[:8],
            "includes_object_pose_ground_truth": False,
        }

    def _require_active(self) -> None:
        if self.task_status()["task_success"] or self._terminated or self._truncated:
            raise RuntimeError("VLABench episode is terminal")

    def _step(self, action: np.ndarray, *, allow_physics_recovery: bool = False) -> Any:
        self._require_active()
        phys = getattr(self._env, "physics", None)
        d = getattr(phys, "data", None)
        snapshot = None
        if (
            allow_physics_recovery
            and self._physics_recoveries < 20
            and d is not None
            and hasattr(d, "qpos")
            and hasattr(d, "qvel")
            and hasattr(d, "qacc")
            and callable(getattr(phys, "forward", None))
        ):
            act_arr = getattr(d, "act", None)
            ctrl_arr = getattr(d, "ctrl", None)
            snapshot = (
                np.asarray(d.qpos, dtype=float).copy(),
                np.asarray(act_arr, dtype=float).copy()
                if act_arr is not None and len(act_arr)
                else None,
                np.asarray(ctrl_arr, dtype=float).copy()
                if ctrl_arr is not None and len(ctrl_arr)
                else None,
                float(getattr(d, "time", 0.0)),
            )
        saved_grav = dict(self._gravity_stats)
        try:
            ts = self._env.step(action)
        except Exception as exc:
            if type(exc).__name__ == "PhysicsError":
                if snapshot is not None:
                    saved_qpos, saved_act, saved_ctrl, saved_time = snapshot
                    try:
                        d.qpos[:] = saved_qpos
                        d.qvel[:] = 0.0
                        d.qacc[:] = 0.0
                        warmstart = getattr(d, "qacc_warmstart", None)
                        if warmstart is not None and len(warmstart):
                            warmstart[:] = 0.0
                        if saved_act is not None and len(saved_act):
                            d.act[:] = saved_act
                        if saved_ctrl is not None and len(saved_ctrl):
                            d.ctrl[:] = saved_ctrl
                        d.time = saved_time
                        # dm_control raises only when a warning counter rises, and
                        # MuJoCo restarts the counters at 1 on its automatic reset,
                        # so a stale count would hide the next instability.
                        d.warning.number[:] = 0
                        phys.forward()
                        if np.isfinite(d.qpos).all() and np.isfinite(d.qacc).all():
                            robot = self._env.robot
                            hold_arm = np.asarray(robot.get_qpos(phys), dtype=float)
                            hold_fingers = np.asarray(
                                [
                                    float(
                                        np.asarray(
                                            phys.bind(
                                                robot.mjcf_model.find("joint", name)
                                            ).qpos
                                        ).reshape(-1)[0]
                                    )
                                    for name in ("finger_joint1", "finger_joint2")
                                ],
                                dtype=float,
                            )
                            self._gravity_stats.update(saved_grav)
                            self._gravity_stats["steps"] = max(
                                0, int(self._gravity_stats["steps"]) - 1
                            )
                            hold_fingers, _ = self._finger_target("hold", hold_fingers)
                            hold_action = self._gravity_compensated_action(
                                np.concatenate([hold_arm, hold_fingers])
                            )
                            ts_rec = self._env.step(hold_action)
                            self._physics_recoveries += 1
                            self._control_steps += 1
                            ok = self._task_success()
                            if ok or ts_rec.last():
                                self._terminated, self._truncated = ok, not ok
                            elif self._control_steps >= self._max_episode_steps:
                                self._truncated = True
                            raise _PhysicsRecoveredStall(str(exc)) from exc
                    except _PhysicsRecoveredStall:
                        raise
                    except Exception:
                        pass
                self._physics_error = str(exc)
                self._terminated, self._truncated = False, True
            raise
        self._control_steps += 1
        ok = self._task_success()
        if ok or ts.last():
            self._terminated, self._truncated = ok, not ok
        elif self._control_steps >= self._max_episode_steps:
            self._truncated = True
        return ts

    def _camera_id(self, alias: str) -> int:
        if alias not in VLABENCH_NATIVE_CAMERAS:
            raise ValueError(f"unsupported VLABench camera: {alias}")
        name = VLABENCH_NATIVE_CAMERAS[alias]
        cid = self._env.physics.model.name2id(name, "camera")
        if cid < 0:
            raise ValueError(f"VLABench task has no camera named {name!r}")
        return cid

    def _camera_calibration(
        self, cid: int, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray]:
        k, _ = self._env.get_camera_matrix(cid, width, height)
        data = self._env.physics.data
        rot = np.asarray(data.cam_xmat[cid], float).reshape(3, 3)
        pos = np.asarray(data.cam_xpos[cid], float)
        if pos.shape != (3,) or not (np.isfinite(rot).all() and np.isfinite(pos).all()):
            raise RuntimeError("VLABench returned an invalid current camera pose")
        ext = np.eye(4)
        ext[:3, :3], ext[:3, 3] = rot @ np.diag([1.0, -1.0, -1.0]), pos
        return np.asarray(k, float), ext

    def robot_model_state(self) -> dict[str, Any]:
        """Return Franka arm joints, finger widths, contacts, and EEF pose in world."""
        from scipy.spatial.transform import Rotation

        phys, robot = self._env.physics, self._env.robot
        pos = np.asarray(robot.get_end_effector_pos(phys), float)
        qw = np.asarray(robot.get_end_effector_quat(phys), float)
        if qw.shape != (4,) or not np.isfinite(qw).all():
            raise RuntimeError("VLABench returned an invalid end-effector quaternion")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(qw[[1, 2, 3, 0]]).as_matrix()
        pose[:3, 3] = pos
        f_q = [
            float(np.asarray(phys.bind(robot.mjcf_model.find("joint", n)).qpos).flat[0])
            for n in ("finger_joint1", "finger_joint2")
        ]
        arm_q = np.asarray(robot.get_qpos(phys), float)
        ok_a = arm_q.shape == (7,) and np.isfinite(arm_q).all()
        if not (ok_a and np.isfinite(pos).all() and np.isfinite(f_q).all()):
            raise RuntimeError("VLABench returned invalid Franka state")
        st: dict[str, Any] = {
            "schema_version": "rpent.vlabench_model_state.v1",
            "robot": "franka",
            "episode_id": self._episode_id,
            "control_steps": self._control_steps,
            "arm_qpos": arm_q,
            "gripper_qpos": np.asarray(f_q, float),
            "world_from_eef": pose,
        }
        if self._finger_target_cmd is not None:
            st["gripper_target"] = self._finger_target_cmd.copy()
        if (contacts := self._robot_contacts()) is not None:
            st["contacts"] = contacts
        return st

    def sensor_snapshot(
        self,
        cameras: tuple[str, ...] = VLABENCH_CAMERA_NAMES,
        height: int = 512,
        width: int = 512,
    ) -> dict[str, Any]:
        """Render calibrated RGB-D frames for the requested cameras."""
        if type(height) is not int or type(width) is not int or min(height, width) < 32:
            raise ValueError("camera height and width must be integers >= 32")
        if not cameras or len(set(cameras)) != len(cameras):
            raise ValueError("request nonempty unique VLABench cameras")
        phys, frames = self._env.physics, []
        vis_global = getattr(
            getattr(getattr(phys, "model", None), "vis", None), "global_", None
        )
        if vis_global is not None and (
            int(vis_global.offwidth) < width or int(vis_global.offheight) < height
        ):
            vis_global.offwidth = max(int(vis_global.offwidth), width)
            vis_global.offheight = max(int(vis_global.offheight), height)
            free_ctx = getattr(phys, "_free_rendering_contexts", None)
            if getattr(phys, "_contexts", None) is not None and callable(free_ctx):
                free_ctx()
        for alias in cameras:
            cid = self._camera_id(alias)
            rgb = np.asarray(
                phys.render(height=height, width=width, camera_id=cid), np.uint8
            )
            raw_d = phys.render(height=height, width=width, camera_id=cid, depth=True)
            depth = np.asarray(raw_d, np.float32)
            if rgb.shape != (height, width, 3) or depth.shape != (height, width):
                raise RuntimeError(
                    "VLABench render returned an unexpected camera shape"
                )
            k, ext = self._camera_calibration(cid, width, height)
            cal = {
                "intrinsic_K": k,
                "extrinsic_cam2world": ext,
                "height": height,
                "width": width,
            }
            frames.append(
                {
                    "camera": alias,
                    "depth_encoding": "metric_top_down",
                    "rgb_top_down": rgb,
                    "depth_meters": np.where(
                        np.isfinite(depth) & (depth > 0), depth, 0
                    ),
                    "calibration": cal,
                }
            )
        return {
            "episode_id": self._episode_id,
            "observation_id": "obs_" + uuid.uuid4().hex,
            "cameras": frames,
            "robot": {"model": self.robot_model_state()},
            "episode_status": self.episode_budget(),
        }

    def _gravity_layout_for_arm(self) -> dict[str, np.ndarray]:
        if self._gravity_layout is not None:
            return self._gravity_layout
        m = self._env.physics.model
        joints = self._env.robot.joints[: self._env.robot.n_dof]
        if len(joints) != 7:
            raise RuntimeError("VLABench Franka compensation needs 7 arm joints")
        dofs, gains, gears, lims = [], [], [], []
        for idx, j in enumerate(joints):
            jid = int(m.name2id(j.full_identifier, "joint"))
            match = np.flatnonzero(m.actuator_trnid[:, 0] == jid)
            if match.tolist() != [idx]:
                raise RuntimeError(f"Expected one actuator for {j.full_identifier}")
            a = int(match[0])
            g, r = float(m.actuator_gainprm[a, 0]), float(m.actuator_gear[a, 0])
            b = np.asarray(m.actuator_biasprm[a, :3], float)
            ok = (
                np.isfinite(g)
                and g > 0
                and np.isfinite(r)
                and abs(r) >= 1e-8
                and np.allclose(b[:2], [0.0, -g], atol=1e-8)
                and np.isfinite(b[2])
            )
            if not ok:
                raise RuntimeError(f"{j.full_identifier} is not an affine PD actuator")
            lim = tuple(float(v) for v in m.actuator_forcerange[a])
            lims.append(lim if bool(m.actuator_forcelimited[a]) else (-np.inf, np.inf))
            dofs.append(int(m.jnt_dofadr[jid]))
            gains.append(g)
            gears.append(r)
        self._gravity_layout = {
            "dof_addresses": np.asarray(dofs, int),
            "gains": np.asarray(gains, float),
            "gears": np.asarray(gears, float),
            "force_limits": np.asarray(lims, float),
        }
        return self._gravity_layout

    def _gravity_compensated_action(self, action: np.ndarray) -> np.ndarray:
        cmd = np.asarray(action, float).copy()
        if cmd.shape != (9,) or not np.isfinite(cmd).all():
            raise ValueError("joint action must be a finite 9-vector")
        lay = self._gravity_layout_for_arm()
        bias = np.asarray(self._env.physics.data.qfrc_bias[lay["dof_addresses"]], float)
        if not np.isfinite(bias).all():
            raise RuntimeError("MuJoCo returned non-finite generalized bias forces")
        f = bias / lay["gears"]
        c = np.clip(f, lay["force_limits"][:, 0], lay["force_limits"][:, 1])
        cmd[:7] += c / lay["gains"]
        st = self._gravity_stats
        st["steps"] += 1
        st["force_limited_joint_steps"] += int(np.count_nonzero(np.abs(c - f) > 1e-9))
        peak = float(np.max(np.abs(c * lay["gears"])))
        st["max_abs_compensation_torque_nm"] = max(
            st["max_abs_compensation_torque_nm"], peak
        )
        return cmd

    def _finger_target(
        self, gripper: Any, current: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        if gripper == "hold" or (not isinstance(gripper, bool) and gripper == 0):
            cur = (
                self._finger_target_cmd
                if self._finger_target_cmd is not None
                else current
            )
            return np.asarray(cur, float).copy(), False
        if isinstance(gripper, bool) or not isinstance(gripper, (int, float)):
            raise ValueError("gripper must be -1..+1 or 'hold'")
        val = float(gripper)
        if not np.isfinite(val) or not -1 <= val <= 1:
            raise ValueError("gripper must be between -1 and +1")
        return np.full(2, 0.04 * (1.0 - val) / 2.0, float), True

    @staticmethod
    def _franka_joint_limits(
        model: Any, joint_ids: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return effective (lower, upper) limits combining MJCF & Panda stops."""
        n = len(joint_ids)
        lo = (
            FRANKA_JOINT_LOWER[:n].copy()
            if n == len(FRANKA_JOINT_LOWER)
            else np.full(n, -np.pi, dtype=float)
        )
        hi = (
            FRANKA_JOINT_UPPER[:n].copy()
            if n == len(FRANKA_JOINT_UPPER)
            else np.full(n, np.pi, dtype=float)
        )
        for idx, jid in enumerate(joint_ids):
            if bool(model.jnt_limited[jid]):
                jlo, jhi = (
                    float(model.jnt_range[jid][0]),
                    float(model.jnt_range[jid][1]),
                )
                if jhi > jlo:
                    lo[idx] = max(lo[idx], jlo)
                    hi[idx] = min(hi[idx], jhi)
        return lo, hi

    def _solve_dls_step(
        self,
        c_xyz: np.ndarray,
        c_rot: Any,
        wp_xyz: np.ndarray,
        wp_rot: Any,
        *,
        max_iters: int = 4,
        max_joint_step: float = 0.16,
    ) -> tuple[bool, np.ndarray | None]:
        """Franka hardware-limited 6-DoF nullspace DLS IK step."""
        from scipy.spatial.transform import Rotation

        phys, robot = self._env.physics, self._env.robot
        site = getattr(robot, "end_effector_site", None)
        m, d = getattr(phys, "model", None), getattr(phys, "data", None)
        if not (site and m and d and hasattr(m, "ptr") and hasattr(d, "ptr")):
            return False, None
        import mujoco

        sid = int(m.name2id(site.full_identifier, "site"))
        if sid < 0:
            return False, None
        dofs = self._gravity_layout_for_arm()["dof_addresses"]
        jids = [
            int(m.name2id(j.full_identifier, "joint"))
            for j in robot.joints[: robot.n_dof]
        ]
        qadr = np.asarray([int(m.jnt_qposadr[j]) for j in jids], int)
        lo, hi = self._franka_joint_limits(m, jids)
        inner_lo, inner_hi = lo + 0.04, hi - 0.04
        q_nominal = (
            FRANKA_JOINT_NOMINAL
            if len(jids) == len(FRANKA_JOINT_NOMINAL)
            else 0.5 * (lo + hi)
        )
        cur_q = np.asarray(robot.get_qpos(phys), float)
        eff_lo = np.minimum(inner_lo, cur_q)
        eff_hi = np.maximum(inner_hi, cur_q)
        ori_weight = 0.25
        pe0 = wp_xyz - c_xyz
        re0 = (wp_rot * c_rot.inv()).as_rotvec()
        before_c = float(pe0 @ pe0 + (ori_weight**2) * (re0 @ re0))
        saved = d.qpos.copy()
        best_q, best_c = None, before_c - 1e-8
        q_work = cur_q.copy()
        max_total = float(max_joint_step)
        damping = 0.05
        jp = np.zeros((3, int(m.nv)), float)
        jr = np.zeros((3, int(m.nv)), float)
        eye6 = np.eye(6, dtype=float)
        eye_n = np.eye(len(cur_q), dtype=float)
        try:
            for _ in range(max_iters):
                d.qpos[qadr] = q_work
                mujoco.mj_kinematics(m.ptr, d.ptr)
                mujoco.mj_comPos(m.ptr, d.ptr)
                cand_xyz = np.asarray(d.site_xpos[sid], float).copy()
                cand_rot = Rotation.from_matrix(
                    np.asarray(d.site_xmat[sid], float).reshape(3, 3)
                )
                pe = wp_xyz - cand_xyz
                re = (wp_rot * cand_rot.inv()).as_rotvec()
                if np.linalg.norm(pe) < 5e-4 and np.linalg.norm(re) < 2e-3:
                    if best_q is None:
                        best_q = q_work.copy()
                    break
                err = np.r_[pe, re]
                mujoco.mj_jacSite(m.ptr, d.ptr, jp, jr, sid)
                jac = np.vstack([jp[:, dofs], jr[:, dofs]])
                lhs = jac @ jac.T + (damping**2) * eye6
                try:
                    j_pinv = jac.T @ np.linalg.inv(lhs)
                except np.linalg.LinAlgError:
                    break
                null_grad = -0.25 * (q_work - q_nominal)
                margin = 0.25
                low_pen = np.maximum(0.0, (inner_lo + margin) - q_work) / margin
                high_pen = np.maximum(0.0, q_work - (inner_hi - margin)) / margin
                null_grad = null_grad + 0.6 * (low_pen**2 - high_pen**2)
                dq_task = j_pinv @ err
                dq_full = dq_task + (eye_n - j_pinv @ jac) @ null_grad

                improved = False
                for dq in (dq_full, dq_task):
                    if not np.isfinite(dq).all():
                        continue
                    if (mx := float(np.max(np.abs(dq)))) > max_total:
                        dq = dq * (max_total / mx)
                    for alpha in (1.0, 0.5, 0.25):
                        trial_q = np.clip(q_work + alpha * dq, eff_lo, eff_hi)
                        tot_delta = trial_q - cur_q
                        if (max_tot := float(np.max(np.abs(tot_delta)))) > max_total:
                            trial_q = np.clip(
                                cur_q + tot_delta * (max_total / max_tot),
                                eff_lo,
                                eff_hi,
                            )
                        if np.linalg.norm(trial_q - q_work) < 1e-6:
                            continue
                        d.qpos[qadr] = trial_q
                        mujoco.mj_kinematics(m.ptr, d.ptr)
                        t_xyz = np.asarray(d.site_xpos[sid], float).copy()
                        t_rot = Rotation.from_matrix(
                            np.asarray(d.site_xmat[sid], float).reshape(3, 3)
                        )
                        ap = wp_xyz - t_xyz
                        ar = (wp_rot * t_rot.inv()).as_rotvec()
                        cost = float(ap @ ap + (ori_weight**2) * (ar @ ar))
                        if np.isfinite(cost) and cost < best_c:
                            best_c = cost
                            best_q = trial_q.copy()
                            q_work = trial_q
                            improved = True
                            break
                    if improved:
                        break
                if not improved:
                    break
        finally:
            d.qpos[:] = saved
            mujoco.mj_kinematics(m.ptr, d.ptr)
            mujoco.mj_comPos(m.ptr, d.ptr)
        return (False, None) if best_q is None else (True, best_q)

    def _solve_ik_waypoint(
        self,
        c_xyz: np.ndarray,
        c_rot: Any,
        d_xyz: np.ndarray,
        d_rot: Any,
        clip: float,
        jnames: list[str],
        *,
        rot_cap: float = 0.15,
        max_joint_step: float = 0.16,
        xy_scale: float = 1.0,
    ) -> tuple[bool, np.ndarray | None, np.ndarray, Any, str]:
        from scipy.spatial.transform import Rotation

        robot, phys = self._env.robot, self._env.physics
        s_xyz, rv = np.clip(d_xyz, -clip, clip), d_rot.as_rotvec()
        if xy_scale != 1.0:
            s_xyz = s_xyz.copy()
            s_xyz[0] *= xy_scale
            s_xyz[1] *= xy_scale
        if (norm := float(np.linalg.norm(rv))) > rot_cap:
            rv = rv * (rot_cap / norm)

        m = getattr(phys, "model", None)
        d = getattr(phys, "data", None)
        has_mujoco_ptr = (
            getattr(robot, "end_effector_site", None) is not None
            and m is not None
            and d is not None
            and hasattr(m, "ptr")
            and hasattr(d, "ptr")
        )
        if has_mujoco_ptr:
            for sc in (1.0, 0.5):
                wx = c_xyz + s_xyz * sc
                wr = Rotation.from_rotvec(rv * sc) * c_rot
                dok, dq = self._solve_dls_step(
                    c_xyz, c_rot, wx, wr, max_joint_step=max_joint_step
                )
                if dok:
                    return True, dq, wx, wr, ("dls" if sc == 1.0 else "dls_substep")

        cur_q = (
            np.asarray(robot.get_qpos(phys), dtype=float) if has_mujoco_ptr else None
        )
        for sc in (1.0, 0.5, 0.25):
            wx, wr = c_xyz + s_xyz * sc, Rotation.from_rotvec(rv * sc) * c_rot
            q = wr.as_quat()[[3, 0, 1, 2]]
            ok, aq = robot.get_qpos_from_ee_pos(
                physics=phys, pos=wx, quat=q, inplace=False, joint_names=jnames
            )
            if ok:
                if has_mujoco_ptr and len(aq) == len(FRANKA_JOINT_LOWER):
                    q_arr = np.asarray(aq, dtype=float)
                    eff_lo = np.minimum(FRANKA_JOINT_LOWER, cur_q) - 0.05
                    eff_hi = np.maximum(FRANKA_JOINT_UPPER, cur_q) + 0.05
                    if np.any(q_arr < eff_lo) or np.any(q_arr > eff_hi):
                        continue
                    if (
                        cur_q is not None
                        and float(np.max(np.abs(q_arr - cur_q))) > max_joint_step
                    ):
                        continue
                return True, aq, wx, wr, ("native" if sc == 1.0 else "substep")
        fx, fr = c_xyz + s_xyz, Rotation.from_rotvec(rv) * c_rot
        return False, None, fx, fr, "ik_failed"

    @staticmethod
    def _stop_reason(st: dict[str, Any], completed: str) -> str:
        if st["task_success"]:
            return "native_success"
        if st["truncated"]:
            rem = st["episode_status"]["remaining_steps"]
            return "budget_exhausted" if rem == 0 else "environment_terminal"
        return completed

    def _gravity_report(self, start: dict[str, Any]) -> dict[str, Any]:
        st = self._gravity_stats
        return {
            "method": st["method"],
            "steps": st["steps"] - start["steps"],
            "force_limited_joint_steps": st["force_limited_joint_steps"]
            - start["force_limited_joint_steps"],
            "max_abs_compensation_torque_nm": st["max_abs_compensation_torque_nm"],
        }

    def execute_gripper(
        self, *, gripper: float, steps: int = 20, motion_id: str | None = None
    ) -> dict[str, Any]:
        """Hold the arm and drive the fingers for a bounded number of steps."""
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("steps must be an integer from 1 to 1000")
        self._require_active()
        cancelled = self._start_motion(motion_id)
        robot, phys = self._env.robot, self._env.physics
        start = dict(self._gravity_stats)
        arm_q = np.asarray(robot.get_qpos(phys), float)
        init_f = np.asarray(self.robot_model_state()["gripper_qpos"], float)
        ft, explicit = self._finger_target(gripper, init_f)
        # Start from the commanded target when it is tighter than the measured
        # width: ramping from the width would release a held object's preload.
        ramp_f = (
            init_f
            if self._finger_target_cmd is None
            else np.minimum(init_f, self._finger_target_cmd)
        )
        closing_ramp = min(8, steps) if float(np.mean(ft - ramp_f)) < -1e-4 else 0
        used, intr, phys_rec = 0, False, False
        for step_idx in range(steps):
            if cancelled.is_set():
                intr = True
                break
            if closing_ramp > 0 and step_idx < closing_ramp:
                frac = float(step_idx + 1) / float(closing_ramp)
                step_f = ramp_f + frac * (ft - ramp_f)
            else:
                step_f = ft
            action = np.r_[arm_q, step_f]
            try:
                self._step(
                    self._gravity_compensated_action(action),
                    allow_physics_recovery=True,
                )
            except _PhysicsRecoveredStall:
                phys_rec = True
                used += 1
                break
            if explicit and used == 0:
                self._finger_target_cmd = ft.copy()
            used += 1
            if self._terminated or self._truncated:
                break
        st = self.task_status()
        completed = used == steps and not phys_rec
        rec: dict[str, Any] = {
            "ok": completed,
            "interrupted": intr,
            "motion_id": motion_id,
            "commands_completed": completed,
            "requested_steps": steps,
            "episode_status": st["episode_status"],
            "stop_reason": self._stop_reason(
                st,
                "cancelled" if intr else ("stalled" if phys_rec else "completed"),
            ),
            "controller": "vlabench_franka_gripper",
            "steps_used": used,
            "gravity_compensation": self._gravity_report(start),
            "terminated": st["terminated"],
            "truncated": st["truncated"],
        }
        if phys_rec:
            rec["diagnostics"] = {"physics_instability_recovered": True}
        return rec

    @staticmethod
    def _validate_pose_args(
        xyz: list[float],
        quat: list[float],
        max_steps: int,
        tol: float,
        clip: float,
        ori_tol: float,
    ) -> tuple[np.ndarray, Any]:
        from scipy.spatial.transform import Rotation

        t_xyz, t_q = np.asarray(xyz, float), np.asarray(quat, float)
        norm = float(np.linalg.norm(t_q))
        ok_v = t_xyz.shape == (3,) and t_q.shape == (4,)
        if not (ok_v and np.isfinite(t_xyz).all() and np.isfinite(t_q).all()):
            raise ValueError("finite xyz (3) and quaternion_xyzw (4) required")
        if norm < 1e-8 or abs(norm - 1) > 0.01:
            raise ValueError("quaternion_xyzw must be unit length")
        ok_l = (
            type(max_steps) is int
            and 1 <= max_steps <= 1000
            and all(np.isfinite(v) and v > 0 for v in (tol, clip, ori_tol))
        )
        if not ok_l:
            raise ValueError("invalid VLABench servo limits")
        return t_xyz, Rotation.from_quat(t_q / norm)

    def _pose_receipt(self, info: dict[str, Any]) -> dict[str, Any]:
        from scipy.spatial.transform import Rotation

        fst = self.robot_model_state()
        final = np.asarray(fst["world_from_eef"], float)
        axyz, arot = final[:3, 3], Rotation.from_matrix(final[:3, :3])
        dist = float(np.linalg.norm(info["t_xyz"] - axyz))
        ang = float((info["t_rot"] * arot.inv()).magnitude())
        reached = dist <= info["tol"] and ang <= info["ori_tol"]
        st, intr, ik_f = self.task_status(), info["intr"], info["ik_failed"]
        phys_stalled = info["phys_stalled"]
        phys_rec = info["phys_rec"]
        if intr:
            base = "cancelled"
        elif ik_f:
            base = "ik_failed"
        elif phys_stalled:
            base = "stalled"
        elif reached:
            base = "reached"
        else:
            base = "max_steps"
        ok = bool(
            reached
            and not ik_f
            and not intr
            and not phys_stalled
            and info["used"] >= info["close_n"]
        )
        rec: dict[str, Any] = {
            "ok": ok,
            "interrupted": intr,
            "motion_id": info["motion_id"],
            "controller": "vlabench_franka_ik",
            "steps_used": info["used"],
            "max_steps": info["max_steps"],
            "requested_steps": info["max_steps"],
            "episode_status": st["episode_status"],
            "stop_reason": self._stop_reason(st, base),
            "ik_failed": ik_f,
            **({"orientation_symmetry_flip_z_pi": True} if info["sym_flipped"] else {}),
            "final_eef_pos": axyz.tolist(),
            "final_dist_m": dist,
            "final_orientation_error_rad": ang,
            "gravity_compensation": self._gravity_report(info["start"]),
            "terminated": st["terminated"],
            "truncated": st["truncated"],
        }
        if not ok or info["sub_n"] > 0 or info["dls_n"] > 0 or phys_rec:
            diag: dict[str, Any] = {
                "ik_substep_recoveries": info["sub_n"],
                "ik_dls_recoveries": info["dls_n"],
            }
            if phys_rec:
                diag["physics_instability_recovered"] = True
            if "contacts" in fst:
                diag["arm_contacts"] = fst["contacts"]["arm_contacts"]
            rec["diagnostics"] = diag
        return rec

    def execute_pose(
        self,
        *,
        xyz: list[float],
        quaternion_xyzw: list[float],
        gripper: Any = "hold",
        max_steps: int = 180,
        tol: float = 0.012,
        step_clip: float = 0.025,
        ori_tol: float = 0.05,
        allow_ik_symmetry_flip: bool = False,
        motion_id: str | None = None,
    ) -> dict[str, Any]:
        """Servo the end effector toward a world pose with hardware-limited Franka IK."""
        from scipy.spatial.transform import Rotation

        t_xyz, t_rot = self._validate_pose_args(
            xyz, quaternion_xyzw, max_steps, tol, step_clip, ori_tol
        )
        self._require_active()
        cancelled = self._start_motion(motion_id)
        robot, phys = self._env.robot, self._env.physics
        start = dict(self._gravity_stats)
        initial = self.robot_model_state()
        init_g = np.asarray(initial["gripper_qpos"], float)
        f_tgt, explicit = self._finger_target(gripper, init_g)
        init_contacts = (initial.get("contacts") or {}).get("contacts") or {}
        left_toks = {
            c.get("token")
            for c in (init_contacts.get("left") or ())
            if isinstance(c, dict) and c.get("token")
        }
        right_toks = {
            c.get("token")
            for c in (init_contacts.get("right") or ())
            if isinstance(c, dict) and c.get("token")
        }
        has_bilateral = bool(left_toks & right_toks)
        init_mean_g = float(np.mean(init_g))
        prev_closed = (
            self._finger_target_cmd is not None
            and float(self._finger_target_cmd[0]) < 0.015
        )
        is_holding = bool(
            prev_closed and f_tgt[0] < 0.015 and (init_mean_g > 0.0025 or has_bilateral)
        )
        sym_flipped = False
        tried_ik_flip = (not allow_ik_symmetry_flip) or is_holding
        changed = explicit and np.max(np.abs(f_tgt - init_g)) > 1e-6
        close_n = min(max_steps, 15) if changed else 0
        used = sub_n = dls_n = stalled = 0
        ik_failed = intr = phys_stalled = phys_rec = False
        wp_xyz = wp_rot = arm_q = last_err = last_ori_err = prev_xyz = None
        stall_det = PoseStallDetector(
            window=14, min_steps=20, pos_tol_m=0.002, rot_tol_rad=0.02
        )
        wp_tol, wp_ori = max(0.004, min(0.010, step_clip * 0.35)), min(ori_tol, 0.03)
        jnames = [j.full_identifier for j in robot.joints[: robot.n_dof]]
        m = getattr(phys, "model", None)
        d = getattr(phys, "data", None)
        has_realtime_dls = (
            getattr(robot, "end_effector_site", None) is not None
            and m is not None
            and d is not None
            and hasattr(m, "ptr")
            and hasattr(d, "ptr")
        )
        is_wide_hold = bool(is_holding and init_mean_g >= 0.025)
        i_err = np.zeros(3, dtype=float)

        for _ in range(max_steps):
            if cancelled.is_set():
                intr = True
                break
            c_xyz = np.asarray(robot.get_end_effector_pos(phys), float)
            qw = np.asarray(robot.get_end_effector_quat(phys), float)
            c_rot = Rotation.from_quat(qw[[1, 2, 3, 0]])
            d_xyz, d_rot = t_xyz - c_xyz, t_rot * c_rot.inv()
            dist_now = float(np.linalg.norm(d_xyz))
            if dist_now <= tol and float(d_rot.magnitude()) <= ori_tol:
                if used >= close_n:
                    break
                act = np.r_[np.asarray(robot.get_qpos(phys), float), f_tgt]
                try:
                    self._step(
                        self._gravity_compensated_action(act),
                        allow_physics_recovery=True,
                    )
                except _PhysicsRecoveredStall:
                    phys_stalled = True
                    phys_rec = True
                    used += 1
                    break
                if explicit and used == 0:
                    self._finger_target_cmd = f_tgt.copy()
                used += 1
                if self._terminated or self._truncated:
                    break
                continue

            pos_moved = (
                float(np.linalg.norm(c_xyz - prev_xyz))
                if prev_xyz is not None
                else None
            )
            prev_xyz = c_xyz.copy()
            stall_det.record(c_xyz, c_rot.as_matrix())
            if stall_det.is_stalled():
                phys_stalled = True
                break

            eff_clip = step_clip
            eff_rot_cap = 0.15
            eff_max_q = 0.16
            eff_xy_scale = 1.0
            eff_d_xyz = d_xyz.copy()
            if has_realtime_dls:
                if is_holding:
                    if is_wide_hold:
                        if used < 3:
                            eff_clip = min(step_clip, 0.007)
                            eff_rot_cap = 0.05
                        elif used < 7:
                            eff_clip = min(step_clip, 0.014)
                            eff_rot_cap = 0.08
                        else:
                            eff_clip = min(step_clip, 0.022)
                            eff_rot_cap = 0.12
                        eff_max_q = 0.12
                    else:
                        if used < 4:
                            eff_clip = min(step_clip, 0.005)
                            eff_rot_cap = 0.04
                        elif used < 10:
                            eff_clip = min(step_clip, 0.009)
                            eff_rot_cap = 0.06
                        else:
                            eff_clip = min(step_clip, 0.013)
                            eff_rot_cap = 0.08
                        eff_max_q = 0.08
                    d_xy = float(np.hypot(d_xyz[0], d_xyz[1]))
                    if d_xyz[2] > 0.02 and d_xy > 0.05 and used < 8:
                        eff_xy_scale = 0.25
                if dist_now < 0.025 and pos_moved is not None:
                    if pos_moved < 0.004:
                        i_err = np.clip(i_err + 0.35 * d_xyz, -0.015, 0.015)
                    elif float(np.dot(i_err, d_xyz)) < 0.0:
                        i_err = np.clip(i_err + 0.50 * d_xyz, -0.015, 0.015)
                    eff_d_xyz = eff_d_xyz + i_err
                elif dist_now >= 0.030:
                    i_err = np.zeros(3, dtype=float)

            wp_err = (
                float(np.linalg.norm(wp_xyz - c_xyz)) if wp_xyz is not None else None
            )
            wp_ori_err = (
                float((wp_rot * c_rot.inv()).magnitude())
                if wp_rot is not None
                else None
            )
            at_wp = has_realtime_dls or (
                wp_err is not None
                and wp_err <= wp_tol
                and wp_ori_err is not None
                and wp_ori_err <= wp_ori
            )
            if (
                not has_realtime_dls
                and wp_err is not None
                and last_err is not None
                and wp_ori_err is not None
                and last_ori_err is not None
            ):
                pos_prog = last_err - wp_err
                ori_prog = last_ori_err - wp_ori_err
                stalled = stalled + 1 if pos_prog < 0.0002 and ori_prog < 0.002 else 0
            else:
                stalled = 0
            if not has_realtime_dls and wp_err is not None and stalled >= 2:
                at_wp = True
            if wp_xyz is None or at_wp:
                last_err = last_ori_err = None
                stalled = 0
                ok, arm_q, wp_xyz, wp_rot, how = self._solve_ik_waypoint(
                    c_xyz,
                    c_rot,
                    eff_d_xyz,
                    d_rot,
                    eff_clip,
                    jnames,
                    rot_cap=eff_rot_cap,
                    max_joint_step=eff_max_q,
                    xy_scale=eff_xy_scale,
                )
                if not ok and not tried_ik_flip:
                    tried_ik_flip = True
                    alt_rot = flip_goal_local_z_pi(t_rot)
                    alt_d_rot = alt_rot * c_rot.inv()
                    ok, arm_q, wp_xyz, wp_rot, how = self._solve_ik_waypoint(
                        c_xyz,
                        c_rot,
                        eff_d_xyz,
                        alt_d_rot,
                        eff_clip,
                        jnames,
                        rot_cap=eff_rot_cap,
                        max_joint_step=eff_max_q,
                        xy_scale=eff_xy_scale,
                    )
                    if ok:
                        t_rot = alt_rot
                        sym_flipped = True
                if not ok:
                    ik_failed = True
                    break
                sub_n += how == "substep"
                dls_n += how == "dls_substep"
            last_err, last_ori_err = wp_err, wp_ori_err
            action = np.r_[np.asarray(arm_q, float), f_tgt]
            if action.shape != (9,) or not np.isfinite(action).all():
                raise RuntimeError("VLABench Franka IK returned an invalid target")
            if cancelled.is_set():
                intr = True
                break
            try:
                self._step(
                    self._gravity_compensated_action(action),
                    allow_physics_recovery=True,
                )
            except _PhysicsRecoveredStall:
                phys_stalled = True
                phys_rec = True
                used += 1
                break
            if explicit and used == 0:
                self._finger_target_cmd = f_tgt.copy()
            used += 1
            if self._terminated or self._truncated:
                break
        return self._pose_receipt(locals())

    def _register_rpc(self) -> None:
        super()._register_rpc()
        ro = ("sensor_snapshot", "robot_model_state", "task_status")
        rw = ("execute_pose", "execute_gripper", "begin_motion", "cancel_motion")
        self._rpc.update({f"env.{n}": getattr(self, n) for n in (*ro, *rw)})
        self._readonly_methods.update({f"env.{n}" for n in ro})

    def _dispatch_main_thread(
        self, method: str, args: tuple, kwargs: dict, *, session_id: Any = None
    ) -> Any:
        if method == "env.cancel_motion":
            return self.cancel_motion(*args, **kwargs)
        return super()._dispatch_main_thread(
            method, args, kwargs, session_id=session_id
        )

    def begin_motion(self) -> str:
        """Reserve a one-use motion token on the simulation thread."""
        with self._motion_lock:
            self._motion_id, self._motion_started = uuid.uuid4().hex, False
            self._motion_cancelled = threading.Event()
            return self._motion_id

    def cancel_motion(self, *, motion_id: str) -> dict[str, Any]:
        """Request cancellation of the reserved motion; never touches the simulator."""
        with self._motion_lock:
            ok = isinstance(motion_id, str) and motion_id == self._motion_id
            if ok:
                self._motion_cancelled.set()
            return {"motion_id": motion_id, "cancel_requested": ok}

    def _start_motion(self, motion_id: str | None) -> threading.Event:
        if motion_id is None:
            return threading.Event()
        with self._motion_lock:
            if motion_id != self._motion_id or self._motion_started:
                raise ValueError("stale or already consumed motion token")
            self._motion_started = True
            return self._motion_cancelled


def _vlabench_commit(root: Path, installed: bool) -> str | None:
    """Return the HEAD of a VLABench checkout, or the installed package's commit."""
    with suppress(OSError, ValueError, importlib.metadata.PackageNotFoundError):
        if (root.parent / ".git").exists():
            cmd = ["git", "-C", str(root.parent), "rev-parse", "HEAD"]
            out = subprocess.run(cmd, check=False, capture_output=True, text=True)
            head = out.stdout.strip()
            if head:
                return head
            head_file = root.parent / ".git" / "HEAD"
            if head_file.is_file():
                ref = head_file.read_text(encoding="utf-8", errors="ignore").strip()
                if ref.startswith("ref:"):
                    ref_path = root.parent / ".git" / ref.split(":", 1)[1].strip()
                    if ref_path.is_file():
                        return (
                            ref_path.read_text(
                                encoding="utf-8", errors="ignore"
                            ).strip()
                            or None
                        )
                elif ref:
                    return ref
            return None
        if not installed:
            return None
        dist = importlib.metadata.distribution("rpent-vlabench")
        raw = dist.read_text("direct_url.json")
        return (json.loads(raw or "{}").get("vcs_info") or {}).get("commit_id")
    return None


def _task_step_budget(
    vlabench_root: Path, task_name: str, override: int | None = None
) -> dict[str, Any] | None:
    path = vlabench_root / "configs" / "task_config.json"
    if not path.is_file():
        return None
    try:
        from VLABench.configs import name2config
        from VLABench.utils.utils import find_key_by_value

        source = path.read_bytes()
        task_configs = json.loads(source)
        series = find_key_by_value(name2config, task_name)
        configured = (
            task_configs.get(series, {}).get("evaluation", {}).get("max_episode_length")
        )
        official_limit = 200 if configured is None else int(configured)
        effective_limit = DEFAULT_EPISODE_STEPS if override is None else int(override)
        return {
            "official_step_limit": official_limit,
            "step_limit": effective_limit,
            "requested_override": override,
            "matches_official_limit": effective_limit == official_limit,
            "unit": "native_env_step",
            "source": {
                "file": "configs/task_config.json",
                "sha256": hashlib.sha256(source).hexdigest(),
                "task_series": series,
                "field": "evaluation.max_episode_length",
                "evaluator_default_used": configured is None,
            },
        }
    except Exception:
        return None


def make_env(
    task_name: str,
    *,
    vlabench_root: Path | None = None,
    asset_root: Path,
    track: str,
    episode_index: int,
    seed: int,
    eval_unseen: bool,
    max_episode_steps: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construct the VLABench task environment and its run provenance."""
    eff = DEFAULT_EPISODE_STEPS if max_episode_steps is None else max_episode_steps
    if type(eff) is not int or eff <= 0:
        raise ValueError(f"max_episode_steps must be a positive integer, got {eff!r}")
    for name in ("obj", "scenes"):
        path = asset_root / name
        if not path.is_dir():
            raise ValueError(f"missing VLABench asset directory: {path}")
    explicit_root = vlabench_root is not None
    if not explicit_root:
        import VLABench

        vlabench_root = Path(VLABench.__file__).parent.resolve()
    track_path = vlabench_root / "configs" / "evaluation" / "tracks" / f"{track}.json"
    tracks = json.loads(track_path.read_text())
    if task_name not in tracks:
        raise ValueError(f"task {task_name!r} is not included in {track}")
    episodes = tracks[task_name]
    if not 0 <= episode_index < len(episodes):
        raise ValueError(f"episode index must be in [0, {len(episodes) - 1}]")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["VLABENCH_ASSET_ROOT"] = str(asset_root)
    os.environ["VLABENCH_ROOT"] = str(vlabench_root)
    if explicit_root:
        sys.path.insert(0, str(vlabench_root.parent))
    import VLABench  # noqa: F401

    os.environ["VLABENCH_ROOT"] = str(vlabench_root)
    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401
    from VLABench.envs import load_env

    random.seed(seed)
    np.random.seed(seed)
    env = load_env(
        task_name,
        robot="franka",
        time_limit=float("inf"),
        episode_config=episodes[episode_index],
        random_init=False,
        eval=eval_unseen,
        run_mode="eval",
    )
    prov: dict[str, Any] = {
        "max_episode_steps": eff,
        "track_file": track_path.name,
        "track_sha256": hashlib.sha256(track_path.read_bytes()).hexdigest(),
        "vlabench_commit": _vlabench_commit(vlabench_root, not explicit_root),
    }
    if (
        budget := _task_step_budget(vlabench_root, task_name, max_episode_steps)
    ) is not None:
        prov["episode_budget"] = budget
    return env, prov


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add = p.add_argument
    add("--transport", choices=("socket", "http"), default="http")
    add("--host", default="127.0.0.1")
    add("--port", type=int, default=0)
    add("--task-name", required=True)
    add("--track", default=DEFAULT_TRACK)
    add("--episode-index", type=int, default=0)
    add("--seed", type=int, default=42)
    add("--eval-unseen", action="store_true")
    add("--vlabench-root", type=Path, default=None)
    add("--asset-root", type=Path, required=True)
    add("--max-episode-steps", type=int)
    add("--parent-watch", action="store_true")
    a = p.parse_args()
    env, prov = make_env(
        a.task_name,
        vlabench_root=a.vlabench_root.resolve() if a.vlabench_root else None,
        asset_root=a.asset_root.resolve(),
        track=a.track,
        episode_index=a.episode_index,
        seed=a.seed,
        eval_unseen=a.eval_unseen,
        max_episode_steps=a.max_episode_steps,
    )
    ident = env_identity(
        task_name=a.task_name,
        track=a.track,
        episode_index=a.episode_index,
        seed=a.seed,
        eval_unseen=a.eval_unseen,
    )
    fac = VLABenchEnvFacade(
        env, metadata={**ident, **prov}, max_episode_steps=prov["max_episode_steps"]
    )
    fac.serve(
        transport=a.transport, host=a.host, port=a.port, parent_watch=a.parent_watch
    )


if __name__ == "__main__":
    main()
