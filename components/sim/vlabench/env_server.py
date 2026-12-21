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
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin

_GRAV_INIT: dict[str, Any] = {
    "method": "joint_bias_feedforward_via_position_target",
    "steps": 0,
    "force_limited_joint_steps": 0,
    "max_abs_compensation_torque_nm": 0.0,
}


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

    def _robot_contacts(self) -> dict[str, list[dict[str, Any]]] | None:
        phys = self._env.physics
        d, m = getattr(phys, "data", None), getattr(phys, "model", None)
        if not (d and m and hasattr(d, "contact") and hasattr(m, "geom_bodyid")):
            return None
        maps: dict[bool, dict[tuple[str, str, str], dict[str, Any]]] = {
            True: {},
            False: {},
        }
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            i1, i2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            b1, b2 = (
                m.id2name(i1, "body") or f"body_{i1}",
                m.id2name(i2, "body") or f"body_{i2}",
            )
            r1, r2 = "franka" in b1.lower(), "franka" in b2.lower()
            if r1 == r2:
                continue
            og, rb, ob = (g2, b1, b2) if r1 else (g1, b2, b1)
            oname = m.id2name(og, "geom") or f"geom_{og}"
            dist, bucket = float(c.dist), maps["finger" in rb.lower()]
            key = (rb, ob, oname)
            if key not in bucket or dist < bucket[key]["min_distance_m"]:
                bucket[key] = {
                    "robot_body": rb,
                    "other_body": ob,
                    "other_geom": oname,
                    "min_distance_m": round(dist, 5),
                }

        def _ord(x: dict[str, Any]) -> tuple[float, str, str]:
            return (x["min_distance_m"], x["robot_body"], x["other_geom"])

        return {
            "finger_contacts": sorted(maps[True].values(), key=_ord)[:8],
            "arm_contacts": sorted(maps[False].values(), key=_ord)[:8],
        }

    def _require_active(self) -> None:
        if self.task_status()["task_success"] or self._terminated or self._truncated:
            raise RuntimeError("VLABench episode is terminal")

    def _step(self, action: np.ndarray) -> Any:
        self._require_active()
        try:
            ts = self._env.step(action)
        except Exception as exc:
            if type(exc).__name__ == "PhysicsError":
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
        phys, frames = self._env.physics, []
        for alias in cameras:
            cid = self._camera_id(alias)
            rgb = np.asarray(
                phys.render(height=height, width=width, camera_id=cid), np.uint8
            )
            raw_d = phys.render(height=height, width=width, camera_id=cid, depth=True)
            depth = np.asarray(raw_d, np.float32)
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

    def _solve_dls_step(
        self, c_xyz: np.ndarray, c_rot: Any, wp_xyz: np.ndarray, wp_rot: Any
    ) -> tuple[bool, np.ndarray | None]:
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
        jids = [int(m.name2id(j.full_identifier, "joint")) for j in robot.joints[:7]]
        qadr = np.asarray([int(m.jnt_qposadr[j]) for j in jids], int)
        jp, jr = np.zeros((3, int(m.nv))), np.zeros((3, int(m.nv)))
        mujoco.mj_jacSite(m.ptr, d.ptr, jp, jr, sid)
        jac = np.vstack([jp[:, dofs], jr[:, dofs]])
        pe, re = wp_xyz - c_xyz, (wp_rot * c_rot.inv()).as_rotvec()
        try:
            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + 0.0025 * np.eye(6), np.r_[pe, re]
            )
        except np.linalg.LinAlgError:
            return False, None
        if not np.isfinite(dq).all():
            return False, None
        if (mx := float(np.max(np.abs(dq)))) > 0.15:
            dq = dq * (0.15 / mx)
        cur_q, saved = np.asarray(robot.get_qpos(phys), float), d.qpos.copy()
        best_q, best_c = None, float(pe @ pe + 0.04 * (re @ re)) - 1e-8
        try:
            for a in (1.0, 0.5, 0.25):
                cand = cur_q + a * dq
                for i, jid in enumerate(jids):
                    if bool(m.jnt_limited[jid]):
                        cand[i] = float(np.clip(cand[i], *m.jnt_range[jid]))
                if np.linalg.norm(cand - cur_q) < 1e-6:
                    continue
                d.qpos[qadr] = cand
                mujoco.mj_kinematics(m.ptr, d.ptr)
                ap = wp_xyz - np.asarray(d.site_xpos[sid], float)
                srot = Rotation.from_matrix(
                    np.asarray(d.site_xmat[sid], float).reshape(3, 3)
                )
                ar = (wp_rot * srot.inv()).as_rotvec()
                cost = float(ap @ ap + 0.04 * (ar @ ar))
                if np.isfinite(cost) and cost < best_c:
                    best_c, best_q = cost, cand
                    break
        finally:
            d.qpos[:] = saved
            mujoco.mj_kinematics(m.ptr, d.ptr)
        return (False, None) if best_q is None else (True, best_q)

    def _solve_ik_waypoint(
        self,
        c_xyz: np.ndarray,
        c_rot: Any,
        d_xyz: np.ndarray,
        d_rot: Any,
        clip: float,
        jnames: list[str],
    ) -> tuple[bool, np.ndarray | None, np.ndarray, Any, str]:
        from scipy.spatial.transform import Rotation

        robot, phys = self._env.robot, self._env.physics
        s_xyz, rv = np.clip(d_xyz, -clip, clip), d_rot.as_rotvec()
        if (norm := float(np.linalg.norm(rv))) > 0.08:
            rv = rv * (0.08 / norm)
        for sc in (1.0, 0.25):
            wx, wr = c_xyz + s_xyz * sc, Rotation.from_rotvec(rv * sc) * c_rot
            q = wr.as_quat()[[3, 0, 1, 2]]
            ok, aq = robot.get_qpos_from_ee_pos(
                physics=phys, pos=wx, quat=q, inplace=False, joint_names=jnames
            )
            if ok:
                return True, aq, wx, wr, ("native" if sc == 1.0 else "substep")
        fx, fr = c_xyz + s_xyz, Rotation.from_rotvec(rv) * c_rot
        dok, dq = self._solve_dls_step(c_xyz, c_rot, fx, fr)
        return (
            (True, dq, fx, fr, "dls_fallback")
            if dok
            else (False, None, fx, fr, "ik_failed")
        )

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
        self, *, gripper: float, steps: int = 5, motion_id: str | None = None
    ) -> dict[str, Any]:
        """Hold the arm and drive the fingers for a bounded number of steps."""
        if type(steps) is not int or not 1 <= steps <= 1000:
            raise ValueError("steps must be an integer from 1 to 1000")
        self._require_active()
        cancelled = self._start_motion(motion_id)
        robot, phys = self._env.robot, self._env.physics
        start = dict(self._gravity_stats)
        ft, explicit = self._finger_target(
            gripper, self.robot_model_state()["gripper_qpos"]
        )
        action = np.r_[np.asarray(robot.get_qpos(phys), float), ft]
        used, intr = 0, False
        for _ in range(steps):
            if cancelled.is_set():
                intr = True
                break
            self._step(self._gravity_compensated_action(action))
            if explicit and used == 0:
                self._finger_target_cmd = ft.copy()
            used += 1
            if self._terminated or self._truncated:
                break
        st = self.task_status()
        return {
            "ok": used == steps,
            "interrupted": intr,
            "motion_id": motion_id,
            "commands_completed": used == steps,
            "requested_steps": steps,
            "episode_status": st["episode_status"],
            "stop_reason": self._stop_reason(st, "cancelled" if intr else "completed"),
            "controller": "vlabench_franka_gripper",
            "steps_used": used,
            "gravity_compensation": self._gravity_report(start),
            "terminated": st["terminated"],
            "truncated": st["truncated"],
        }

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
        if intr:
            base = "cancelled"
        elif reached:
            base = "reached"
        else:
            base = "ik_failed" if ik_f else "max_steps"
        ok = bool(reached and not ik_f and not intr and info["used"] >= info["close_n"])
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
            "final_eef_pos": axyz.tolist(),
            "final_dist_m": dist,
            "final_orientation_error_rad": ang,
            "gravity_compensation": self._gravity_report(info["start"]),
            "terminated": st["terminated"],
            "truncated": st["truncated"],
        }
        if not ok or info["sub_n"] > 0 or info["dls_n"] > 0:
            diag: dict[str, Any] = {
                "ik_substep_recoveries": info["sub_n"],
                "ik_dls_recoveries": info["dls_n"],
            }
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
        max_steps: int = 150,
        tol: float = 0.012,
        step_clip: float = 0.02,
        ori_tol: float = 0.05,
        motion_id: str | None = None,
    ) -> dict[str, Any]:
        """Servo the end effector toward a world pose with waypointed Franka IK."""
        from scipy.spatial.transform import Rotation

        t_xyz, t_rot = self._validate_pose_args(
            xyz, quaternion_xyzw, max_steps, tol, step_clip, ori_tol
        )
        self._require_active()
        cancelled = self._start_motion(motion_id)
        robot, phys = self._env.robot, self._env.physics
        start = dict(self._gravity_stats)
        init_g = self.robot_model_state()["gripper_qpos"]
        f_tgt, explicit = self._finger_target(gripper, init_g)
        changed = explicit and np.max(np.abs(f_tgt - init_g)) > 1e-6
        close_n = min(max_steps, 5) if changed else 0
        used = sub_n = dls_n = stalled = 0
        ik_failed = intr = False
        wp_xyz = wp_rot = arm_q = last_err = None
        wp_tol, wp_ori = max(0.004, min(0.008, step_clip * 0.25)), min(ori_tol, 0.02)
        jnames = [j.full_identifier for j in robot.joints[: robot.n_dof]]
        for _ in range(max_steps):
            if cancelled.is_set():
                intr = True
                break
            c_xyz = np.asarray(robot.get_end_effector_pos(phys), float)
            qw = np.asarray(robot.get_end_effector_quat(phys), float)
            c_rot = Rotation.from_quat(qw[[1, 2, 3, 0]])
            d_xyz, d_rot = t_xyz - c_xyz, t_rot * c_rot.inv()
            if np.linalg.norm(d_xyz) <= tol and float(d_rot.magnitude()) <= ori_tol:
                if used >= close_n:
                    break
                act = np.r_[np.asarray(robot.get_qpos(phys), float), f_tgt]
                self._step(self._gravity_compensated_action(act))
                if explicit and used == 0:
                    self._finger_target_cmd = f_tgt.copy()
                used += 1
                if self._terminated or self._truncated:
                    break
                continue
            wp_err = (
                float(np.linalg.norm(wp_xyz - c_xyz)) if wp_xyz is not None else None
            )
            if wp_err is not None and last_err is not None:
                stalled = stalled + 1 if last_err - wp_err < 0.0002 else 0
            else:
                stalled = 0
            at_wp = wp_err is not None and (
                stalled >= 2
                or (wp_err <= wp_tol and (wp_rot * c_rot.inv()).magnitude() <= wp_ori)
            )
            if wp_xyz is None or at_wp:
                last_err, stalled = None, 0
                ok, arm_q, wp_xyz, wp_rot, how = self._solve_ik_waypoint(
                    c_xyz, c_rot, d_xyz, d_rot, step_clip, jnames
                )
                if not ok:
                    ik_failed = True
                    break
                sub_n += how == "substep"
                dls_n += how == "dls_fallback"
            last_err = wp_err
            action = np.r_[np.asarray(arm_q, float), f_tgt]
            if action.shape != (9,) or not np.isfinite(action).all():
                raise RuntimeError("VLABench Franka IK returned an invalid target")
            if cancelled.is_set():
                intr = True
                break
            self._step(self._gravity_compensated_action(action))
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


def _vlabench_commit(checkout: Path | None) -> str | None:
    """Return the commit of a VLABench checkout, or of the installed package."""
    if checkout is None:
        with suppress(Exception):
            raw = importlib.metadata.distribution("rpent-vlabench").read_text(
                "direct_url.json"
            )
            return (json.loads(raw or "{}").get("vcs_info") or {}).get("commit_id")
        return None
    try:
        cmd = ["git", "-C", str(checkout), "rev-parse", "HEAD"]
        return (
            subprocess.run(
                cmd, check=False, capture_output=True, text=True
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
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
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["VLABENCH_ASSET_ROOT"] = str(asset_root)
    explicit_root = vlabench_root is not None
    if vlabench_root is None:
        os.environ.pop("VLABENCH_ROOT", None)
        import VLABench

        vlabench_root = Path(VLABench.__file__).resolve().parent
    track_path = vlabench_root / "configs" / "evaluation" / "tracks" / f"{track}.json"
    tracks = json.loads(track_path.read_text())
    if task_name not in tracks:
        raise ValueError(f"task {task_name!r} is not included in {track}")
    episodes = tracks[task_name]
    if not 0 <= episode_index < len(episodes):
        raise ValueError(f"episode index must be in [0, {len(episodes) - 1}]")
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
    prov = {
        "max_episode_steps": eff,
        "track_file": track_path.name,
        "track_sha256": hashlib.sha256(track_path.read_bytes()).hexdigest(),
        "vlabench_commit": _vlabench_commit(
            vlabench_root.parent if explicit_root else None
        ),
    }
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
