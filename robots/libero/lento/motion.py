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

"""Lento OSC motion servos for LIBERO, reusing ``LiberoPrimitives`` stepping.

Rotational commands intentionally keep Lento's ``/ 0.10`` action scaling for
stable OSC rotational dynamics.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rpent.tools.move_to.gripper_symmetry import canonicalize_parallel_jaw_goal
from rpent.tools.move_to.motion_stall import PoseStallDetector

_FRANKA_WRIST_JOINT_INDEX = 6
_FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
_FRANKA_APPROACH_AXIS = (0.0, 0.0, 1.0)

# Lento LIBERO OSC rotational action scaling.
LENTO_ROT_ACTION_SCALE = 0.10
MAX_DELTA_NORM_M = 0.30


@dataclass(frozen=True)
class DynamicMotionConfig:
    """Strongly-typed configuration for Lento dynamic motion & prompting."""

    coarse_step_clip: float | None = None
    dynamic_feedforward: bool = False
    compact_grasp_prompt: bool = False

    def __post_init__(self) -> None:
        if self.coarse_step_clip is not None:
            if isinstance(self.coarse_step_clip, bool) or not isinstance(
                self.coarse_step_clip, (int, float)
            ):
                raise ValueError(
                    "coarse_step_clip must be a finite positive number or None"
                )
            val = float(self.coarse_step_clip)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(
                    "coarse_step_clip must be a finite positive number or None"
                )
            object.__setattr__(self, "coarse_step_clip", min(0.05, val))
        object.__setattr__(self, "dynamic_feedforward", bool(self.dynamic_feedforward))
        object.__setattr__(
            self, "compact_grasp_prompt", bool(self.compact_grasp_prompt)
        )

    @classmethod
    def preset_dynamic_opt(cls) -> DynamicMotionConfig:
        """Return the tuned dynamic-target preset."""
        return cls(
            coarse_step_clip=0.045,
            dynamic_feedforward=True,
            compact_grasp_prompt=True,
        )


def pitch_of_quat(quat_xyzw: Any) -> float:
    """LIBERO native pitch: ``atan2(R[1,2], -R[2,2])`` (not Euler Y)."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    rot = Rotation.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
    return float(np.arctan2(rot[1, 2], -rot[2, 2]))


def yaw_of_quat(quat_xyzw: Any) -> float:
    """LIBERO native world-Z yaw: ``atan2(R[1,0], R[0,0])``."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    rot = Rotation.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle difference into ``[-pi, pi)``."""
    return float((float(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi)


def resolve_gripper_cmd(gripper: float | int | str) -> float:
    """Map ``"hold"`` -> ``0.0`` (preserves actuator preload) or validate float in ``[-1, 1]``."""
    if isinstance(gripper, str):
        if gripper != "hold":
            raise ValueError("gripper must be 'hold' or a finite number in [-1, 1]")
        return 0.0
    if isinstance(gripper, bool) or not isinstance(
        gripper, (int, float, np.integer, np.floating)
    ):
        raise ValueError("gripper must be 'hold' or a finite number in [-1, 1]")
    val = float(gripper)
    if not math.isfinite(val) or not -1.0 <= val <= 1.0:
        raise ValueError("gripper must be 'hold' or a finite number in [-1, 1]")
    return val


def _record_gripper_cmd(primitives: Any, grip_cmd: float) -> None:
    if grip_cmd != 0.0:
        primitives._lento_last_gripper_cmd = float(grip_cmd)


def _has_pad_contact(primitives: Any) -> bool | None:
    getter = getattr(primitives.env, "get_pad_contacts", None)
    if not callable(getter):
        return None
    raw = getter()
    if not isinstance(raw, dict):
        return None
    contacts = raw.get("contacts")
    if not isinstance(contacts, dict):
        return None
    left = contacts.get("left")
    right = contacts.get("right")
    if not isinstance(left, list) or not isinstance(right, list):
        return None
    return bool(left or right)


def _allow_symmetry_flip(primitives: Any, grip_cmd: float) -> bool:
    """Allow symmetry flip on explicit open or confirmed empty-hand hold."""
    if grip_cmd < 0.0:
        return True
    if grip_cmd > 0.0:
        return False
    pad_contact = _has_pad_contact(primitives)
    if pad_contact is True:
        return False
    last_cmd = getattr(primitives, "_lento_last_gripper_cmd", None)
    if last_cmd is not None:
        return float(last_cmd) < 0.0
    return pad_contact is False


def _validate_xyz(xyz: Any, name: str = "xyz") -> np.ndarray:
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be 3 finite numbers")
    return arr


def _validate_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive number")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return out


def _read_eef_pos(primitives: Any) -> np.ndarray:
    raw = primitives.env.raw_obs()
    pos = np.asarray(raw["robot0_eef_pos"], dtype=np.float64)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("finite measured robot0_eef_pos required")
    return pos


def _cached_eef_pos(primitives: Any) -> np.ndarray:
    cached = getattr(primitives, "_last_obs_eef_pos", None)
    if cached is not None:
        pos = np.asarray(cached, dtype=np.float64)
        if pos.shape == (3,) and np.isfinite(pos).all():
            return pos
    return _read_eef_pos(primitives)


def effective_step_clip(
    dist_m: float,
    base_step_clip: float,
    *,
    coarse_step_clip: float | None = None,
    fine_radius_m: float = 0.045,
    min_radius_m: float = 0.015,
) -> float:
    """Return a coarse-to-fine per-step translation cap in meters."""
    base = float(base_step_clip)
    if coarse_step_clip is None:
        return base
    coarse = float(coarse_step_clip)
    if not math.isfinite(coarse) or coarse <= base:
        return base
    d = float(dist_m)
    if not math.isfinite(d) or d >= fine_radius_m:
        return coarse
    if d <= min_radius_m:
        return base
    alpha = (d - min_radius_m) / max(fine_radius_m - min_radius_m, 1e-9)
    return float(base + alpha * (coarse - base))


def move_to_lento(
    primitives: Any,
    xyz: Any,
    *,
    max_steps: int = 80,
    gripper: float | str = "hold",
    step_clip: float = 0.025,
    tol: float = 0.012,
    action_scale: float = 0.05,
    coarse_step_clip: float | None = None,
    on_step: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Position-only OSC servo with Lento ``gripper="hold"`` semantics."""
    target = _validate_xyz(xyz, "xyz")
    if type(max_steps) is not int or not 1 <= max_steps <= 1000:
        raise ValueError("max_steps must be an integer in [1, 1000]")
    step_clip = _validate_positive(step_clip, "step_clip")
    if coarse_step_clip is not None:
        coarse_step_clip = _validate_positive(coarse_step_clip, "coarse_step_clip")
    tol = _validate_positive(tol, "tol")
    action_scale = _validate_positive(action_scale, "action_scale")
    grip_cmd = resolve_gripper_cmd(gripper)

    steps_used = 0
    cur = _read_eef_pos(primitives)
    stall_det = PoseStallDetector()
    stall_det.record(cur)
    arm_stalled = False
    for _ in range(max_steps):
        diff = target - cur
        dist_m = float(np.linalg.norm(diff))
        if dist_m < tol:
            break
        if primitives.env.terminated or primitives.env.truncated:
            break
        if stall_det.is_stalled():
            arm_stalled = True
            break
        step_lim = effective_step_clip(
            dist_m, step_clip, coarse_step_clip=coarse_step_clip
        )
        step_dxyz = np.clip(diff, -step_lim, step_lim)
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(step_dxyz / action_scale, -1.0, 1.0)
        action[6] = grip_cmd
        primitives._step_env(action)
        _record_gripper_cmd(primitives, grip_cmd)
        steps_used += 1
        if on_step is not None:
            on_step()
        cur = _cached_eef_pos(primitives)
        stall_det.record(cur)
        if primitives.env.terminated or primitives.env.truncated:
            break

    final = _read_eef_pos(primitives) if steps_used > 0 else cur
    final_dist_m = float(np.linalg.norm(target - final))
    ok = bool(final_dist_m <= tol)
    out = {
        "name": "move_to",
        "target_xyz": target.tolist(),
        "final_eef_pos": final.tolist(),
        "final_dist_m": final_dist_m,
        "ok": ok,
        "steps_used": steps_used,
        "max_steps": max_steps,
        "terminated": bool(primitives.env.terminated),
        "truncated": bool(primitives.env.truncated),
    }
    if arm_stalled and not ok:
        out["stalled"] = True
        out["stop_reason"] = "arm_stalled_or_unreachable"
    return out


def move_pose_lento(
    primitives: Any,
    xyz: Any,
    *,
    quaternion_xyzw: Any = None,
    target_pitch: float | None = None,
    target_yaw: float | None = None,
    gripper: float | str = "hold",
    step_clip: float = 0.02,
    pitch_step: float = 0.08,
    yaw_step: float = 0.08,
    tol: float = 0.012,
    ori_tol: float = 0.05,
    action_scale: float = 0.05,
    max_steps: int = 150,
    coarse_step_clip: float | None = None,
    on_step: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Joint position + orientation OSC servo (full SO(3) quaternion or pitch/yaw)."""
    target = _validate_xyz(xyz, "xyz")
    if type(max_steps) is not int or not 1 <= max_steps <= 1000:
        raise ValueError("max_steps must be an integer in [1, 1000]")
    step_clip = _validate_positive(step_clip, "step_clip")
    if coarse_step_clip is not None:
        coarse_step_clip = _validate_positive(coarse_step_clip, "coarse_step_clip")
    pitch_step = _validate_positive(pitch_step, "pitch_step")
    yaw_step = _validate_positive(yaw_step, "yaw_step")
    tol = _validate_positive(tol, "tol")
    ori_tol = _validate_positive(ori_tol, "ori_tol")
    action_scale = _validate_positive(action_scale, "action_scale")
    grip_cmd = resolve_gripper_cmd(gripper)

    if quaternion_xyzw is not None:
        if target_pitch is not None or target_yaw is not None:
            raise ValueError("choose quaternion_xyzw or target_pitch/target_yaw")
        q_goal = np.asarray(quaternion_xyzw, dtype=np.float64)
        if (
            q_goal.shape != (4,)
            or not np.isfinite(q_goal).all()
            or abs(float(np.linalg.norm(q_goal)) - 1.0) > 0.01
        ):
            raise ValueError("finite unit quaternion_xyzw required")
        goal = Rotation.from_quat(q_goal)
        init_obs = primitives.env.raw_obs()
        init_q = init_obs.get("robot0_joint_pos")
        wrist_j7 = (
            float(init_q[_FRANKA_WRIST_JOINT_INDEX])
            if init_q is not None and len(init_q) > _FRANKA_WRIST_JOINT_INDEX
            else None
        )
        allow_sym = _allow_symmetry_flip(primitives, grip_cmd)
        goal, sym_flipped = canonicalize_parallel_jaw_goal(
            Rotation.from_quat(init_obs["robot0_eef_quat"]),
            goal,
            approach_axis=_FRANKA_APPROACH_AXIS,
            wrist_joint_rad=wrist_j7,
            wrist_limits_rad=_FRANKA_WRIST_LIMITS_RAD,
            allow_flip=allow_sym,
        )
        rot_step = min(pitch_step, yaw_step)
        used = 0
        stall_det = PoseStallDetector()
        arm_stalled = False
        for _ in range(max_steps):
            obs = primitives.env.raw_obs()
            cur_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            cur_rot = Rotation.from_quat(obs["robot0_eef_quat"])
            stall_det.record(cur_pos, cur_rot.as_matrix())
            diff = target - cur_pos
            error = (goal * cur_rot.inv()).as_rotvec()
            if (
                float(np.linalg.norm(diff)) < tol
                and float(np.linalg.norm(error)) < ori_tol
            ):
                break
            if primitives.env.terminated or primitives.env.truncated:
                break
            if stall_det.is_stalled():
                arm_stalled = True
                break
            step_lim = effective_step_clip(
                float(np.linalg.norm(diff)),
                step_clip,
                coarse_step_clip=coarse_step_clip,
            )
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(
                np.clip(diff, -step_lim, step_lim) / action_scale, -1.0, 1.0
            )
            err_norm = float(np.linalg.norm(error))
            increment = error * min(1.0, rot_step / max(err_norm, 1e-12))
            action[3:6] = np.clip(increment / LENTO_ROT_ACTION_SCALE, -1.0, 1.0)
            action[6] = grip_cmd
            primitives._step_env(action)
            _record_gripper_cmd(primitives, grip_cmd)
            used += 1
            if on_step is not None:
                on_step()
            if primitives.env.terminated or primitives.env.truncated:
                break
        obs = primitives.env.raw_obs()
        final_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        final_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
        distance = float(np.linalg.norm(target - final_pos))
        angle = float((goal * Rotation.from_quat(final_quat).inv()).magnitude())
        ok = bool(distance <= tol and angle <= ori_tol)
        out = {
            "name": "move_pose",
            "final_eef_pos": final_pos.tolist(),
            "final_dist_m": distance,
            "final_orientation_error_rad": angle,
            "final_quaternion_xyzw": final_quat.tolist(),
            "ok": ok,
            "steps_used": used,
            "terminated": bool(primitives.env.terminated),
            "truncated": bool(primitives.env.truncated),
        }
        if sym_flipped:
            out["orientation_symmetry_flip_z_pi"] = True
        if arm_stalled and not ok:
            out["stalled"] = True
            out["stop_reason"] = "arm_stalled_or_unreachable"
        return out

    if target_pitch is not None and not math.isfinite(float(target_pitch)):
        raise ValueError("target_pitch must be finite")
    if target_yaw is not None and not math.isfinite(float(target_yaw)):
        raise ValueError("target_yaw must be finite")

    used = 0
    stall_det = PoseStallDetector()
    arm_stalled = False
    for _ in range(max_steps):
        obs = primitives.env.raw_obs()
        cur = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        q = obs["robot0_eef_quat"]
        stall_det.record(cur, Rotation.from_quat(q).as_matrix())
        diff = target - cur
        dist = float(np.linalg.norm(diff))
        p_err = (
            0.0
            if target_pitch is None
            else wrap_angle(float(target_pitch) - pitch_of_quat(q))
        )
        y_err = (
            0.0
            if target_yaw is None
            else wrap_angle(float(target_yaw) - yaw_of_quat(q))
        )
        if dist < tol and abs(p_err) < ori_tol and abs(y_err) < ori_tol:
            break
        if primitives.env.terminated or primitives.env.truncated:
            break
        if stall_det.is_stalled():
            arm_stalled = True
            break
        step_lim = effective_step_clip(
            dist, step_clip, coarse_step_clip=coarse_step_clip
        )
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(
            np.clip(diff, -step_lim, step_lim) / action_scale, -1.0, 1.0
        )
        action[3] = float(
            np.clip(
                np.clip(p_err, -pitch_step, pitch_step) / LENTO_ROT_ACTION_SCALE,
                -1.0,
                1.0,
            )
        )
        action[5] = float(
            np.clip(
                np.clip(y_err, -yaw_step, yaw_step) / LENTO_ROT_ACTION_SCALE,
                -1.0,
                1.0,
            )
        )
        action[6] = grip_cmd
        primitives._step_env(action)
        _record_gripper_cmd(primitives, grip_cmd)
        used += 1
        if on_step is not None:
            on_step()
        if primitives.env.terminated or primitives.env.truncated:
            break

    obs = primitives.env.raw_obs()
    final_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    final_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    final_dist = float(np.linalg.norm(target - final_pos))
    final_p_err = (
        0.0
        if target_pitch is None
        else wrap_angle(float(target_pitch) - pitch_of_quat(final_quat))
    )
    final_y_err = (
        0.0
        if target_yaw is None
        else wrap_angle(float(target_yaw) - yaw_of_quat(final_quat))
    )
    ok = bool(
        final_dist <= tol
        and abs(final_p_err) <= ori_tol
        and abs(final_y_err) <= ori_tol
    )
    out = {
        "name": "move_pose",
        "final_eef_pos": final_pos.tolist(),
        "final_dist_m": final_dist,
        "final_pitch": round(pitch_of_quat(final_quat), 4),
        "final_yaw": round(yaw_of_quat(final_quat), 4),
        "ok": ok,
        "steps_used": used,
        "terminated": bool(primitives.env.terminated),
        "truncated": bool(primitives.env.truncated),
    }
    if arm_stalled and not ok:
        out["stalled"] = True
        out["stop_reason"] = "arm_stalled_or_unreachable"
    return out


def move_delta_lento(
    primitives: Any,
    dxyz: Any,
    *,
    gripper: float | str = "hold",
    max_steps: int = 120,
    step_clip: float = 0.008,
    tol: float = 0.003,
    coarse_step_clip: float | None = None,
    on_step: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Pure world-XYZ relative increment, preserving orientation and grip."""
    delta = _validate_xyz(dxyz, "dxyz")
    norm = float(np.linalg.norm(delta))
    if (
        not 0.0 < norm <= MAX_DELTA_NORM_M
        or type(max_steps) is not int
        or not 1 <= max_steps <= 1000
        or not math.isfinite(step_clip)
        or not 0.0 < step_clip <= 0.025
        or not math.isfinite(tol)
        or not 0.0 < tol <= 0.02
    ):
        raise ValueError(
            "bounded finite nonzero XYZ increment (<= 0.30 m) and servo limits required"
        )
    resolve_gripper_cmd(gripper)
    if primitives.env.terminated or primitives.env.truncated:
        raise ValueError("episode terminal; no relative control executed")

    measured = primitives.env.raw_obs()
    current = np.asarray(measured["robot0_eef_pos"], dtype=np.float64)
    fingers = np.asarray(measured["robot0_gripper_qpos"], dtype=np.float64)
    if (
        current.shape != (3,)
        or fingers.shape != (2,)
        or not np.isfinite(current).all()
        or not np.isfinite(fingers).all()
    ):
        raise ValueError("finite measured robot position and fingers required")
    target = current + delta
    result = move_to_lento(
        primitives,
        target.tolist(),
        max_steps=max_steps,
        gripper=gripper,
        step_clip=step_clip,
        tol=tol,
        **(
            {"coarse_step_clip": coarse_step_clip}
            if coarse_step_clip is not None
            else {}
        ),
        on_step=on_step,
    )
    return {
        **result,
        "name": "move_delta",
        "dxyz": delta.tolist(),
        "ok": bool(result["final_dist_m"] <= tol),
        "coordinate_frame": "world",
        "gripper_preserved": gripper == "hold",
        "collision_checked": False,
    }


def set_gripper_lento(
    primitives: Any,
    *,
    gripper: float,
    steps: int = 5,
    on_step: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Hold current EEF pose and drive the gripper command for ``steps`` steps."""
    if isinstance(gripper, bool) or not isinstance(
        gripper, (int, float, np.integer, np.floating)
    ):
        raise ValueError("gripper must be a finite number")
    g = float(gripper)
    if not math.isfinite(g):
        raise ValueError("gripper must be a finite number")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")

    used = 0
    for _ in range(steps):
        if primitives.env.terminated or primitives.env.truncated:
            break
        action = np.zeros(7, dtype=np.float32)
        action[6] = g
        primitives._step_env(action)
        _record_gripper_cmd(primitives, g)
        used += 1
        if on_step is not None:
            on_step()
        if primitives.env.terminated or primitives.env.truncated:
            break

    return {
        "name": "set_gripper",
        "gripper": g,
        "steps": steps,
        "steps_used": used,
        "terminated": bool(primitives.env.terminated),
        "truncated": bool(primitives.env.truncated),
    }
