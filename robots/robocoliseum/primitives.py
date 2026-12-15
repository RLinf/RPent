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

"""Plan G2 TCP trajectories and step participating arms on one native clock."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.tools.lento.gripper_symmetry import (
    G2_WRIST_LIMITS_RAD,
    canonicalize_parallel_jaw_goal,
)

from components.sim.robocoliseum.kinematics import (
    ARMS,
    G2_GRIPPER_JOINT,
    G2_WAIST_YAW_LIMITS,
    joint_gripper_target,
)

_STALL_WINDOW = 12
_STALL_POS_M = 0.0015
_STALL_ROT_RAD = 0.015
_FREE_STEP_CLIP_M = 0.03
_HOLD_STEP_CLIP_M = 0.02
_SOFT_START_DIST_M = 0.04
_SOFT_START_STEP_M = 0.008
_FREE_EASE_IN_DIST_M = 0.02
_FREE_EASE_IN_STEP_M = 0.01
_SOFT_END_DIST_M = 0.03
_SOFT_END_STEP_M = 0.008
_FREE_MACRO_DIST_M = 0.06
_FREE_ROT_STEP_RAD = 0.20
_HOLD_ROT_STEP_RAD = 0.08
_HOLD_JOINT_STEP_RAD = 0.06
_GRIPPER_OPEN_RAMP_MAX_STEPS = 12
_GRIPPER_CLOSE_RAMP_MAX_STEPS = 10
_WAIST_FREE_STEP_RAD = 0.05
_WAIST_HOLD_STEP_RAD = 0.03
_WAIST_STALL_RAD = 0.005
_HOLD_WRIST_TILT_MAX_RAD = math.radians(20.0)
_HOLD_DELTA_WRIST_TILT_MAX_RAD = math.radians(10.0)
_TOPDOWN_ARC_HORIZ_MIN_M = 0.08
_TOPDOWN_ARC_CLEARANCE_M = 0.055


def _status_done(st: dict[str, Any]) -> bool:
    return bool(st["terminated"] or st["truncated"] or st["task_success"])


def motion_goal(
    act: Any,
    xyz: Any,
    pose: np.ndarray,
    arm: str,
    *,
    allow_symmetry_flip: bool = True,
    wrist_joint_rad: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolve a public target against the measured start pose."""
    goal = pose.copy()
    start_rot = Rotation.from_matrix(pose[:3, :3])
    if act.primitive == "move_delta":
        goal[:3, 3] += act.dxyz
        if act.rotation_vector_world is not None:
            raw_goal_rot = (
                Rotation.from_rotvec(np.asarray(act.rotation_vector_world, dtype=float))
                * start_rot
            )
        else:
            raw_goal_rot = start_rot
    else:
        if xyz is not None:
            goal[:3, 3] = xyz
        raw_goal_rot = (
            Rotation.from_quat(act.quaternion_xyzw)
            if act.quaternion_xyzw is not None
            else start_rot
        )
    canon_rot, sym_flipped = canonicalize_parallel_jaw_goal(
        start_rot,
        raw_goal_rot,
        wrist_joint_rad=wrist_joint_rad,
        wrist_limits_rad=G2_WRIST_LIMITS_RAD,
        allow_flip=allow_symmetry_flip,
    )
    goal[:3, :3] = canon_rot.as_matrix()
    args: dict[str, Any] = {
        "arm": arm,
        "xyz": goal[:3, 3].tolist(),
        "quaternion_xyzw": canon_rot.as_quat().tolist(),
        "gripper": act.gripper,
        "max_steps": act.max_steps or 150,
        "tol": act.tol,
        "ori_tol": act.ori_tol or 0.05,
    }
    if sym_flipped:
        args["orientation_symmetry_flip_z_pi"] = True
    return goal, args


def _gripper_currently_closed(
    model: dict[str, Any], arm: str, open_angle: float
) -> bool:
    thresh = float(open_angle) - 0.10
    measured = (model.get("gripper_joint_positions") or {}).get(G2_GRIPPER_JOINT[arm])
    if measured is not None and float(measured) < thresh:
        return True
    target = (model.get("gripper_targets") or {}).get(arm)
    return target is not None and float(target) < thresh


def _is_holding_motion(
    act: Any, model: dict[str, Any], arm: str, open_angle: float
) -> bool:
    if act.gripper in (-1, 1):
        return act.gripper == 1
    return _gripper_currently_closed(model, arm, open_angle)


def _waypoints(
    start: np.ndarray,
    goal: np.ndarray,
    step_clip: float,
    budget: int,
    *,
    soft_start_dist: float = 0.0,
    soft_start_step: float | None = None,
    soft_end_dist: float = 0.0,
    soft_end_step: float | None = None,
    rot_step: float = _FREE_ROT_STEP_RAD,
) -> list[Any]:
    translation = goal[:3, 3] - start[:3, 3]
    dist = float(np.linalg.norm(translation))
    rotvec = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
    rot_steps = math.ceil(float(np.linalg.norm(rotvec)) / rot_step)
    use_start = (
        soft_start_dist > 0.0
        and soft_start_step is not None
        and soft_start_step < step_clip
    )
    use_end = (
        soft_end_dist > 0.0 and soft_end_step is not None and soft_end_step < step_clip
    )
    if dist > 1e-9 and (use_start or use_end):
        d_start = min(dist, soft_start_dist) if use_start else 0.0
        d_end = min(dist - d_start, soft_end_dist) if use_end else 0.0
        d_mid = max(0.0, dist - d_start - d_end)
        parts, pos = [], 0.0
        for seg_d, seg_step in (
            (d_start, soft_start_step),
            (d_mid, step_clip),
            (d_end, soft_end_step),
        ):
            if seg_d > 1e-9:
                assert seg_step is not None
                n = max(1, math.ceil(seg_d / seg_step))
                parts.append(pos + np.linspace(seg_d / n, seg_d, n))
                pos += seg_d
        distances = np.concatenate(parts) if parts else np.array([dist])
        if len(distances) < rot_steps:
            fraction = np.arange(1, min(budget, rot_steps) + 1) / rot_steps
        else:
            fraction = distances[:budget] / dist
    else:
        count = max(1, math.ceil(dist / step_clip), rot_steps)
        fraction = np.arange(1, min(budget, count) + 1) / count
    path = np.repeat(np.eye(4)[None], len(fraction), axis=0)
    path[:, :3, 3] = start[:3, 3] + fraction[:, None] * translation
    path[:, :3, :3] = (
        Rotation.from_rotvec(fraction[:, None] * rotvec).as_matrix() @ start[:3, :3]
    )
    return path.tolist()


def _tcp_error(goal: np.ndarray, measured: Any) -> tuple[float, float]:
    actual = np.asarray(measured)
    distance = np.linalg.norm(goal[:3, 3] - actual[:3, 3])
    angle = Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).magnitude()
    return float(distance), float(angle)


def _gripper_feedback(
    state: dict[str, Any], arm: str, angles: deque[float]
) -> dict[str, Any]:
    angle = float(state["gripper_joint_positions"][G2_GRIPPER_JOINT[arm]])
    target = float(state["gripper_targets"][arm])
    angles.append(angle)
    error = abs(angle - target)
    return {
        "target_rad": target,
        "measured_rad": angle,
        "abs_error_rad": error,
        "at_target": error <= 0.01,
        "stable": (
            bool(np.all(np.abs(np.diff(angles)) <= 0.001))
            if len(angles) == angles.maxlen
            else None
        ),
    }


@dataclass
class _ArmPath:
    boundary: dict[str, Any]
    joints: list[Any] | None
    gripper: float | None
    max_steps: int
    goal: np.ndarray | None = None
    tol: float = 0.0
    ori_tol: float = 0.0
    gripper_ramp: list[float] | None = None
    _tracking_poses: deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=_STALL_WINDOW), repr=False
    )

    def __len__(self) -> int:
        return self.max_steps if self.joints is None else len(self.joints)

    def _is_stalled(self, measured: Any) -> bool:
        pose = np.asarray(measured, dtype=float).copy()
        self._tracking_poses.append(pose)
        if len(self._tracking_poses) < _STALL_WINDOW:
            return False
        hist = list(self._tracking_poses)
        if any(
            pos >= _STALL_POS_M or rot >= _STALL_ROT_RAD
            for pos, rot in (
                _tcp_error(hist[0], pose),
                *(_tcp_error(a, b) for a, b in zip(hist, hist[1:])),
            )
        ):
            return False
        return True

    def update_receipt(self, receipt: dict[str, Any], measured: Any) -> None:
        count = receipt["executed_steps"]
        if count < len(self):
            return
        if self.goal is None:
            receipt["stop_reason"] = "completed"
            return
        distance, angle = _tcp_error(self.goal, measured)
        receipt.update(at_stop_dist_m=distance, at_stop_orientation_error_rad=angle)
        if distance <= self.tol and angle <= self.ori_tol:
            receipt["stop_reason"] = "target_reached"
        elif self._is_stalled(measured):
            receipt["stalled"] = True
            receipt["stop_reason"] = "stalled"
        elif count >= self.max_steps:
            receipt["stop_reason"] = "act_budget_exhausted"


class RoboColiseumPrimitives:
    """Dual-arm and waist motion planner/executor over ``RoboColiseumEnvClient``."""

    def __init__(
        self, env: Any, default_arm: str, open_angle: float, check_cancelled: Any
    ) -> None:
        self.env = env
        self.default_arm = default_arm
        self.open_angle = open_angle
        self._check_cancelled = check_cancelled
        self.native_actions = 0

    @staticmethod
    def _identity(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "episode_id": state["episode_id"],
            "control_steps": state["control_steps"],
        }

    def prepare_motion(
        self,
        act: Any,
        xyz: Any,
        model: dict[str, Any],
        arm: str,
        *,
        allow_wrist_tilt_fallback: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        start = np.array(model["arms"][arm]["world_from_tool"])
        holding = _is_holding_motion(act, model, arm, self.open_angle)
        has_fixed_attachment = bool((model.get("fixed_attachments") or {}).get(arm))
        arm_q = model["arms"][arm].get("joint_qpos_rad")
        wrist_q = float(arm_q[-1]) if arm_q is not None and len(arm_q) > 0 else None
        goal, args = motion_goal(
            act,
            xyz,
            start,
            arm,
            allow_symmetry_flip=(not holding and not has_fixed_attachment),
            wrist_joint_rad=wrist_q,
        )
        dist = float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
        fields_set = getattr(act, "model_fields_set", ())
        explicit_clip = "step_clip" in fields_set
        rot_step = _HOLD_ROT_STEP_RAD if holding else _FREE_ROT_STEP_RAD
        wp_kwargs: dict[str, Any] = {"rot_step": rot_step}
        free_ease = {
            "soft_start_dist": _FREE_EASE_IN_DIST_M,
            "soft_start_step": _FREE_EASE_IN_STEP_M,
            "soft_end_dist": _SOFT_END_DIST_M,
            "soft_end_step": _SOFT_END_STEP_M,
        }
        if explicit_clip and act.step_clip is not None:
            step_clip = act.step_clip
        elif act.primitive == "move_delta":
            if not holding and dist > _FREE_MACRO_DIST_M:
                step_clip = _HOLD_STEP_CLIP_M
                wp_kwargs.update(free_ease)
            else:
                step_clip = act.step_clip or _SOFT_START_STEP_M
        elif holding:
            step_clip = _HOLD_STEP_CLIP_M
            if dist > _SOFT_START_DIST_M:
                wp_kwargs.update(
                    soft_start_dist=_SOFT_START_DIST_M,
                    soft_start_step=_SOFT_START_STEP_M,
                    soft_end_dist=_SOFT_END_DIST_M,
                    soft_end_step=_SOFT_END_STEP_M,
                )
        else:
            step_clip = _FREE_STEP_CLIP_M
            if dist > _FREE_MACRO_DIST_M:
                wp_kwargs.update(free_ease)

        waypoints = _waypoints(start, goal, step_clip, args["max_steps"], **wp_kwargs)
        stamp = self._identity(model)
        solve_kwargs: dict[str, Any] = {**stamp, "targets": {arm: waypoints}}
        if act.primitive == "move_pose":
            solve_kwargs.update(
                allow_joint_interpolation=True, max_steps=args["max_steps"]
            )
            if holding:
                solve_kwargs.update(
                    allow_symmetry_flip=False, joint_step_rad=_HOLD_JOINT_STEP_RAD
                )
        elif act.primitive == "move_delta":
            solve_kwargs.update(
                probe_endpoint=True,
                allow_corridor_joint_interpolation=True,
                max_steps=args["max_steps"],
                allow_symmetry_flip=False,
            )
            if holding:
                solve_kwargs["joint_step_rad"] = _HOLD_JOINT_STEP_RAD

        is_open_hand = not holding and not _gripper_currently_closed(
            model, arm, self.open_angle
        )
        can_tilt = (
            allow_wrist_tilt_fallback
            and not (model.get("fixed_attachments") or {}).get(arm)
            and dist > 1e-3
            and "ori_tol" not in fields_set
        )
        allow_hold_pose = can_tilt and not is_open_hand and act.primitive == "move_pose"
        allow_hold_delta = can_tilt and holding and act.primitive == "move_delta"
        if (can_tilt and is_open_hand) or allow_hold_pose or allow_hold_delta:
            solve_kwargs["allow_wrist_tilt"] = True
            if allow_hold_pose:
                solve_kwargs["max_wrist_tilt_rad"] = _HOLD_WRIST_TILT_MAX_RAD
            elif allow_hold_delta:
                solve_kwargs["max_wrist_tilt_rad"] = _HOLD_DELTA_WRIST_TILT_MAX_RAD
        if float(args["tol"]) > 5e-3:
            solve_kwargs["bounded_pos_tol_m"] = min(10e-3, float(args["tol"]))

        plan = None
        if (
            allow_wrist_tilt_fallback
            and act.primitive == "move_pose"
            and is_open_hand
            and not explicit_clip
            and float(goal[2, 2]) < -0.65
            and float(np.linalg.norm(goal[:2, 3] - start[:2, 3]))
            > _TOPDOWN_ARC_HORIZ_MIN_M
        ):
            z_hover = max(
                float(start[2, 3]), float(goal[2, 3]) + _TOPDOWN_ARC_CLEARANCE_M
            )
            if z_hover > float(goal[2, 3]) + 0.015:
                hover = goal.copy()
                hover[2, 3] = z_hover
                seg1 = _waypoints(
                    start,
                    hover,
                    _FREE_STEP_CLIP_M,
                    args["max_steps"],
                    soft_start_dist=_FREE_EASE_IN_DIST_M,
                    soft_start_step=_FREE_EASE_IN_STEP_M,
                    rot_step=rot_step,
                )
                seg2 = _waypoints(
                    hover,
                    goal,
                    _HOLD_STEP_CLIP_M,
                    # Keep one extra waypoint to detect a truncated descent.
                    args["max_steps"] - len(seg1) + 1,
                    soft_end_dist=_SOFT_END_DIST_M,
                    soft_end_step=_SOFT_END_STEP_M,
                    rot_step=rot_step,
                )
                arced = seg1 + seg2
                if len(arced) <= args["max_steps"]:
                    arc_kw = {
                        **stamp,
                        "targets": {arm: arced},
                        **(
                            {"bounded_pos_tol_m": solve_kwargs["bounded_pos_tol_m"]}
                            if "bounded_pos_tol_m" in solve_kwargs
                            else {}
                        ),
                    }
                    arc_plan = self.env.solve_ik(**arc_kw)
                    if arc_plan.get("ok"):
                        plan, waypoints = arc_plan, arced
        if plan is None:
            plan = self.env.solve_ik(**solve_kwargs)

        updates: _ArmPath | None = None
        diagnostic = dict(plan["diagnostic"])
        if plan["ok"]:
            joints = plan["arm_targets"][arm]
            if diagnostic.get("plan_mode") == "joint_space":
                if not 1 <= len(joints) <= args["max_steps"]:
                    raise RuntimeError("IK returned an invalid joint-space path")
            elif len(joints) != len(waypoints):
                raise RuntimeError("IK returned an incomplete path")
            effective_goal = goal
            if (eff_q := diagnostic.get("effective_goal_quaternion_xyzw")) is not None:
                effective_goal = goal.copy()
                effective_goal[:3, :3] = Rotation.from_quat(eff_q).as_matrix()
            elif diagnostic.get("orientation_symmetry_flip_z_pi"):
                effective_goal = goal.copy()
                effective_goal[:3, :2] *= -1.0
            updates = _ArmPath(
                stamp,
                joints,
                joint_gripper_target(act.gripper, self.open_angle),
                args["max_steps"],
                effective_goal,
                args["tol"],
                args["ori_tol"],
            )
        elif diagnostic.get("stage") == "ik":
            diagnostic["measured_tcp_to_goal_m"] = float(
                np.linalg.norm(goal[:3, 3] - start[:3, 3])
            )
            if (failed := diagnostic.get("failed_waypoint_1based")) is not None:
                wp = np.asarray(waypoints[failed - 1])
                diagnostic["failed_waypoint_to_goal_m"] = float(
                    np.linalg.norm(goal[:3, 3] - wp[:3, 3])
                )
        return goal, args, {"updates": updates, "result": diagnostic}

    def prepare_gripper(self, act: Any, model: dict[str, Any]) -> _ArmPath:
        arm = act.arm or self.default_arm
        target = joint_gripper_target(act.gripper, self.open_angle)
        if target is None:
            target = model["gripper_targets"][arm]
        ramp: list[float] | None = None
        measured = (model.get("gripper_joint_positions") or {}).get(
            G2_GRIPPER_JOINT[arm]
        )
        if measured is not None:
            m_val, t_val = float(measured), float(target)
            ramp_n = 0
            if act.gripper == -1 and act.steps >= 4 and t_val > m_val + 0.02:
                ramp_n = min(_GRIPPER_OPEN_RAMP_MAX_STEPS, act.steps // 2)
            elif act.gripper == 1 and act.steps >= 6 and t_val < m_val - 0.02:
                ramp_n = min(_GRIPPER_CLOSE_RAMP_MAX_STEPS, act.steps // 3)
            if ramp_n > 0:
                ramp = np.linspace(m_val, t_val, ramp_n + 1)[1:].tolist()
        return _ArmPath(
            self._identity(model), None, target, act.steps, gripper_ramp=ramp
        )

    @staticmethod
    def completion(
        *, requested: int, executed: int, status: dict[str, Any]
    ) -> dict[str, Any]:
        """Report confirmed steps and the native or execution stop reason."""
        if status["task_success"]:
            reason = "native_success"
        elif status["truncated"]:
            reason = "budget_exhausted"
        elif status["terminated"]:
            reason = "environment_terminal"
        else:
            reason = "completed" if executed == requested else "execution_rejected"
        return {
            "completed": executed == requested,
            "stop_reason": reason,
            "requested_steps": requested,
            "executed_steps": executed,
        }

    def apply_parallel_qpos_updates(
        self, paths: dict[str, _ArmPath], *, progress: dict[str, Any]
    ) -> dict[str, Any]:
        state = self.env.model_state()
        stamp = self._identity(state)
        if any(path.boundary != stamp for path in paths.values()):
            raise RuntimeError("episode or control boundary changed during planning")
        requested = max(map(len, paths.values()))
        per_arm: dict[str, dict[str, Any]] = {
            arm: {
                "planned_steps": len(path),
                "requested_steps": len(path),
                "step_budget": path.max_steps,
                "executed_steps": 0,
                "tracking_steps": 0,
                "stop_reason": None,
            }
            for arm, path in paths.items()
        }
        progress.update(
            requested_actions=requested,
            attempted_actions=0,
            executed_actions=0,
            episode_status=state["task_status"],
            pending_step=None,
            per_arm=per_arm,
        )
        angles = {
            arm: deque(
                [state["gripper_joint_positions"][G2_GRIPPER_JOINT[arm]]], maxlen=4
            )
            for arm in paths
        }
        for index in range(max(path.max_steps for path in paths.values())):
            active = [arm for arm in paths if per_arm[arm]["stop_reason"] is None]
            if not active:
                break
            self._check_cancelled()
            if _status_done(state["task_status"]):
                break
            arms: dict[str, Any] = {}
            grippers: dict[str, float] = {}
            for arm in active:
                path = paths[arm]
                if path.joints is not None:
                    arms[arm] = path.joints[min(index, len(path.joints) - 1)]
                if path.gripper_ramp is not None:
                    grippers[arm] = path.gripper_ramp[
                        min(index, len(path.gripper_ramp) - 1)
                    ]
                elif path.gripper is not None:
                    grippers[arm] = path.gripper
                per_arm[arm]["requested_steps"] = max(len(path), index + 1)
            progress["requested_actions"] = max(requested, index + 1)
            progress["attempted_actions"] += 1
            progress["pending_step"] = index
            reply = self.env.apply_joint_target(
                **self._identity(state), arm_targets=arms, gripper_targets=grippers
            )
            steps, state = reply["executed_steps"], reply["state"]
            progress.update(episode_status=state["task_status"], pending_step=None)
            progress["executed_actions"] += steps
            if not reply["accepted"]:
                progress["attempted_actions"] -= 1
                progress["rejection"] = reply["reason"]
                break
            for arm in active:
                path, receipt = paths[arm], per_arm[arm]
                receipt["executed_steps"] += 1
                receipt["gripper"] = _gripper_feedback(state, arm, angles[arm])
                receipt["tracking_steps"] = max(
                    0, receipt["executed_steps"] - len(path)
                )
                path.update_receipt(receipt, state["arms"][arm]["world_from_tool"])
        for receipt in per_arm.values():
            if receipt["stop_reason"] is None:
                receipt["stop_reason"] = (
                    progress.get("rejection")
                    or self.completion(
                        requested=receipt["requested_steps"],
                        executed=receipt["executed_steps"],
                        status=state["task_status"],
                    )["stop_reason"]
                )
        return state

    def _execute_torso(
        self, act: Any, model: dict[str, Any]
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        if "waist_yaw_rad" not in model:
            raise RuntimeError("waist yaw feedback is unavailable on this robot")
        start_yaw = float(model["waist_yaw_rad"])
        target_yaw = (
            float(act.yaw_rad)
            if act.yaw_rad is not None
            else start_yaw + float(act.delta_yaw_rad)
        )
        args = {
            "target_yaw_rad": target_yaw,
            "tol": float(act.tol),
            "max_steps": int(act.max_steps),
        }
        lo, hi = G2_WAIST_YAW_LIMITS
        if not lo <= target_yaw <= hi:
            return (
                act.primitive,
                args,
                {
                    "ok": False,
                    "motion_attempted": False,
                    "steps_used": 0,
                    "stop_reason": "waist_limit_exceeded",
                    "target_yaw_rad": target_yaw,
                    "measured_yaw_rad": start_yaw,
                    "limits_rad": [lo, hi],
                },
            )
        holding = any(
            _gripper_currently_closed(model, s, self.open_angle) for s in ARMS
        )
        delta = target_yaw - start_yaw
        ramp_count = max(
            1,
            math.ceil(
                abs(delta) / (_WAIST_HOLD_STEP_RAD if holding else _WAIST_FREE_STEP_RAD)
            ),
        )
        ramp = (
            np.linspace(start_yaw + delta / ramp_count, target_yaw, ramp_count).tolist()
            if abs(delta) > 1e-9
            else [target_yaw]
        )
        planned = min(len(ramp), act.max_steps)
        state = model
        executed, requested = 0, planned
        rejection = stop_reason = None
        stalled = False
        history: deque[float] = deque(maxlen=_STALL_WINDOW)
        try:
            for index in range(act.max_steps):
                self._check_cancelled()
                if _status_done(state["task_status"]):
                    break
                requested = max(planned, index + 1)
                reply = self.env.apply_joint_target(
                    **self._identity(state),
                    waist_yaw_target=ramp[min(index, len(ramp) - 1)],
                )
                steps, state = reply["executed_steps"], reply["state"]
                executed += steps
                if not reply["accepted"]:
                    rejection = stop_reason = reply["reason"]
                    break
                measured = float(state["waist_yaw_rad"])
                if executed >= planned:
                    if abs(measured - target_yaw) <= act.tol:
                        stop_reason = "target_reached"
                        break
                    history.append(measured)
                    if (
                        len(history) == _STALL_WINDOW
                        and abs(history[-1] - history[0]) < _WAIST_STALL_RAD
                        and all(
                            abs(b - a) < _WAIST_STALL_RAD
                            for a, b in zip(history, list(history)[1:])
                        )
                    ):
                        stalled, stop_reason = True, "stalled"
                        break
                    if executed >= act.max_steps:
                        stop_reason = "act_budget_exhausted"
                        break
        finally:
            self.native_actions += executed

        completion = self.completion(
            requested=requested, executed=executed, status=state["task_status"]
        )
        measured = float(state["waist_yaw_rad"])
        err = abs(measured - target_yaw)
        reached = err <= act.tol
        raw: dict[str, Any] = {
            **completion,
            "stop_reason": (
                completion["stop_reason"]
                if completion["stop_reason"] != "completed"
                else (stop_reason or "completed")
            ),
            "planned_steps": planned,
            "step_budget": int(act.max_steps),
            "tracking_steps": max(0, executed - planned),
            "steps_used": executed,
            "motion_attempted": executed > 0,
            "target_yaw_rad": target_yaw,
            "measured_yaw_rad": measured,
            "abs_error_rad": err,
            "final_err": err,
            "reached": reached,
            "ok": completion["completed"] and reached,
            "terminated": state["task_status"]["terminated"],
        }
        if stalled:
            raw["stalled"] = True
        if rejection is not None:
            raw["native_rejection"] = rejection
        return act.primitive, args, raw

    def execute(
        self, act: Any, xyz: Any = None
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        arm = getattr(act, "arm", None) or self.default_arm
        model = self.env.model_state()
        self._check_cancelled()
        if _status_done(model["task_status"]):
            return (
                act.primitive,
                {"arm": arm} if act.primitive != "move_torso" else {},
                {
                    "ok": False,
                    "motion_attempted": False,
                    "steps_used": 0,
                    "stop_reason": "environment_terminal",
                },
            )
        if act.primitive == "move_torso":
            return self._execute_torso(act, model)
        goal: np.ndarray | None = None
        prepared_diag: dict[str, Any] = {}
        if act.primitive == "set_gripper":
            path = self.prepare_gripper(act, model)
            args: dict[str, Any] = {
                "arm": arm,
                "gripper": act.gripper,
                "steps": act.steps,
            }
        else:
            goal, args, prepared = self.prepare_motion(
                act, xyz, model, arm, allow_wrist_tilt_fallback=True
            )
            prepared_diag, path = prepared["result"], prepared["updates"]
            if not path:
                reason = (
                    "ik_failed"
                    if prepared_diag.get("stage") == "ik"
                    else prepared_diag["reason"]
                )
                return (
                    act.primitive,
                    args,
                    {
                        "ok": False,
                        "motion_attempted": False,
                        "steps_used": 0,
                        "stop_reason": reason,
                        "ik": prepared_diag,
                    },
                )
        progress: dict[str, Any] = {}
        try:
            final = self.apply_parallel_qpos_updates({arm: path}, progress=progress)
        finally:
            self.native_actions += progress.get("executed_actions", 0)
        completion = self.completion(
            requested=progress["requested_actions"],
            executed=progress["executed_actions"],
            status=final["task_status"],
        )
        tracking = progress["per_arm"][arm]
        raw: dict[str, Any] = {
            **completion,
            "planned_steps": len(path),
            "step_budget": path.max_steps,
            "tracking_steps": tracking["tracking_steps"],
            "steps_used": progress["executed_actions"],
            "motion_attempted": progress["executed_actions"] > 0,
            "ok": completion["completed"],
            "terminated": final["task_status"]["terminated"],
        }
        if "gripper" in tracking:
            raw["gripper"] = tracking["gripper"]
        if tracking.get("stalled"):
            raw["stalled"] = True
        if prepared_diag.get("plan_mode") == "joint_space":
            raw["plan_mode"] = "joint_space"
            if prepared_diag.get("corridor_checked"):
                raw["corridor_checked"] = True
        for key in (
            "orientation_symmetry_flip_z_pi",
            "ik_tolerance_mode",
            "wrist_tilt_deg",
        ):
            if (
                prepared_diag.get(key) is not None
                and prepared_diag.get(key) is not False
            ):
                raw[key] = prepared_diag[key]
        if args.get("orientation_symmetry_flip_z_pi"):
            raw["orientation_symmetry_flip_z_pi"] = True
        if "rejection" in progress:
            raw["native_rejection"] = progress["rejection"]
        if goal is not None:
            assert path.goal is not None
            dist, angle = _tcp_error(
                path.goal, np.asarray(final["arms"][arm]["world_from_tool"])
            )
            reached = dist <= args["tol"] and angle <= args["ori_tol"]
            raw.update(
                final_dist_m=dist,
                orientation_error_rad=angle,
                reached=reached,
                ok=raw["ok"] and reached,
            )
            if raw["stop_reason"] == "completed":
                raw["stop_reason"] = tracking["stop_reason"]
        return act.primitive, args, raw
