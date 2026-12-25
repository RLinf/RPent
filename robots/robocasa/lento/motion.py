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

"""Closed-loop PandaOmron control in one native 12-channel action stream."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.robocasa.env_client import RoboCasaEnvClient
from robots.robocasa.lento.kinematics_utils import (
    native_base_velocity_action,
    osc_delta_action,
    planar_coordinates,
)
from rpent.tools.move_to.gripper_symmetry import canonicalize_parallel_jaw_goal
from rpent.tools.move_to.motion_stall import PlanarStallDetector, PoseStallDetector

_FRANKA_WRIST_JOINT_INDEX = 6
_FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
_FRANKA_APPROACH_AXIS = (0.0, 0.0, 1.0)


def relative_goal(start: np.ndarray, delta: tuple) -> np.ndarray:
    """Interpret translation in the base heading at the start of the action."""
    start, delta = np.asarray(start, dtype=float), np.asarray(delta, dtype=float)
    if (
        start.shape != (3,)
        or delta.shape != (3,)
        or not np.isfinite(start).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("three finite base pose/delta coordinates required")
    yaw = start[2]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return start + np.r_[rotation @ delta[:2], delta[2]]


def _scalar(value: Any) -> float:
    value = np.asarray(value, dtype=float)
    if value.size != 1 or not np.isfinite(value).all():
        raise ValueError("expected one finite torso controller value")
    return float(value.reshape(-1)[0])


class TorsoControl:
    """Resolve one ACT target once; reject out-of-range targets without clipping."""

    def __init__(self, act: Any, telemetry: dict) -> None:
        state = telemetry["state"]
        self.start = _scalar(state["position_m"])
        self.goal = (
            self.start + act.delta_m if act.delta_m is not None else act.position_m
        )
        self.tol = act.tol
        limits = np.asarray(state["limits_m"], dtype=float)
        if (
            limits.shape != (2,)
            or not np.isfinite(limits).all()
            or limits[0] >= limits[1]
            or not limits[0] <= self.goal <= limits[1]
        ):
            raise ValueError(
                f"torso target {self.goal} outside joint limits {limits.tolist()}"
            )
        self.limits = limits.tolist()
        self.command(telemetry)  # Qualify scaling before any physical submission.

    def measure(self, telemetry: dict) -> dict:
        """Report displacement and residual joint error."""
        actual = _scalar(telemetry["state"]["position_m"])
        error = self.goal - actual
        return {
            "start_position_m": self.start,
            "target_position_m": self.goal,
            "position_m": actual,
            "displacement_m": actual - self.start,
            "position_error_m": abs(error),
            "reached": abs(error) <= self.tol,
            "limits_m": self.limits,
        }

    def command(self, telemetry: dict) -> float:
        """Scale a bounded signed position increment."""
        controller = telemetry["controller"]
        if (
            controller["class"] != "JointPositionController"
            or controller["input_type"] != "delta"
            or controller["impedance_mode"] != "fixed"
        ):
            raise ValueError(
                "unqualified torso controller; expected fixed delta joint position"
            )
        lo, hi, out_lo, out_hi = (
            _scalar(controller[k])
            for k in ("input_min", "input_max", "output_min", "output_max")
        )
        if not lo < hi or not out_lo < 0 < out_hi:
            raise ValueError("torso controller must support both signed directions")
        error = self.goal - _scalar(telemetry["state"]["position_m"])
        delta = np.clip(error, max(out_lo, -0.01), min(out_hi, 0.01))
        return float(lo + (delta - out_lo) * (hi - lo) / (out_hi - out_lo))


def arm_command(
    current: np.ndarray, goal: np.ndarray, model: dict, *, step_clip: float = 0.02
) -> np.ndarray:
    """Compute the next achieved-relative command selected by native mode=-1.

    Controller telemetry describes the previous mode. The composite controller
    switches to achieved-relative OSC before applying the next arm command.
    """
    layout = model.get("native_composite", {})
    if layout != {
        "name": "HYBRID_MOBILE_BASE",
        "action_dim": 12,
        "parts": {
            "right": [0, 6],
            "right_gripper": [6, 7],
            "base": [7, 10],
            "torso": [10, 11],
        },
    }:
        raise ValueError("unqualified PandaOmron composite action layout")
    controller = model["controller"]
    command = osc_delta_action(current, goal, controller)
    scale = np.asarray(controller["output_max"])
    command[:3] = np.clip(command[:3], -step_clip / scale[:3], step_clip / scale[:3])
    command[3:6] = np.clip(command[3:6], -0.08 / scale[3:6], 0.08 / scale[3:6])
    return command


def _arm_pose(env: RoboCasaEnvClient) -> tuple[np.ndarray, dict]:
    model = env.robot_model_state()
    return np.array(model["probes"][0]["world_from_tcp"]), model


def _wrist_joint_rad(model: dict | None) -> float | None:
    if not isinstance(model, dict):
        return None
    qpos = model.get("q")
    if qpos is not None and len(qpos) > _FRANKA_WRIST_JOINT_INDEX:
        return float(qpos[_FRANKA_WRIST_JOINT_INDEX])
    return None


def _goal(
    act: Any,
    xyz: np.ndarray | None,
    pose: np.ndarray,
    model: dict | None = None,
    *,
    gripper_open: bool = False,
) -> tuple[np.ndarray, bool]:
    goal = pose.copy()
    if act is None or act.primitive not in {"move_delta", "move_pose"}:
        return goal, False
    start_rot = Rotation.from_matrix(pose[:3, :3])
    gripper_cmd = getattr(act, "gripper", "hold")
    if isinstance(gripper_cmd, (int, float)) and gripper_cmd != 0:
        allow_sym = float(gripper_cmd) < 0.0
    else:
        allow_sym = bool(gripper_open)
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
        approach_axis=_FRANKA_APPROACH_AXIS,
        wrist_joint_rad=_wrist_joint_rad(model),
        wrist_limits_rad=_FRANKA_WRIST_LIMITS_RAD,
        allow_flip=allow_sym,
    )
    goal[:3, :3] = canon_rot.as_matrix()
    return goal, sym_flipped


def _arm_error(goal: np.ndarray, pose: np.ndarray) -> tuple[float, float]:
    return (
        float(np.linalg.norm(goal[:3, 3] - pose[:3, 3])),
        float(Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).magnitude()),
    )


class Motion:
    """Share step accounting, grip control and forward calibration for one episode."""

    def __init__(self, env: RoboCasaEnvClient, check: Callable[[], None]) -> None:
        self.env, self.check = env, check
        self.forward_offset = None
        self._last_gripper_cmd: float | None = None

    def _record_gripper_cmd(self, command: float | str) -> None:
        if (
            not isinstance(command, bool)
            and isinstance(command, (int, float, np.integer, np.floating))
            and float(command) != 0.0
        ):
            self._last_gripper_cmd = float(command)

    def _hold_allows_symmetry(self, model: dict | None) -> bool:
        pad_contact = model.get("pad_contact") if isinstance(model, dict) else None
        if pad_contact is True:
            return False
        if self._last_gripper_cmd is not None:
            return self._last_gripper_cmd < 0.0
        return pad_contact is False

    def _step(self, action: np.ndarray, progress: dict) -> None:
        self.check()
        progress["pending_step"] = self.env.control_steps
        progress["attempted_actions"] = progress["executed_actions"] + 1
        self.env.step_lento(action)
        progress["executed_actions"] += 1
        progress["pending_step"] = None

    def _grip(self, command: float | str, width: float) -> float:
        if command in ("hold", 0):
            command = 60 * (self.env.gripper_qpos[0] - width)
        return float(np.clip(command, -1.0, 1.0))

    def arm(self, act: Any, xyz: np.ndarray | None, progress: dict) -> dict:
        """Track a world TCP pose or issue a timed native finger command."""
        env = self.env
        grip = act.primitive == "set_gripper"
        limit = act.steps if grip else act.max_steps or 150
        progress["requested_actions"] = limit
        width = float(env.gripper_qpos[0])
        sym_flipped = False
        arm_stalled = False
        stall_det = PoseStallDetector()
        if not grip:
            pose, model = _arm_pose(env)
            goal, sym_flipped = _goal(
                act,
                xyz,
                pose,
                model,
                gripper_open=self._hold_allows_symmetry(model),
            )
            stall_det.record(pose[:3, 3], pose[:3, :3])
        while progress["executed_actions"] < limit and not env.motion_stopped:
            action = np.zeros(12)
            action[11] = -1
            action[6] = (
                float(np.clip(act.gripper, -1.0, 1.0))
                if grip
                else self._grip(act.gripper, width)
            )
            if not grip:
                distance, angle = _arm_error(goal, pose)
                if distance <= act.tol and angle <= (act.ori_tol or 0.05):
                    break
                if stall_det.is_stalled():
                    arm_stalled = True
                    break
                action[:6] = arm_command(
                    pose, goal, model, step_clip=act.step_clip or 0.02
                )
            self._step(action, progress)
            self._record_gripper_cmd(act.gripper)
            if not grip:
                pose, model = _arm_pose(env)
                stall_det.record(pose[:3, 3], pose[:3, :3])
        steps = progress["executed_actions"]
        if grip:
            return {
                "native_arguments": {
                    "arm": "right",
                    "gripper": act.gripper,
                    "steps": limit,
                },
                "ok": steps == limit,
                "completed": steps == limit,
                "requested_steps": limit,
                "steps": steps,
                "control_steps": steps,
                "gripper_qpos": env.gripper_qpos.tolist(),
                "episode_terminal": env.motion_stopped,
                "stop_reason": "episode_terminal"
                if env.motion_stopped
                else "completed",
            }
        distance, angle = _arm_error(goal, pose)
        native_args: dict[str, Any] = {
            "arm": "right",
            "xyz": goal[:3, 3].tolist(),
            "quaternion_xyzw": Rotation.from_matrix(goal[:3, :3]).as_quat().tolist(),
            "gripper": act.gripper,
            "max_steps": limit,
            "tol": act.tol,
            "ori_tol": act.ori_tol or 0.05,
        }
        if sym_flipped:
            native_args["orientation_symmetry_flip_z_pi"] = True
        ok = distance <= act.tol and angle <= (act.ori_tol or 0.05)
        out: dict[str, Any] = {
            "native_arguments": native_args,
            "ok": ok,
            "control_steps": steps,
            "controller": "native_robocasa_osc",
            "base_held": True,
            "final_dist_m": distance,
            "orientation_error_rad": angle,
        }
        if sym_flipped:
            out["orientation_symmetry_flip_z_pi"] = True
        if not ok:
            out["stalled"] = bool(arm_stalled)
            out["stop_reason"] = (
                "episode_terminal"
                if env.motion_stopped
                else "arm_stalled_or_unreachable"
                if arm_stalled
                else "control_budget_exhausted"
            )
            mount_pos = np.asarray(model["world_from_base"], dtype=float)[:3, 3]
            out["target_dist_from_arm_mount_m"] = round(
                float(np.linalg.norm(goal[:3, 3] - mount_pos)), 4
            )
            if not env.motion_stopped:
                mob = env.mobile_model_state()
                base_xyyaw = planar_coordinates(mob, mob["world_from_base"])
                base_z = float(np.asarray(mob["world_from_base"], dtype=float)[2, 3])
                dxy = goal[:2, 3] - base_xyyaw[:2]
                cy, sy = math.cos(base_xyyaw[2]), math.sin(base_xyyaw[2])
                fwd = float(cy * dxy[0] + sy * dxy[1])
                lat = float(-sy * dxy[0] + cy * dxy[1])
                dz = float(goal[2, 3] - base_z)
                out["target_in_base_frame_xyz"] = [
                    round(fwd, 4),
                    round(lat, 4),
                    round(dz, 4),
                ]
        return out

    def _base_position(self) -> np.ndarray:
        return np.asarray(self.env.current_raw_obs["robot0_base_pos"], float)

    def _yaw(self) -> float:
        return float(
            Rotation.from_quat(self.env.current_raw_obs["robot0_base_quat"]).as_euler(
                "xyz"
            )[2]
        )

    def navigate(self, act: Any, xyz: np.ndarray, progress: dict) -> dict:
        """Measure the native forward axis once, then turn and approach a floor point."""
        target = xyz[:2]
        width = float(self.env.gripper_qpos[0])
        forward_offset = self.forward_offset
        probe = 6 if forward_offset is None else 0
        progress["requested_actions"] = probe + act.max_steps
        if probe:
            origin, yaw = self._base_position().copy(), self._yaw()
            initial_grip = self._grip(act.gripper, width)
            for _ in range(probe):
                if self.env.motion_stopped:
                    break
                action = np.zeros(12)
                action[7] = action[11] = 1.0
                action[6] = initial_grip
                self._step(action, progress)
                self._record_gripper_cmd(act.gripper)
            disp = (self._base_position() - origin)[:2]
            # A blocked probe measures nothing; probe again on the next call.
            forward_offset = 0.0
            if np.linalg.norm(disp) > 0.005:
                forward_offset = self.forward_offset = (
                    np.arctan2(disp[1], disp[0]) - yaw
                )
        calibration = progress["executed_actions"]
        start = self._base_position()[:2].copy()
        for _ in range(act.max_steps):
            delta = target - self._base_position()[:2]
            if self.env.motion_stopped or np.linalg.norm(delta) < act.tol:
                break
            turn = (
                np.arctan2(delta[1], delta[0]) - (self._yaw() + forward_offset) + np.pi
            ) % (2 * np.pi) - np.pi
            action = np.zeros(12)
            action[11] = 1.0
            action[6] = self._grip(act.gripper, width)
            if abs(turn) > 0.30:
                action[9] = np.sign(turn)
            else:
                action[7] = 1.0
                action[9] = np.clip(1.5 * turn, -0.4, 0.4)
            self._step(action, progress)
            self._record_gripper_cmd(act.gripper)
        final = self._base_position()
        moved = float(np.linalg.norm(final[:2] - start))
        distance = float(np.linalg.norm(target - final[:2]))
        steps = progress["executed_actions"]
        final_feedback = (
            {"episode_terminal": self.env.motion_stopped, "stuck": moved < 0.12}
            if steps - calibration == act.max_steps or self.env.motion_stopped
            else {}
        )
        return dict(
            ok=distance < act.tol,
            steps=steps - calibration,
            control_steps=steps,
            calibration_controls=calibration,
            **final_feedback,
            stop_reason="episode_terminal"
            if self.env.motion_stopped
            else "goal_reached"
            if distance < act.tol
            else "control_budget_exhausted",
            final_dist=distance,
            moved=moved,
            start_pos=start.tolist(),
            base_pos=final.tolist(),
        )


class MobileArmControl:
    """Read-only preparation and bounded feedback; no scene collision planner."""

    def __init__(self, motion: Motion, acts: dict, positions: dict) -> None:
        arm_act, base_act, torso_act = (acts.get(k) for k in ("arm", "base", "torso"))
        self.base_only = set(acts) == {"base"}
        self.motion = motion
        self.env = motion.env

        self.width = float(self.env.gripper_qpos[0])
        self.arm_act, self.base_act = arm_act, base_act
        if not self.base_only:
            self.pose, self.model = _arm_pose(self.env)
            self.goal, self.symmetry_flipped = _goal(
                arm_act,
                positions.get("arm"),
                self.pose,
                self.model,
                gripper_open=self.motion._hold_allows_symmetry(self.model),
            )
            if arm_act is None:
                self.mount_from_tcp = (
                    np.linalg.inv(self.model["world_from_base"]) @ self.pose
                )
            arm_command(self.pose, self.goal, self.model)
        self.mobile = self.env.mobile_model_state()
        self.torso = (
            TorsoControl(torso_act, self.mobile["torso"])
            if torso_act is not None
            else None
        )
        self.limits = {
            role: act.steps
            if act.primitive in {"set_gripper", "move_base"}
            else act.max_steps or 150
            for role, act in acts.items()
        }
        self.limit = min(self.limits.values())
        self.integral = np.zeros(3)
        if base_act is not None:
            start = planar_coordinates(self.mobile, self.mobile["world_from_base"])
            self.start = start
            self.previous_yaw, self.travelled_yaw = float(start[2]), 0.0
            self.base_goal = (
                relative_goal(start, base_act.relative_delta)
                if base_act.primitive == "move_base"
                else positions["base"][:2]
            )
            frequency = float(self.mobile["controller"]["control_freq"])
            if not np.isfinite(frequency) or frequency <= 0:
                raise ValueError("positive finite base control frequency required")
            self.dt = 1.0 / frequency
            native_base_velocity_action(self.mobile, np.zeros(3))

    def measure(self) -> tuple[np.ndarray, dict]:
        """Compute residuals in each part's goal frame."""
        error, measured = np.zeros(3), {}
        if self.base_act is not None:
            current = planar_coordinates(self.mobile, self.mobile["world_from_base"])
            self.travelled_yaw += (current[2] - self.previous_yaw + np.pi) % (
                2 * np.pi
            ) - np.pi
            self.previous_yaw = float(current[2])
            if self.base_act.primitive == "move_base":
                error = self.base_goal - current
                error[2] = self.base_act.relative_delta[2] - self.travelled_yaw
                reached = np.linalg.norm(error[:2]) <= 0.005 and abs(error[2]) <= 0.02
            else:
                error = np.r_[self.base_goal - self.motion._base_position()[:2], 0.0]
                reached = np.linalg.norm(error[:2]) <= self.base_act.tol
            measured["base"] = {
                "position_error_m": float(np.linalg.norm(error[:2])),
                "yaw_error_rad": float(error[2]),
                "reached": bool(reached),
            }
        if self.base_only:
            self.final = current
            return error, measured
        if self.arm_act is None:
            self.goal = np.asarray(self.model["world_from_base"]) @ self.mount_from_tcp
        distance, angle = _arm_error(self.goal, self.pose)
        self.arm_hold = {
            "final_dist_m": distance,
            "orientation_error_rad": angle,
            "reached": distance <= getattr(self.arm_act, "tol", 0.01)
            and angle <= (getattr(self.arm_act, "ori_tol", None) or 0.05),
        }
        if self.arm_act is not None:
            measured["arm"] = self.arm_hold
            if self.symmetry_flipped:
                measured["arm"]["orientation_symmetry_flip_z_pi"] = True
        if self.torso is not None:
            measured["torso"] = self.torso.measure(self.mobile["torso"])
        return error, measured

    def run(self, progress: dict) -> dict:
        """Recompute all coupled channels before each native submission."""
        progress.update(requested_actions=self.limit)
        duration_grip = (
            self.arm_act is not None and self.arm_act.primitive == "set_gripper"
        )
        base_stalled = False
        arm_stalled = False
        base_stall = PlanarStallDetector()
        arm_stall = PoseStallDetector()
        for index in range(self.limit):
            if self.env.motion_stopped:
                break
            error, measured = self.measure()
            if self.base_act is not None:
                cur_base = (
                    self.final
                    if self.base_only
                    else planar_coordinates(self.mobile, self.mobile["world_from_base"])
                )
                base_stall.record(cur_base[0], cur_base[1], self.travelled_yaw)
            if not self.base_only and self.arm_act is not None and not duration_grip:
                arm_stall.record(self.pose[:3, 3], self.pose[:3, :3])
            if self.base_only:
                if not measured["base"]["reached"] and base_stall.is_stalled():
                    base_stalled = True
                    break
            else:
                arm_need = (
                    self.arm_act is not None
                    and not duration_grip
                    and not measured["arm"]["reached"]
                )
                base_need = (
                    self.base_act is not None and not measured["base"]["reached"]
                )
                torso_need = self.torso is not None and not measured["torso"]["reached"]
                if (
                    (arm_need or base_need)
                    and not torso_need
                    and not (duration_grip and index < self.limits["arm"])
                ):
                    arm_blk = (not arm_need) or arm_stall.is_stalled()
                    base_blk = (not base_need) or base_stall.is_stalled()
                    if arm_blk and base_blk:
                        arm_stalled = bool(arm_need and arm_stall.is_stalled())
                        base_stalled = bool(base_need and base_stall.is_stalled())
                        break
            hold_ok = (
                self.base_only or self.arm_act is not None or self.arm_hold["reached"]
            )
            reached = hold_ok and all(m["reached"] for m in measured.values())
            if not self.base_only and not duration_grip and index > 0 and reached:
                break
            native = np.zeros(12)
            native[11] = 1.0 if self.base_only else -1.0
            if not self.base_only:
                native[:6] = arm_command(
                    self.pose,
                    self.goal,
                    self.model,
                    step_clip=getattr(self.arm_act, "step_clip", None) or 0.02,
                )
            if self.base_act is not None:
                self.integral = np.clip(
                    self.integral + error * self.dt, [-0.1, -0.1, -0.2], [0.1, 0.1, 0.2]
                )
                velocity = 2 * error + self.integral
                velocity[:2] *= min(
                    1.0, 0.15 / max(float(np.linalg.norm(velocity[:2])), 1e-12)
                )
                velocity[2] = np.clip(velocity[2], -0.6, 0.6)
                if measured["base"]["reached"] or (
                    self.base_only and index == self.limit - 1
                ):
                    velocity[:] = 0
                native[7:10] = native_base_velocity_action(self.mobile, velocity)
            if self.torso is not None:
                native[10] = self.torso.command(self.mobile["torso"])
            grip = self.arm_act.gripper if self.arm_act is not None else "hold"
            # With no arm ACT the base may own an explicit gripper command.
            if self.arm_act is None and self.base_act is not None:
                grip = self.base_act.gripper
            native[6] = self.motion._grip(grip, self.width)
            self.motion._step(native, progress)
            self.motion._record_gripper_cmd(grip)
            if not self.base_only:
                self.pose, self.model = _arm_pose(self.env)
            self.mobile = self.env.mobile_model_state()
            if self.base_only and reached:
                break
        progress["episode_terminal"] = self.env.motion_stopped
        _, measured = self.measure()
        if self.base_only:
            base = measured["base"]
            ok = base.pop("reached")
            steps = progress["executed_actions"]
            delta = self.base_act.relative_delta
            dxy_world = self.final[:2] - self.start[:2]
            cy, sy = math.cos(float(self.start[2])), math.sin(float(self.start[2]))
            actual_delta = [
                round(float(cy * dxy_world[0] + sy * dxy_world[1]), 4),
                round(float(-sy * dxy_world[0] + cy * dxy_world[1]), 4),
                round(float(self.travelled_yaw), 4),
            ]
            base.update(
                ok=ok,
                metric_goal_reached=ok,
                base_motion_completed=ok,
                verified=ok,
                postcondition="base_motion_completed" if ok else None,
                start_world_xyyaw=self.start.tolist(),
                goal_world_xyyaw=self.base_goal.tolist(),
                final_world_xyyaw=self.final.tolist(),
                relative_delta=list(delta),
                actual_delta_in_start_frame=actual_delta,
                stalled=bool(base_stalled),
                steps=steps,
                controls=steps,
                control_steps=steps,
                gripper_preserved=self.base_act.gripper in ("hold", 0),
                gripper_hold_target_qpos=self.width,
                collision_checked=False,
                automatic_retreat=False,
                episode_terminal=self.env.motion_stopped,
                stop_reason="metric_goal_reached"
                if ok
                else "episode_terminal"
                if self.env.motion_stopped
                else "base_blocked_or_stalled"
                if base_stalled
                else "control_budget_exhausted",
            )
        elif self.arm_act is None:
            progress["arm_mount_hold"] = self.arm_hold
        if not self.base_only:
            if arm_stalled and "arm" in measured:
                measured["arm"]["stalled"] = True
            if base_stalled and "base" in measured:
                measured["base"]["stalled"] = True
        return measured
