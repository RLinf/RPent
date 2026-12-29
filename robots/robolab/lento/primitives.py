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

"""Measured TCP servo over RoboLab's native joint control channel."""

from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from robots.robolab.env_client import RoboLabEnvClient
from rpent.tools.move_to.gripper_symmetry import canonicalize_parallel_jaw_goal

_FRANKA_WRIST_JOINT_INDEX = 6
_FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
_FRANKA_APPROACH_AXIS = (0.0, 0.0, 1.0)


def native_gripper(command: float | str, current: int | None) -> int:
    """Map a validated signed command to the binary actuator target."""
    if command in ("hold", 0):
        if current is None:
            raise ValueError(
                "native gripper target unavailable; explicitly open or close first"
            )
        return current
    return int(command > 0)


def _compensate_sag(integral, delta, movement, lag):
    """Integrate near a static load and unwind after overshoot."""
    if np.linalg.norm(movement) < 0.006 and np.linalg.norm(lag) > 0.0015:
        return np.clip(integral + 0.45 * delta, -0.025, 0.025)
    if np.dot(integral, delta) < 0:
        return np.clip(integral + 0.50 * delta, -0.025, 0.025)
    return integral


def _carry_limits(
    clip: float, wide: bool, lift: bool, z_first: bool, index: int
) -> tuple[float, float]:
    """Ramp translation and rotation after breakaway and again after vertical clearance."""
    if z_first:
        if wide:
            return (min(clip, 0.008) if index == 0 else max(clip, 0.024)), 0.06
        return (
            min(clip, 0.018)
            if index == 0
            else max(clip, 0.042 if index == 1 else 0.075)
        ), 0.06
    if wide:
        if lift:
            if index == 0:
                return min(clip, 0.006), 0.04
            if index == 1:
                return min(max(clip, 0.012), 0.014), 0.06
            return max(clip, 0.020 if index == 2 else 0.028), 0.08
        if index == 0:
            return min(clip, 0.008), 0.04
        return max(clip, 0.016 if index == 1 else 0.028), 0.08
    if index == 0:
        return min(clip, 0.016 if lift else 0.018), 0.05
    if index == 1:
        return max(clip, 0.040 if lift else 0.042), 0.08
    return max(clip, 0.075), 0.10


class RoboLabPrimitives:
    """Track a single absolute goal through acknowledged one-step commands."""

    def __init__(
        self,
        env: RoboLabEnvClient,
        check_cancelled: Callable[[], None],
        execution: dict,
    ) -> None:
        self.env, self.check_cancelled, self.execution = env, check_cancelled, execution

    @staticmethod
    def _pose(state):
        robot = state["robot"]
        return (
            np.asarray(robot["eef_position_world_m"], dtype=float),
            Rotation.from_quat(robot["eef_quaternion_xyzw"]),
        )

    @staticmethod
    def _ended(state):
        status = state["task_status"]
        return status["terminated"] or status["truncated"]

    def _execute(self, joints, grip, state):
        self.check_cancelled()
        self.execution["pending_step"] = state["control_steps"]
        reply = self.env.apply_joint_target([*joints, grip], state=state)
        self.execution["executed_steps"] += reply["executed_steps"]
        self.execution["pending_step"] = None
        return reply

    def _result(
        self,
        name,
        state,
        target,
        goal,
        used,
        reason,
        *,
        grip,
        tol,
        ori_tol,
        ik=None,
        sym_flipped: bool = False,
    ):
        position, rotation = self._pose(state)
        distance = float(np.linalg.norm(target - position))
        angle = float((goal * rotation.inv()).magnitude())
        if reason == "budget_exhausted":
            if self._ended(state):
                reason = "episode_ended"
            elif (
                distance <= tol
                and angle <= ori_tol
                and state["gripper_target_native"] == grip
            ):
                reason = "reached"
        out = {
            "name": name,
            "ok": reason == "reached" and distance <= tol and angle <= ori_tol,
            "steps_used": used,
            "motion_attempted": used > 0,
            "stop_reason": reason,
            "final_eef_pos": position.tolist(),
            "final_quaternion_xyzw": rotation.as_quat().tolist(),
            "final_dist_m": distance,
            "final_orientation_error_rad": angle,
            "gripper_target_native": state["gripper_target_native"],
            "gripper_joint_positions_rad": np.asarray(
                state["robot"]["gripper_joint_positions_rad"], dtype=float
            ).tolist(),
            "episode_id": state["episode_id"],
            "state_id": state["state_id"],
            "control_steps": state["control_steps"],
            "task_status": state["task_status"],
            "terminated": state["task_status"]["terminated"],
            "truncated": state["task_status"]["truncated"],
            "ik": ik,
        }
        if sym_flipped:
            out["orientation_symmetry_flip_z_pi"] = True
        return out

    def move_pose(self, *, xyz: list, quaternion_xyzw: tuple | None, **options) -> dict:
        """Preserve measured orientation when only a position is supplied."""
        state = self.env.motion_state()
        _, rotation = self._pose(state)
        target = np.asarray(xyz, float)
        goal = (
            rotation if quaternion_xyzw is None else Rotation.from_quat(quaternion_xyzw)
        )
        return self._servo("move_pose", state, target, goal, **options)

    def move_delta(
        self, *, dxyz: tuple, rotation_vector_world: tuple | None, **options
    ) -> dict:
        """Resolve the displacement and world-axis turn once, from the same state."""
        state = self.env.motion_state()
        position, rotation = self._pose(state)
        if rotation_vector_world is not None:
            rotation = Rotation.from_rotvec(rotation_vector_world) * rotation
        return self._servo("move_delta", state, position + dxyz, rotation, **options)

    def _servo(
        self,
        name,
        state,
        target,
        goal,
        *,
        gripper,
        max_steps,
        step_clip,
        tol,
        ori_tol,
        adaptive_speed,
    ):
        grip = native_gripper(gripper, state["gripper_target_native"])
        _, start_rot = self._pose(state)
        arm_q = state["robot"].get("arm_joint_positions_rad")
        wrist_j7 = (
            float(arm_q[_FRANKA_WRIST_JOINT_INDEX])
            if arm_q is not None and len(arm_q) > _FRANKA_WRIST_JOINT_INDEX
            else None
        )
        arm_limits = state.get("arm_limits_rad")
        wrist_limits = (
            (
                float(arm_limits[_FRANKA_WRIST_JOINT_INDEX][0]),
                float(arm_limits[_FRANKA_WRIST_JOINT_INDEX][1]),
            )
            if arm_limits is not None and len(arm_limits) > _FRANKA_WRIST_JOINT_INDEX
            else _FRANKA_WRIST_LIMITS_RAD
        )
        goal, sym_flipped = canonicalize_parallel_jaw_goal(
            start_rot,
            goal,
            approach_axis=_FRANKA_APPROACH_AXIS,
            wrist_joint_rad=wrist_j7,
            wrist_limits_rad=wrist_limits,
            allow_flip=(grip == 0),
        )
        used, stagnant, best = 0, 0, float("inf")
        z_first_steps, xy_steps = 0, 0
        i_err = np.zeros(3, dtype=float)
        prev_cmd = prev_position = None
        carrying = adaptive_speed and grip == 1
        wide_grasp = state["robot"]["gripper_joint_positions_rad"][0] < 0.28
        reason, diagnostic = "budget_exhausted", None
        while used < max_steps:
            self.check_cancelled()
            if self._ended(state):
                reason = "episode_ended"
                break
            position, rotation = self._pose(state)
            delta = target - position
            error = (goal * rotation.inv()).as_rotvec()
            distance, angle = float(np.linalg.norm(delta)), float(np.linalg.norm(error))
            if (
                distance <= tol
                and angle <= ori_tol
                and state["gripper_target_native"] == grip
            ):
                reason = "reached"
                break
            score = distance / tol + angle / ori_tol
            if score < best - 1e-3:
                best, stagnant = score, 0
            else:
                stagnant += 1
            if stagnant >= 15:
                reason = "no_progress"
                break
            d_xy = float(np.hypot(delta[0], delta[1]))
            z_first = carrying and delta[2] > 0.02 and d_xy > 0.08 and stagnant < 4
            if distance >= 0.035:
                i_err.fill(0.0)
            elif (
                prev_cmd is not None
                and distance < 0.030
                and not z_first
                and (grip or delta[2] >= -0.005)
            ):
                i_err = _compensate_sag(
                    i_err, delta, position - prev_position, prev_cmd - position
                )
            eff_clip, eff_rot = step_clip, 0.08
            if carrying:
                lift = delta[2] > 0.03 and d_xy <= 0.06
                index = z_first_steps if z_first else used if lift else xy_steps
                eff_clip, eff_rot = _carry_limits(
                    step_clip, wide_grasp, lift, z_first, index
                )
                if distance < 0.025 and not z_first:
                    eff_clip = min(eff_clip, 0.020)
                    eff_rot = min(eff_rot, 0.08)
            elif (
                adaptive_speed
                and distance > 0.06
                and (delta[2] >= -0.02 or d_xy > 0.08)
            ):
                eff_clip, eff_rot = max(step_clip, 0.045), 0.12
            if z_first:
                z_first_steps += 1
                step_delta = np.array(
                    [0.0, 0.0, float(np.clip(delta[2], -eff_clip, eff_clip))],
                    dtype=float,
                )
            elif carrying:
                xy_steps += 1
                step_delta = (
                    delta * (eff_clip / distance) if distance > eff_clip else delta
                )
            else:
                step_delta = np.clip(delta, -eff_clip, eff_clip)
            next_position = position + step_delta + (0.0 if z_first else i_err)
            increment = error * min(1.0, eff_rot / max(angle, 1e-12))
            next_rotation = Rotation.from_rotvec(increment) * rotation
            plan = self.env.solve_ik(
                next_position.tolist(),
                next_rotation.as_quat().tolist(),
                expected_state_id=state["state_id"],
            )
            if not plan["ok"]:
                reason, diagnostic = plan["reason"], plan
                break
            prev_cmd = next_position
            prev_position = position
            reply = self._execute(plan["joint_positions_rad"], grip, state)
            used += reply["executed_steps"]
            state = reply["state"]
            if not reply["accepted"]:
                reason = reply["reason"]
                break
        return self._result(
            name,
            state,
            target,
            goal,
            used,
            reason,
            grip=grip,
            tol=tol,
            ori_tol=ori_tol,
            ik=diagnostic,
            sym_flipped=sym_flipped,
        )

    def set_gripper(self, *, gripper: float, steps: int) -> dict:
        """Hold the arm while changing the binary target and monitoring finger travel."""
        self.check_cancelled()
        state = self.env.motion_state()
        target, goal = self._pose(state)
        grip = native_gripper(gripper, state["gripper_target_native"])
        arm_joints = np.asarray(state["robot"]["arm_joint_positions_rad"], dtype=float)
        lim = np.asarray(state["arm_limits_rad"], float)
        arm_joints = np.clip(arm_joints, lim[:, 0], lim[:, 1])
        joints = arm_joints.tolist()
        used, reason = 0, "reached"
        stable = 0
        min_settle_steps = 6
        check_settle = gripper != 0 and steps >= 10
        prev_angle = float(state["robot"]["gripper_joint_positions_rad"][0])
        # Robotiq 2F-85 fingertips extend ~11.6 mm downward while closing, so a
        # low grasp can jam against a table/bin floor before closing around the
        # object. When stalled at angle < 0.12 rad, use feedback-gated 3 mm
        # probing micro-retracts (hard ceiling +9 mm): verify over 3 physics
        # steps that closure advanced (>= +0.05 rad). If closure does not
        # advance while angle >= 0.04 (or after 2 zero-progress probes below
        # 0.04), lock out further retracts so wide objects are never pulled off.
        start_z = float(target[2])
        max_unjam_z = start_z + 0.009
        retract_step_m = 0.003
        probe_wait = 0
        probe_prev_angle = None
        zero_prog_probes = 0
        unjam_locked = False
        did_retract = False
        step_budget = steps
        while used < step_budget:
            if self._ended(state):
                reason = "episode_ended"
                break
            reply = self._execute(joints, grip, state)
            used += reply["executed_steps"]
            state = reply["state"]
            if not reply["accepted"]:
                reason = reply["reason"]
                break
            if check_settle:
                angle = float(state["robot"]["gripper_joint_positions_rad"][0])
                stalled = abs(angle - prev_angle) < 0.002
                if probe_wait > 0:
                    probe_wait -= 1
                    if probe_wait == 0 and probe_prev_angle is not None:
                        progress = angle - probe_prev_angle
                        if progress < 0.05:
                            zero_prog_probes += 1
                            if angle >= 0.04 or zero_prog_probes >= 2:
                                unjam_locked = True
                        else:
                            zero_prog_probes = 0
                        probe_prev_angle = None
                    prev_angle = angle
                    stable = 0
                    continue
                if (
                    not unjam_locked
                    and grip == 1
                    and used >= 4
                    and angle < 0.12
                    and stalled
                ):
                    pos, _ = self._pose(state)
                    next_z = min(float(pos[2]) + retract_step_m, max_unjam_z)
                    if next_z > float(pos[2]) + 1e-4:
                        plan = self.env.solve_ik(
                            [float(pos[0]), float(pos[1]), next_z],
                            goal.as_quat().tolist(),
                            expected_state_id=state["state_id"],
                        )
                        if plan["ok"]:
                            arm_cand = np.asarray(
                                plan["joint_positions_rad"], dtype=float
                            )
                            arm_cand = np.clip(arm_cand, lim[:, 0], lim[:, 1])
                            joints = arm_cand.tolist()
                            target = np.array(
                                [float(pos[0]), float(pos[1]), next_z],
                                dtype=float,
                            )
                            did_retract = True
                            step_budget = min(steps + 16, step_budget + 4)
                            probe_prev_angle = angle
                            probe_wait = 3
                            stable = 0
                            prev_angle = angle
                            continue
                moved_or_aligned = (grip == 0 and angle <= 0.01) or (
                    grip == 1 and angle >= 0.05
                )
                if moved_or_aligned and abs(angle - prev_angle) < 0.001:
                    stable += 1
                else:
                    stable = 0
                prev_angle = angle
                if used >= min_settle_steps and stable >= 3:
                    break
        if self._ended(state):
            reason = "episode_ended"
        elif reason == "reached" and state["gripper_target_native"] != grip:
            reason = "gripper_target_mismatch"
        settle_tol = 0.025 if did_retract else 0.012
        result = self._result(
            "set_gripper",
            state,
            target,
            goal,
            used,
            reason,
            grip=grip,
            tol=settle_tol,
            ori_tol=0.05,
        )
        if reason == "reached" and not result["ok"]:
            result["stop_reason"] = "arm_drift"
        return result
