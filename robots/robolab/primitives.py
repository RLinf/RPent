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

"""Measured TCP and gripper control over RoboLab's native joint channel."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, Field, FiniteFloat, ValidationInfo
from scipy.spatial.transform import Rotation

from robots.robolab.env_client import RoboLabEnvClient
from rpent.tools import ToolResult, tool, tool_error
from rpent.tools.toolkit import ToolCancelled


def _unit_quaternion(value: list[float]) -> list[float]:
    if abs(np.linalg.norm(value) - 1.0) > 1e-3:
        raise ValueError("Expected a unit quaternion in xyzw order")
    return value


def _require_delta(
    rotation: list[float] | None, info: ValidationInfo
) -> list[float] | None:
    # Pydantic omits dxyz from validated fields if the vector itself is invalid.
    if rotation is None and "dxyz" in info.data and info.data["dxyz"] is None:
        raise ValueError("Provide dxyz or rotation_vector_world")
    return rotation


Vector = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Quaternion = Annotated[
    list[FiniteFloat],
    Field(min_length=4, max_length=4),
    AfterValidator(_unit_quaternion),
]
GripperCommand = Annotated[FiniteFloat, Field(ge=-1, le=1)]
Grip = Annotated[
    GripperCommand | Literal["hold"],
    Field(json_schema_extra={"default": 0.0}),
]
Positive = Annotated[FiniteFloat, Field(gt=0)]
StepCount = Annotated[int, Field(ge=1, le=1000)]
Steps = Annotated[StepCount, Field(json_schema_extra={"default": 120})]
GripperSteps = Annotated[StepCount, Field(json_schema_extra={"default": 25})]


def _native_gripper(gripper: Grip, state: dict) -> int | ToolResult:
    if gripper not in (0, "hold"):
        return int(gripper > 0)
    target = state["gripper_target_native"]
    if target is None:
        return tool_error(
            "unknown_gripper_target", "Specify a negative or positive gripper command"
        )
    return target


def _motion_error(exc: Exception, used: int) -> ToolResult:
    data = {"error": str(exc), "steps_used": used}
    if isinstance(exc, ToolCancelled):
        return ToolResult(data={**data, "code": "tool_cancelled", "interrupted": True})
    # An unacknowledged write may have advanced the simulator.
    return ToolResult(data=data, execution_uncertain=True)


@dataclass
class _FingerFeedback:
    """Track finger travel and the response to each upward probe for one call."""

    angle: float
    stable_steps: int = 0
    probe_angle: float = 0.0
    probe_steps: int = 0
    failed_probes: int = 0
    retract_locked: bool = False

    def begin_probe(self) -> None:
        """Measure progress over three steps including the first new target."""
        self.probe_angle = self.angle
        self.probe_steps = 3
        self.stable_steps = 0

    def observe(self, angle: float, grip: int) -> bool:
        """Return whether closure stalled near the open position."""
        delta = abs(angle - self.angle)
        self.angle = angle
        if self.probe_steps:
            self.probe_steps -= 1
            if self.probe_steps == 0:
                if angle - self.probe_angle >= 0.05:
                    self.failed_probes = 0
                else:
                    # A wide object can stop a closing finger. Avoid lifting it further.
                    self.failed_probes += 1
                    self.retract_locked = angle >= 0.04 or self.failed_probes >= 2
            return False
        aligned = angle >= 0.05 if grip else angle <= 0.01
        self.stable_steps = self.stable_steps + 1 if aligned and delta < 0.001 else 0
        return grip == 1 and not self.retract_locked and angle < 0.12 and delta < 0.002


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
    """Control the DROID arm and gripper through acknowledged one-step commands."""

    def __init__(
        self,
        env: RoboLabEnvClient,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env, self.check_cancelled = env, check_cancelled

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

    def _apply(self, state: dict, joints: list, grip: int) -> dict:
        self.check_cancelled()
        return self.env.apply_joint_target([*joints, grip], state=state)

    def _motion_data(self, state, target, goal, used, diagnostic):
        position, rotation = self._pose(state)
        return {
            "steps_used": used,
            "motion_attempted": used > 0,
            "final_eef_pos": position.tolist(),
            "final_quaternion_xyzw": rotation.as_quat().tolist(),
            "final_dist_m": float(np.linalg.norm(target - position)),
            "final_orientation_error_rad": float((goal * rotation.inv()).magnitude()),
            "gripper_target_native": state["gripper_target_native"],
            "episode_id": state["episode_id"],
            "state_id": state["state_id"],
            "control_steps": state["control_steps"],
            "ik": diagnostic,
        }

    @tool
    def move_delta(
        self,
        dxyz: Vector | None = None,
        rotation_vector_world: Annotated[
            Vector | None, Field(validate_default=True), AfterValidator(_require_delta)
        ] = None,
        gripper: Grip = 0.0,
        max_steps: Steps = 120,
        step_clip: Annotated[
            Positive, Field(json_schema_extra={"default": 0.008})
        ] = 0.008,
        tol: Annotated[Positive, Field(json_schema_extra={"default": 0.003})] = 0.003,
        ori_tol: Positive | None = None,
    ) -> ToolResult:
        """Move the DROID TCP relative to its measured starting pose. Supply dxyz, rotation_vector_world, or both.

        Args:
            dxyz: World XYZ displacement in meters. Omit for rotation in place.
            rotation_vector_world: World-axis rotation vector in radians, applied once.
            gripper: Negative opens, positive closes, zero or "hold" keeps the target.
            max_steps: Maximum number of native control steps.
            step_clip: Translation increment in meters. The default enables adaptive speed.
            tol: Position tolerance in meters.
            ori_tol: Orientation tolerance in radians, default 0.05.
        """
        state = self.env.motion_state()
        position, rotation = self._pose(state)
        if rotation_vector_world is not None:
            rotation = Rotation.from_rotvec(rotation_vector_world) * rotation
        return self._servo(
            "move_delta",
            state,
            position if dxyz is None else position + dxyz,
            rotation,
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            ori_tol=ori_tol or 0.05,
            step_clip=step_clip,
            adaptive_speed=abs(step_clip - 0.008) < 1e-9,
        )

    @tool
    def move_pose(
        self,
        xyz: Vector | None = None,
        quaternion_xyzw: Quaternion | None = None,
        gripper: Grip = 0.0,
        max_steps: Steps = 120,
        step_clip: Positive | None = None,
        tol: Annotated[Positive, Field(json_schema_extra={"default": 0.012})] = 0.012,
        ori_tol: Positive | None = None,
    ) -> ToolResult:
        """Move the DROID TCP to a numeric world pose. Supply position, orientation, or both.

        Args:
            xyz: Absolute XYZ in meters. Omit to keep the starting position.
            quaternion_xyzw: Unit world-from-TCP quaternion. Omit to keep the starting orientation.
            gripper: Negative opens, positive closes, zero or "hold" keeps the target.
            max_steps: Maximum number of native control steps.
            step_clip: Translation increment in meters. Omit for adaptive speed starting at 0.02.
            tol: Position tolerance in meters.
            ori_tol: Orientation tolerance in radians, default 0.05.
        """
        if xyz is None and quaternion_xyzw is None:
            return tool_error("invalid_pose", "Provide xyz or quaternion_xyzw")
        state = self.env.motion_state()
        position, rotation = self._pose(state)
        return self._servo(
            "move_pose",
            state,
            position if xyz is None else np.asarray(xyz),
            rotation
            if quaternion_xyzw is None
            else Rotation.from_quat(quaternion_xyzw),
            gripper=gripper,
            max_steps=max_steps,
            tol=tol,
            ori_tol=ori_tol or 0.05,
            step_clip=step_clip or 0.02,
            adaptive_speed=step_clip is None,
        )

    @tool
    def set_gripper(
        self, gripper: GripperCommand, steps: GripperSteps = 25
    ) -> ToolResult:
        """Open, close or hold the DROID gripper and report measured finger progress.

        A stalled close can raise the TCP target up to 9 mm in world Z and use up
        to 16 extra steps. Check the images to confirm a grasp.

        Args:
            gripper: Negative opens, positive closes, zero keeps the current command.
            steps: Base budget. Holds and calls under 10 steps run for the requested
                duration without lifting. Longer open or close calls can settle early.
        """
        state = self.env.motion_state()
        grip = _native_gripper(gripper, state)
        if isinstance(grip, ToolResult):
            return grip
        target, goal = self._pose(state)
        start_z = float(target[2])
        limits = np.asarray(state["arm_limits_rad"])
        joints = np.clip(
            state["robot"]["arm_joint_positions_rad"], limits[:, 0], limits[:, 1]
        ).tolist()
        feedback = _FingerFeedback(state["robot"]["gripper_joint_positions_rad"][0])
        monitor = gripper != 0 and steps >= 10
        used, budget, retracts = 0, steps, 0
        diagnostic = None
        try:
            while True:
                if self._ended(state):
                    reason = "episode_ended"
                    break
                self.check_cancelled()
                retract = None
                if monitor and used:
                    angle = state["robot"]["gripper_joint_positions_rad"][0]
                    stalled = feedback.observe(angle, grip)
                    next_budget = min(steps + 16, budget + 4)
                    if stalled and used >= 4 and next_budget - used >= 3:
                        x, y, z = state["robot"]["eef_position_world_m"]
                        next_z = min(z + 0.003, start_z + 0.009)
                        if next_z > z + 0.0001:
                            retract = [x, y, next_z]
                if retract is not None:
                    plan = self.env.solve_ik(
                        retract,
                        goal.as_quat().tolist(),
                        expected_state_id=state["state_id"],
                    )
                    if not plan["ok"]:
                        reason, diagnostic = plan["reason"], plan
                        break
                    joints = plan["joint_positions_rad"]
                elif used >= 6 and feedback.stable_steps >= 3:
                    reason = "reached"
                    break
                elif used >= budget:
                    reason = "budget_exhausted" if monitor else "steps_completed"
                    break

                reply = self._apply(state, joints, grip)
                used += reply["executed_steps"]
                state = reply["state"]
                if not reply["accepted"]:
                    reason = reply["reason"]
                    break
                if retract is not None:
                    target = np.asarray(retract)
                    budget = next_budget
                    retracts += 1
                    feedback.begin_probe()
        except Exception as exc:
            return _motion_error(exc, used)

        data = self._motion_data(state, target, goal, used, diagnostic)
        if reason in ("reached", "steps_completed", "budget_exhausted"):
            if state["gripper_target_native"] != grip:
                reason = "gripper_target_mismatch"
            elif (
                data["final_dist_m"] > (0.025 if retracts else 0.012)
                or data["final_orientation_error_rad"] > 0.05
            ):
                reason = "arm_drift"
        return ToolResult(
            data={
                **data,
                "name": "set_gripper",
                "ok": reason in ("reached", "steps_completed"),
                "stop_reason": reason,
                "settled": reason == "reached" if monitor else None,
                "step_budget": budget,
                "retract_count": retracts,
                "retract_locked": feedback.retract_locked,
                "tcp_delta_z_m": data["final_eef_pos"][2] - start_z,
            }
        )

    def _servo(
        self,
        name: str,
        state: dict,
        target: np.ndarray,
        goal: Rotation,
        *,
        gripper: Grip,
        max_steps: int,
        step_clip: float,
        tol: float,
        ori_tol: float,
        adaptive_speed: bool,
    ) -> ToolResult:
        grip = _native_gripper(gripper, state)
        if isinstance(grip, ToolResult):
            return grip
        used, stagnant, best = 0, 0, float("inf")
        z_first_steps, xy_steps = 0, 0
        i_err = np.zeros(3, dtype=float)
        prev_cmd = prev_position = None
        carrying = adaptive_speed and grip == 1
        wide_grasp = state["robot"]["gripper_joint_positions_rad"][0] < 0.28
        diagnostic = None
        try:
            while True:
                self.check_cancelled()
                if self._ended(state):
                    reason = "episode_ended"
                    break
                position, rotation = self._pose(state)
                delta = target - position
                error = (goal * rotation.inv()).as_rotvec()
                distance, angle = (
                    float(np.linalg.norm(delta)),
                    float(np.linalg.norm(error)),
                )
                if (
                    distance <= tol
                    and angle <= ori_tol
                    and state["gripper_target_native"] == grip
                ):
                    reason = "reached"
                    break
                if used >= max_steps:
                    reason = "budget_exhausted"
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
                reply = self._apply(state, plan["joint_positions_rad"], grip)
                used += reply["executed_steps"]
                state = reply["state"]
                if not reply["accepted"]:
                    reason = reply["reason"]
                    break
        except Exception as exc:
            return _motion_error(exc, used)

        return ToolResult(
            data={
                **self._motion_data(state, target, goal, used, diagnostic),
                "name": name,
                "ok": reason == "reached",
                "stop_reason": reason,
            }
        )
