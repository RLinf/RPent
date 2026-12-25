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

"""Single and dual ARX5 primitives for the physical Harness V2 evaluator."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.observation import pose_matrix
from robots.arx5.thresholds import BASELINE
from robots.rl.envs.real_arx_common import (
    ArxPlanning,
    _Hover,
    _motion_error,
    _Move,
    _Transport,
)
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.geometry import rpy_of
from rpent.tools import ToolResult
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")


def _along_path(delta: np.ndarray, direction: np.ndarray) -> bool:
    """Match forward travel in the original path corridor, in any orientation."""
    forward = float(delta @ direction)
    transverse = np.linalg.norm(delta - forward * direction)
    return forward > transverse and transverse <= BASELINE.replan_position_m


@dataclass(frozen=True)
class _Approach:
    """Pose choices and state to carry through one preview and execution."""

    rotation: np.ndarray
    tools: tuple[tuple[np.ndarray, str], ...]
    opening: float
    measured_open: bool
    open_jaws: bool
    transport: _Transport | None
    restoring_transport: bool
    restored_hover: _Hover | None
    pending_hover: _Hover | None
    adjustment: str


class RealArxRLPrimitives(ArxPlanning):
    """Use the same station for either active arm or a dual-arm episode."""

    environment_name = "real_arx"

    @classmethod
    def tool_profile(cls, toolkit, perception):
        """Keep the standard schema and mark only moves immediately before a close."""
        from robots.rl.envs import get_env_spec
        from robots.rl.toolkit import ActionBatch, DualArmBatch

        spec = get_env_spec(cls.environment_name)
        batch = DualArmBatch if spec.action_kind == "dual_arm" else ActionBatch
        execute = batch(toolkit).execute_actions

        def run(actions, observe="none"):
            perception._preclose = (
                following.action == "set_gripper"
                and following.opening < 0.5
                and getattr(move, "arm", None) == getattr(following, "arm", None)
                for move, following in pairwise(actions)
                if move.action == "move_to"
            )
            try:
                return execute(actions=actions, observe=observe)
            finally:
                perception._preclose = iter(())

        return execute.with_handler(run), (spec.cameras,) * 3

    def __init__(
        self,
        *,
        env: ArxStation,
        check_cancelled: Callable[[], None],
        sam3_client: Any = None,
        state: Any = None,
        record_artifacts: bool = False,
        confirm_move_fn: Callable[[str], bool] | None = None,
    ):
        self._init_planning(env)
        self._confirm_move_fn = confirm_move_fn
        self._done = False
        self._recording: tuple[dict, dict] | None = None
        self._opened_token: dict[str, str] = {}
        self._stopped_path: dict[str, tuple[str, np.ndarray]] = {}
        self._transport: dict[str, _Transport] = {}
        self._tilt_hint: dict[str, _Transport] = {}
        self._preclose: Iterator[bool] = iter(())
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            record_artifacts=record_artifacts,
            sim2real={"enabled": False},
            segment_min_score=self.perception.segment_min_score,
        )
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    def mark_operator_complete(self, *, success: bool = True) -> None:
        """Only the operator determines whether a physical task succeeded."""
        self._done = True
        self._success = success

    def native_success(self) -> bool:
        return self._success

    @property
    def ended(self) -> bool:
        return self._done or self.env_steps >= self._max_episode_steps

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {
            "terminated": self._success,
            "truncated": self.ended and not self._success,
        }

    def _pose(
        self, side: str, reading: dict, state: dict | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if state is None:
            state = reading["state"]
        return self.env.tcp_pose(
            side, pose_matrix(state), opening=self.env.opening(reading, state)
        )

    def record_observation(self, **kwargs):
        """Share poses only within one recording. Commands always read a fresh token."""
        self._recording = self.env.capture_with_poses()
        try:
            return super().record_observation(**kwargs)
        finally:
            self._recording = None

    def robot_state(self) -> dict:
        """Report grasp poses and normalized measured motor openings."""
        result = {
            "env_steps": self.env_steps,
            "table_height_above_base_m": self.coordinates.table_height_m,
        }
        for side in self.env.active:
            reading = (
                self._recording[1][side] if self._recording else self.env.observe(side)
            )
            xyz, rotation = self._pose(side, reading)
            if not self._steps and self.env_steps == 0:
                self._initial_poses.setdefault(side, (xyz, rotation))
            arm_state = {
                "pose": {
                    "xyz": self.coordinates.points(xyz).round(4).tolist(),
                    "orientation_rpy": rpy_of(rotation),
                },
                "opening": round(self.env.opening(reading, reading["state"]), 3),
            }
            if len(self.env.active) == 1:
                result.update(arm_state)
            else:
                result[side] = arm_state
        return result

    def capture_all(self) -> dict:
        """Share a single RGB-D acquisition across the selected views."""
        return self._recording[0] if self._recording else self.env.capture()

    def _side(self, arm: str | None) -> str:
        if len(self.env.active) == 1 and arm is None:
            return self.env.active[0]
        if arm is None or arm not in self.env.active:
            raise ValueError(f"Expected active arm among {self.env.active}")
        return arm

    def _send(
        self,
        side: str,
        reading: dict,
        method: str,
        *,
        flipped: bool = False,
        adjustment: str = "",
        pending_hover: _Hover | None = None,
        transport: _Transport | None = None,
        path: tuple[np.ndarray, np.ndarray] | None = None,
        **params: Any,
    ) -> ToolResult:
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        note = (
            " (equivalent jaw target 180 degrees from requested orientation)"
            if flipped
            else ""
        )
        if adjustment:
            note += f" ({adjustment})"
        if self._confirm_move_fn and not self._confirm_move_fn(
            f"{side} {method}{note} {params}"
        ):
            self.mark_operator_complete(success=False)
            return ToolResult(data={"status": "error", "error": "operator_cancelled"})
        self._check_cancelled()
        try:
            result = self.env.command(side, reading, method, **params)
        except Exception:
            self._done = True
            raise
        if result["command_sent"]:
            self.env_steps += 1
            self._stopped_path.pop(side, None)
            self._opened_token.pop(side, None)
            self._tilt_hint.pop(side, None)
            self._transport.pop(side, None)
            if transport is not None:
                self._transport[side] = transport
            self._hover.pop(side, None)
            if (
                pending_hover is not None
                and result["ok"]
                and result.get("goal_reached", True)
                and result["control"]["ready"]
                and result["control"]["token"]
            ):
                # Carry only the orientation hint across our own open-jaw waypoint.
                # The next move still previews the full path with a fresh reading.
                self._hover[side] = replace(
                    pending_hover,
                    step=self.latest_step + 1,
                    token=result["control"]["token"],
                )
        if not self.env.allow_motion:
            self._done = True
        return self._action_feedback(
            side, reading, method, params, result, flipped, adjustment, path
        )

    def _action_feedback(
        self,
        side: str,
        reading: dict,
        method: str,
        params: dict,
        result: dict,
        flipped: bool,
        adjustment: str,
        path: tuple[np.ndarray, np.ndarray] | None,
    ) -> ToolResult:
        """Update contact and blocked-path state from the measured result."""
        data = {"arm": side, "status": "ok" if result["ok"] else "error"}
        if flipped:
            data["reason"] = "parallel_jaw_flip"
        if method == "move_interpolated_pose" and result.get("feedback") is not None:
            error = self.env.pose_error(reading, result["feedback"], params)
            data["position_error_m"] = error.tcp_m
            data["rotation_error_rad"] = float(np.deg2rad(error.angle_deg))
        if result["status"] == "completed_within_tolerance":
            data["reason"] = (
                "parallel_jaw_flip, completed_within_tolerance"
                if flipped
                else "completed_within_tolerance"
            )
        if result.get("goal_reached") is False and result["ok"]:
            # An IK fallback can complete the midpoint only. Re-plan before gripping.
            data.update(status="partial", reason=result["status"])
            return ToolResult(data=data)
        if method == "set_gripper" and result["command_sent"]:
            self._scene_start = self.latest_step + 1
            self._grasp_z.pop(side, None)
            if params["mode"] == "open" and result["ok"] and result["control"]["ready"]:
                self._opened_token[side] = result["control"]["token"]
            if params["mode"] == "close" and result["status"] == "stationary_contact":
                feedback = result["feedback"]
                grasp, tool = self._pose(side, reading, feedback)
                # Transport tilt is only available after a top-down grasp.
                if tool[2, 2] <= -np.cos(np.deg2rad(8)):
                    self._grasp_z[side] = float(grasp[2])
        if method == "set_gripper" and result.get("feedback"):
            feedback = result["feedback"]
            measured = self.env.opening(reading, feedback)
            data["opening"] = round(measured, 3)
            target = params.get("close_target_rad", reading["gripper_closed_rad"])
            if (
                params["mode"] == "close"
                and result["ok"]
                and result["status"] in {"completed", "closed_grasp_unconfirmed"}
                and abs(feedback["gripper_position_rad"] - target)
                <= BASELINE.gripper_endpoint_rad
            ):
                data.update(
                    grasp_status="closed_unconfirmed",
                    reason="Jaws reached the close target. Grasp unconfirmed. Check the latest view and locate the target again before retrying.",
                )
            if result["status"] == "stationary_contact":
                # Match Franka: measured contact may continue to a lift in this batch.
                requested = self.env.opening(reading, {"gripper_position_rad": target})
                data.update(
                    status="partial",
                    reason="opening_differs",
                    grasp_status="stationary_contact",
                    opening_error=round(requested - measured, 3),
                )
                return ToolResult(data=data)
        if result["status"] in {"stationary_partial", "contact_changed"}:
            reason = (
                "max_steps" if method == "move_interpolated_pose" else "gripper_timeout"
            )
            if result["status"] == "contact_changed":
                reason = "contact_changed"
            elif path is not None and result.get("feedback") is not None:
                start, goal = path
                travel = goal - start
                length = np.linalg.norm(travel)
                measured, _ = self._pose(side, reading, result["feedback"])
                remaining = goal - measured
                # Positive means the measured TCP stopped below the goal.
                data["height_error_m"] = float(remaining[2])
                if (
                    length > self.motion.tcp_recheck_m
                    and np.linalg.norm(remaining) > self.motion.tcp_recheck_m
                    and _along_path(remaining, travel / length)
                ):
                    self._stopped_path[side] = (
                        result["control"]["token"],
                        travel / length,
                    )
                    reason = (
                        "blocked. Motion stopped short. Contact unconfirmed. "
                        "Do not push farther along this path. Batch stopped before subsequent actions."
                    )
                    logger.info(
                        "ARX5 %s stopped short, remaining_xyz_m=%s", side, remaining
                    )
            if "fingertip_" in adjustment:
                reason = f"{reason}, {adjustment}"
            data.update(status="partial", reason=reason)
            return ToolResult(data=data)
        if adjustment:
            data["reason"] = ", ".join(filter(None, [adjustment, data.get("reason")]))
        if not result["ok"]:
            data["error"] = result["status"]
        return ToolResult(data=data)

    def _resolve_approach(
        self, move: _Move, rotation: np.ndarray
    ) -> _Approach | ToolResult:
        """Resolve explicit, transport, hover and return orientations in priority order."""
        side, reading = move.side, move.reading
        current, target, xyz = move.current, move.requested, move.xyz
        transport = self._transport.get(side)
        hint = self._tilt_hint.get(side)
        if (transport or hint) and not self.env.has_contact(side, reading):
            self._transport.pop(side, None)
            self._tilt_hint.pop(side, None)
            transport = hint = None
        adjustment = ""
        restoring_transport = False
        if move.orientation_rpy is not None:
            # The model may explicitly accept a suggested tilt or override it.
            if (
                hint is not None
                and np.linalg.norm(hint.target - target) <= 0.001
                and np.allclose(rotation, hint.tool, atol=0.002)
            ):
                transport = replace(hint, tool=rotation)
            elif transport is not None and not np.allclose(
                rotation, transport.tool, atol=0.002
            ):
                transport = None
        elif transport is not None:
            # Track measured height across waypoints, including sub-step descents.
            # The endpoint recheck tolerance is unrelated to transport direction.
            peak_z = max(transport.peak_z, float(current[2]))
            if peak_z - target[2] >= BASELINE.min_step_m:
                restoring_transport = True
                rotation = transport.upright
                adjustment = f"transport_orientation_restored orientation_rpy={rpy_of(rotation)} rad"
                transport = None
            else:
                transport = replace(transport, peak_z=peak_z)
                rotation = transport.tool

        opening = self.env.opening(reading, reading["state"])
        measured_open = (
            abs(reading["state"]["gripper_position_rad"] - reading["gripper_open_rad"])
            <= BASELINE.gripper_endpoint_rad
        )
        open_jaws = measured_open and side not in self._grasp_z
        # An unrelated rejected preview changes neither the pose nor the token.
        restored = False
        pending_hover = None
        hover = self._hover.get(side)
        if hover is not None and (
            hover.step != self.latest_step
            or hover.token != reading["control"]["token"]
            or not open_jaws
        ):
            self._hover.pop(side)
            hover = None
        if hover is not None and xyz is not None and move.orientation_rpy is None:
            match = self.motion.hover_match_m
            distance = np.linalg.norm(hover.xyz[:2] - xyz[:2])
            if distance > match:
                current_xy = self.coordinates.points(current)[:2]
                if distance < np.linalg.norm(hover.xyz[:2] - current_xy):
                    pending_hover = hover
            elif xyz[2] >= hover.xyz[2] - match:
                rotation = hover.tool
                restored = True
                adjustment = (
                    f"hover_orientation_restored orientation_rpy={rpy_of(rotation)} rad"
                )
                logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
            elif rotation[2, 2] > -np.cos(np.deg2rad(5)):
                return _motion_error(
                    side,
                    "approach_orientation_missing",
                    "No motion sent. Current approach is tilted." + hover.retry(),
                )

        tools = ((rotation, "requested"),)
        if move.orientation_rpy is not None:
            tools = self._orientation_options(
                move,
                rotation,
                translating=xyz is not None
                and np.linalg.norm(target - current) > 0.005,
                open_jaws=open_jaws,
            )
            # A full-pose retry can otherwise try the rejected shorter turn first.
            if (
                hover is not None
                and xyz is not None
                and len(tools) == 2
                and np.linalg.norm(hover.xyz - xyz) <= self.motion.hover_match_m
                and np.allclose(tools[1][0], hover.tool, atol=0.002)
            ):
                tools = tools[::-1]
        elif not restored and open_jaws and xyz is not None:
            reference = self._return_orientation(move)
            if reference is not None:
                return_tool, direct = reference
                if direct:
                    tools = ((return_tool, "start"),)
                elif not np.allclose(rotation, return_tool):
                    tools += ((return_tool, "start"),)
        return _Approach(
            rotation=rotation,
            tools=tools,
            opening=opening,
            measured_open=measured_open,
            open_jaws=open_jaws,
            transport=transport,
            restoring_transport=restoring_transport,
            restored_hover=hover if restored else None,
            pending_hover=pending_hover,
            adjustment=adjustment,
        )

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
        arm: str | None = None,
    ) -> ToolResult:
        """Transform an absolute general-frame TCP target into the selected J6 frame."""
        preclose = next(self._preclose, False)
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        side = self._side(arm)
        reading = self.env.observe(side)
        current, current_rotation = self._pose(side, reading)
        target = (
            current if xyz is None else self.coordinates.world_position(np.asarray(xyz))
        )
        rotation = current_rotation
        if orientation_rpy is not None:
            rotation = Rotation.from_euler("xyz", orientation_rpy).as_matrix()
        if not np.isfinite(target).all() or target[2] < 0:
            return ToolResult(
                data={"status": "error", "error": "invalid_or_below_table"}
            )

        # Only suppress a repeat from the same unchanged arm state. Other
        # directions and explicit gripper actions remain available immediately.
        stopped = self._stopped_path.get(side)
        if (
            stopped is not None
            and stopped[0] == reading["control"]["token"]
            and _along_path(target - current, stopped[1])
        ):
            logger.info("ARX5 %s skipped repeated push, target_m=%s", side, target)
            return _motion_error(
                side,
                "blocked",
                "No motion sent. This path previously stopped short. "
                "Do not push farther. Replan from the measured pose and images.",
            )

        move = _Move(
            side, reading, current, current_rotation, target, xyz, orientation_rpy
        )
        approach = self._resolve_approach(move, rotation)
        if isinstance(approach, ToolResult):
            return approach
        support, top = self._grasp_surfaces(
            move, approach.rotation, open_jaws=approach.open_jaws, preclose=preclose
        )
        failures = []
        for tool, branch in approach.tools:
            self._check_cancelled()
            target = move.requested
            limit_note = ""
            if approach.measured_open and self.motion.open_fingers is not None:
                limited = self._fingertip_target(
                    move,
                    tool,
                    approach.opening,
                    support,
                    None if branch == "start" else top,
                )
                if isinstance(limited, ToolResult):
                    return limited
                target, limit_note = limited
            params, plan = self._preview_pose(
                move,
                target,
                tool,
                approach.opening,
                open_jaws=approach.measured_open,
            )
            status = plan["status"]
            if status in ("prepared", "completed"):
                adjustment = approach.adjustment
                if branch == "start":
                    adjustment = (
                        f"start_orientation_restored orientation_rpy={rpy_of(tool)} rad"
                    )
                    logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
                if limit_note:
                    adjustment = ", ".join(filter(None, [adjustment, limit_note]))
                    logger.info("ARX5 %s %s", side, adjustment)
                # Omitting tool_offset disables the service's implicit midpoint
                # retry if a fresh IK check fails after operator confirmation.
                return self._send(
                    side,
                    reading,
                    "move_interpolated_pose",
                    path=(current, target),
                    flipped=branch == "flipped",
                    adjustment=adjustment,
                    pending_hover=approach.pending_hover
                    if branch == "requested"
                    else None,
                    transport=approach.transport,
                    **params,
                )
            if status in {"fingertip_table_limit", "fingertip_path_unsupported"}:
                reason = (
                    "Open fingertips lack table clearance along the path. Lift first."
                    if status == "fingertip_table_limit"
                    else "The arm service needs an update for fingertip path checks."
                )
                return _motion_error(side, status, "No motion sent. " + reason)
            failures.append(
                f"{branch} {status} at segment {plan.get('failed_segment', 'n/a')}"
            )
            if status != "ik_rejected":
                break
        suggestion = ""
        if (
            status == "ik_rejected"
            and approach.open_jaws
            and side in self._opened_token
            and self._opened_token[side] == reading["control"]["token"]
            and xyz is not None
            and orientation_rpy is None
            and approach.restored_hover is None
            and target[2] - current[2] > 2 * self.motion.hover_match_m
            and np.linalg.norm(target[:2] - current[:2]) <= self.motion.hover_match_m
        ):
            suggestion = self._preview_shorter_lift(move, target, approach.opening)
        if (
            status == "ik_rejected"
            and not approach.open_jaws
            and xyz is not None
            and not approach.restoring_transport
        ):
            transport = approach.transport
            upright = transport.upright if transport is not None else tool
            candidate = self._preview_transport(move, target, upright)
            if candidate is not None:
                rpy = rpy_of(candidate.tool)
                if orientation_rpy is None:
                    return self._send(
                        side,
                        reading,
                        "move_interpolated_pose",
                        path=(current, target),
                        adjustment=f"transport_tilt orientation_rpy={rpy} rad",
                        transport=candidate,
                        **self.env.wrist_pose(
                            side, target, candidate.tool, opening=approach.opening
                        ),
                    )
                self._tilt_hint[side] = candidate
                suggestion = (
                    f" Transport IK preview passed at the same XYZ with orientation_rpy={rpy} rad."
                    " Clearance unverified."
                )
        if approach.restored_hover is not None:
            suggestion = self._preview_restored_hover(
                move, approach.restored_hover, approach.opening, status
            )
        if (
            status == "ik_rejected"
            and approach.open_jaws
            and xyz is not None
            and orientation_rpy is not None
            and approach.rotation[2, 2] <= -np.cos(np.deg2rad(5))
        ):
            suggestion = self._preview_lower_hover(move, target, approach.tools)
        return _motion_error(
            side,
            status,
            ", ".join(failures)
            + ". No motion sent."
            + (suggestion or " Replan the pose."),
        )

    def set_gripper(self, opening: float, arm: str | None = None) -> ToolResult:
        """Open fully or close to this arm's configured target."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        side = self._side(arm)
        self._hover.pop(side, None)
        mode = "open" if opening >= 0.5 else "close"
        target = self.env.close_targets[side]
        params = (
            {"close_target_rad": target}
            if mode == "close" and target is not None
            else {}
        )
        return self._send(
            side, self.env.observe(side), "set_gripper", mode=mode, **params
        )


class RealDualArxRLPrimitives(RealArxRLPrimitives):
    """Use the dual-arm action schema and camera names."""

    environment_name = "real_dual_arx"
