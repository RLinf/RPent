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

"""Closed-loop dual-arm Rubik's cube manipulation primitives on the real R2.

Mirrors the verified MuJoCo RGB-D + FoundationPose pipeline onto real R2
hardware:
  * Four-stage tabletop autonomous visual pickup (``table_survey`` ->
    ``table_closeup_verify`` -> yaw-aligned top-layer grasp & smooth
    yaw-leveling lift -> ``midair_handoff`` to left middle-layer hold).
  * Symmetric dual-arm twists (``twist_top`` on ``+z``, ``twist_side`` on
    ``-y``/``+y``) with pre-grasp and post-release FoundationPose sensing.
  * Single-handoff ``switch_holder`` and 90-degree ``reorient_handoff`` with
    clamped visual tilt compensation, ``switch_grab`` / ``reorient_grab``
    re-localization, and tracker reset on discrete reorientations.
  * Negative-feedback visual recentering (``_recenter_cube_to_nominal_hold``)
    to compensate pad slip back to ``nominal_position``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
import types
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from robots.r2.cube_state import CubeState
from robots.r2.hardware.r2 import (
    R2_LEFT_ARM_LIMITS_HIGH,
    R2_LEFT_ARM_LIMITS_LOW,
    R2_LEFT_READY_QPOS,
    R2_RIGHT_ARM_LIMITS_HIGH,
    R2_RIGHT_ARM_LIMITS_LOW,
    R2_RIGHT_READY_QPOS,
    R2KinematicsAdapter,
)

__all__ = [
    "CUBE_EDGE",
    "CubeStepStats",
    "R2CubeFault",
    "R2CubeReal",
    "R2CubeRealConfig",
]

_LOGGER = logging.getLogger(__name__)

CUBE_EDGE: float = 0.057
"""Edge length of a standard 3x3x3 Rubik's cube in metres."""

_LAYER_GRASP_OFFSET: float = CUBE_EDGE / 3.0 + 0.003
"""Pad-midpoint offset from the cube centre for an outer layer twist (22 mm)."""

_RIGHT_U_GRASP = (0.0, 0.0, _LAYER_GRASP_OFFSET)

# Gripper axes as cube-frame columns (x, y, z); fingers close along y, approach along +z.
_LEFT_BODY_GRIPPER = ((0, 0, 1), (-1, 0, 0), (0, -1, 0))
_RIGHT_BODY_GRIPPER = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
_RIGHT_U_GRIPPER = ((0, 1, 0), (1, 0, 0), (0, 0, -1))
_LEFT_U_GRIPPER = ((0, -1, 0), (-1, 0, 0), (0, 0, -1))

# Safe raised outboard intermediate joint poses for lifting arms from HOME
# without sweeping forearms across the thighs/torso before reaching start pose.
_START_CLEAR_Q: dict[str, np.ndarray] = {
    "right": np.array([-0.85, -0.55, 0.20, 1.00, -0.60, -0.15, 0.30], dtype=np.float64),
    "left": np.array([-0.85, 0.55, -0.20, -1.00, -0.60, 0.15, -0.30], dtype=np.float64),
}

# Tool-frame rotation from the gripper flange frame (-1.57 rad about Z, from R2 URDF)
_TCP_IN_GRIPPER: dict[str, np.ndarray] = {
    side: Rotation.from_euler("z", -1.57).as_matrix() for side in ("left", "right")
}


def _gripper_rotation(
    frame_rotation: np.ndarray, columns: Sequence, side: str
) -> np.ndarray:
    """Return the TCP rotation for gripper axes given as frame-frame columns."""
    flange = np.asarray(columns, dtype=np.float64).T
    return frame_rotation @ flange @ _TCP_IN_GRIPPER[side]


_IK_SEGMENTS: int = 12

_AXIS_VECTORS: dict[str, np.ndarray] = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}


class R2CubeFault(RuntimeError):
    """A motion, grip, vision, or IK failure that makes the tracked cube state untrustworthy."""


@dataclass
class CubeStepStats:
    """Counters of the motion and perception queries issued during execution."""

    control_steps: int = 0
    pickups_executed: int = 0
    vision_queries: int = 0
    last_grip_opening: float = 0.0
    twists_executed: int = 0
    top_twists_executed: int = 0
    side_twists_executed: int = 0
    reorients_executed: int = 0
    handoffs_executed: int = 0
    retries: int = 0


@dataclass
class R2CubeRealConfig:
    """Geometry, grip, and motion settings of real-robot cube solving."""

    cube_position: tuple[float, float, float] = (0.42, 0.0, 1.15)
    cube_yaw_deg: float = 0.0
    #: Lateral offset (+/-y) of left/right body grasps from cube centre so both
    #: hands sit on opposite halves during dual-hand handoffs without finger collision
    #: and keep the opposite side face clear during side twists (14 mm, matching sim).
    body_grasp_offset_y: float = 0.014
    #: Closed gripping command for both left and right grippers (``1.0`` fully
    #: open, ``0.0`` full closure under the R2 controller's rated 0.5 current
    #: limit so the pads close continuously until firmly clamping the cube).
    hold_opening: float = 0.0
    open_opening: float = 1.0
    handoff_opening: float = 0.72
    contact_tolerance: float = 0.015
    verify_grip: bool = False
    #: Automatically run tiered hardware fault recovery (matching ``test_r2_env.py``)
    #: on pre-primitive health checks and aborted moves, holding safely in place
    #: and re-asserting holder clamping torque.
    auto_recover_faults: bool = True
    #: Global speed multiplier applied to arm velocities (and inversely to move durations).
    #: Use e.g. ``0.5`` for conservative half-speed verification or ``1.0`` for tuned default speed.
    speed_scale: float = 1.0
    control_hz: float = 25.0
    move_velocity: float = 0.85
    twist_velocity: float = 0.65
    settle_s: float = 0.15
    #: Stream twist/reorient arcs continuously via ``JointStream.track`` without
    #: intermediate stop-start braking, verifying physical arrival on the final waypoint.
    stream_arcs: bool = True
    #: Reuse the pose sensed by ``_recenter_cube_to_nominal_hold`` when the holder
    #: stayed stationary (below ``recenter_threshold``), avoiding back-to-back queries.
    reuse_recenter_pose: bool = True
    ik_position_tolerance: float = 3e-3
    ik_rotation_tolerance: float = math.radians(1.0)
    ik_restarts: int = 64
    max_joint_delta: float = 0.80
    park_max_delta: float = math.pi
    start_duration: float = 2.5
    start_velocity: float = 0.45
    park_hover: float = 0.10
    park_side_clearance: float = 0.038
    park_side_lift: float = 0.10
    park_clear_clearance: float = 0.16
    start_back_off: float = 0.0
    approach_hover: float = 0.050
    #: Distance from R2 controller TCP (114 mm from gripper base) to fingertip
    #: gripping-pad centre (fingertip distal end is 83.9 mm past TCP in R2 URDF;
    #: 73 mm places the distal tip ~11 mm from cube centre on outer-layer grasps
    #: for 17.4 mm pad engagement while clearing the middle layer and opposite pads).
    pad_depth: float = 0.073
    survey_height: float = 0.135
    survey_lift: float = 0.20
    survey_side_offset: float = 0.20
    standby_offset_y: float = 0.125
    pre_grasp_hover: float = 0.060
    pickup_lift_steps: int = 26
    recenter_threshold: float = 0.004
    recenter_limit: float = 0.022
    tilt_correction_threshold_deg: float = 1.2
    tilt_correction_max_deg: float = 5.0
    #: Maximum cube tilt (relative to nominal upright frame) tracked by the
    #: twisting gripper and body handoff grasp; protects wrist IK from noisy
    #: FoundationPose roll/pitch outliers while still centering on 3D position.
    max_twist_tilt_deg: float = 2.0

    def __post_init__(self) -> None:
        """Validate openings, rates, and tolerances."""
        for name in ("hold_opening", "open_opening", "handoff_opening"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}.")
            setattr(self, name, value)
        for name in (
            "speed_scale",
            "control_hz",
            "move_velocity",
            "twist_velocity",
            "contact_tolerance",
            "ik_position_tolerance",
            "ik_rotation_tolerance",
            "max_joint_delta",
            "start_duration",
            "start_velocity",
            "approach_hover",
            "pad_depth",
            "settle_s",
            "survey_height",
            "survey_lift",
            "survey_side_offset",
            "standby_offset_y",
            "pre_grasp_hover",
            "recenter_threshold",
            "recenter_limit",
            "park_side_lift",
            "park_clear_clearance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}.")
            setattr(self, name, value)
        if not 0.0 <= float(self.body_grasp_offset_y) <= 0.025:
            raise ValueError(
                f"body_grasp_offset_y must be in [0.0, 0.025], got {self.body_grasp_offset_y!r}."
            )
        if self.ik_restarts < 0:
            raise ValueError("ik_restarts must be nonnegative.")
        if float(self.max_twist_tilt_deg) < 0.0:
            raise ValueError(
                f"max_twist_tilt_deg must be nonnegative, got {self.max_twist_tilt_deg!r}."
            )
        if self.pickup_lift_steps < 1:
            raise ValueError(
                f"pickup_lift_steps must be at least 1, got {self.pickup_lift_steps!r}."
            )
        if not 0.0 <= self.contact_tolerance <= 0.5:
            raise ValueError("contact_tolerance must be in [0, 0.5].")
        if len(self.cube_position) != 3:
            raise ValueError("cube_position must have three values.")


class _CompilerWorld:
    """The slice of a world :class:`MoveToArmCompiler` reads."""

    def __init__(self, owner: "R2CubeReal") -> None:
        self._owner = owner

    @property
    def visual_sync(self) -> Any:
        """Return a view whose ``state`` is the tracked cube state."""
        return types.SimpleNamespace(state=self._owner.cube)

    def cube_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the tracked cube centre and body rotation."""
        return self._owner.cube_pose()


class R2CubeReal:
    """Execute compiled Rubik's cube operations on the real R2 robot.

    Supports symmetric holding (``holder`` in ``{"left", "right"}``),
    four-stage autonomous tabletop visual pickup via onboard RGB-D +
    FoundationPose, and closed-loop visual twists and handoffs.
    """

    def __init__(
        self,
        connection: Any,
        config: Optional[R2CubeRealConfig] = None,
        *,
        ik: Optional[
            Callable[[str, np.ndarray, np.ndarray], Optional[np.ndarray]]
        ] = None,
        pose_provider: Optional[Callable[[str], tuple[np.ndarray, np.ndarray]]] = None,
        on_discrete_reorient: Optional[Callable[[], None]] = None,
    ) -> None:
        self.connection = connection
        self.config = config or R2CubeRealConfig()
        self.holder: str = "left"
        self.free_park: str = "top"
        self.cube = CubeState()
        self.cube_position = np.asarray(self.config.cube_position, dtype=np.float64)
        self.nominal_position = self.cube_position.copy()
        self._nominal_frame = Rotation.from_euler(
            "z", self.config.cube_yaw_deg, degrees=True
        ).as_matrix()
        self.cube_rotation = self._nominal_frame.copy()
        self.stats = CubeStepStats()
        self.env = _CompilerWorld(self)
        self.before_primitive: Optional[Callable[[str], None]] = None
        self.pose_provider: Optional[Callable[[str], tuple[np.ndarray, np.ndarray]]] = (
            pose_provider
        )
        self.on_discrete_reorient: Optional[Callable[[], None]] = on_discrete_reorient
        self._ik = ik
        self._active_hold_cmd: dict[str, float] = {}
        self._holder_grip_asserted: set[str] = set()
        self._pose_fresh_after_recenter: bool = False

    def _scaled_vel(self, velocity: Optional[float] = None) -> float:
        base = self.config.move_velocity if velocity is None else float(velocity)
        return max(0.05, float(base) * float(self.config.speed_scale))

    def _scaled_dur(self, base_s: float, *, floor: float = 0.18) -> float:
        return max(
            float(floor), float(base_s) / max(float(self.config.speed_scale), 0.1)
        )

    def _enter(self, name: str) -> None:
        if self.before_primitive is not None:
            self.before_primitive(name)

    def _body_grasp(self, side: str) -> np.ndarray:
        y = float(self.config.body_grasp_offset_y)
        return np.array([0.0, -y if side == "right" else y, 0.0], dtype=np.float64)

    # ------------------------------------------------------------------
    # Pose and kinematics
    # ------------------------------------------------------------------

    def cube_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the current tracked/estimated cube centre and 3x3 rotation."""
        return self.cube_position.copy(), self.cube_rotation.copy()

    def sense_cube_pose(self, stage: str = "control") -> tuple[np.ndarray, np.ndarray]:
        """Refresh the cube 6D pose from ``pose_provider`` when one is attached."""
        if self.pose_provider is not None:
            self.stats.vision_queries += 1
            try:
                pos, rot = self.pose_provider(stage)
            except R2CubeFault:
                raise
            except Exception as error:
                raise R2CubeFault(
                    f"No cube estimate at stage {stage!r}: {error}"
                ) from error
            self.cube_position = np.asarray(pos, dtype=np.float64).reshape(3).copy()
            self.cube_rotation = np.asarray(rot, dtype=np.float64).reshape(3, 3).copy()
        return self.cube_pose()

    def measured_tcp(self, side: str) -> np.ndarray:
        """Return the controller's TCP position for ``side`` in ``base_link``."""
        state = self.connection.get_state()
        reported = getattr(
            state, "left_tcp_pose" if side == "left" else "right_tcp_pose", None
        )
        if reported is not None:
            position = np.asarray(reported, dtype=np.float64).reshape(-1)[:3]
            if np.any(position):
                return position.copy()
        joints = np.asarray(
            state.left_joint_positions
            if side == "left"
            else state.right_joint_positions,
            dtype=np.float64,
        ).reshape(7)
        adapter = R2KinematicsAdapter(side, waist_qpos=self._waist_qpos())
        return adapter.fk(joints)[:3, 3].copy()

    def holder_centre(self) -> np.ndarray:
        """Return the cube centre implied by the holding hand's joint-encoder FK."""
        offset = self._body_grasp(self.holder)
        return self._current_pad_midpoint(self.holder) - self.cube_rotation @ offset

    def rebase_to_holder(self) -> np.ndarray:
        """Move the tracked cube centre onto the holding hand's measured TCP."""
        self.cube_position = self.holder_centre()
        return self.cube_position.copy()

    def _current_tcp(self, side: str) -> np.ndarray:
        """Return the 4x4 TCP transform of ``side``'s measured joints from FK."""
        adapter = R2KinematicsAdapter(side, waist_qpos=self._waist_qpos())
        return adapter.fk(self._q(side))

    def _current_pad_midpoint(self, side: str) -> np.ndarray:
        """Return the world position of ``side``'s closed finger-pad midpoint."""
        tcp = self._current_tcp(side)
        return tcp[:3, 3] + self.config.pad_depth * tcp[:3, 2]

    @property
    def free_side(self) -> str:
        """Return the arm that is free to twist or receive the cube."""
        return "right" if self.holder == "left" else "left"

    def tcp_target(
        self, side: str, grip_local: np.ndarray, columns_local: tuple
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map a cube-frame pad point and gripper axes into a ``base_link`` TCP pose."""
        position, rotation = self.cube_pose()
        pad = position + rotation @ np.asarray(grip_local, dtype=np.float64)
        tcp_rotation = _gripper_rotation(rotation, columns_local, side)
        return pad - self.config.pad_depth * tcp_rotation[:, 2], tcp_rotation

    def _q(self, side: str) -> np.ndarray:
        state = self.connection.get_state()
        joints = (
            state.left_joint_positions
            if side == "left"
            else state.right_joint_positions
        )
        return np.asarray(joints, dtype=np.float64).reshape(7).copy()

    def _opening(self, side: str) -> float:
        """Return the measured gripper opening, ``1`` fully open."""
        state = self.connection.get_state()
        values = (
            state.left_gripper_position
            if side == "left"
            else state.right_gripper_position
        )
        return float(np.asarray(values, dtype=np.float64).reshape(-1)[0])

    def _waist_qpos(self) -> np.ndarray:
        return np.asarray(self.connection.get_state().waist_positions, dtype=np.float64)

    def _seeds(self, side: str, seed: np.ndarray, restarts: int) -> list[np.ndarray]:
        low = R2_LEFT_ARM_LIMITS_LOW if side == "left" else R2_RIGHT_ARM_LIMITS_LOW
        high = R2_LEFT_ARM_LIMITS_HIGH if side == "left" else R2_RIGHT_ARM_LIMITS_HIGH
        ready = R2_LEFT_READY_QPOS if side == "left" else R2_RIGHT_READY_QPOS
        seeds = [seed, np.asarray(ready, dtype=np.float64)]
        rng = np.random.default_rng(0)
        seeds.extend(rng.uniform(low, high) for _ in range(restarts))
        return seeds

    def _solve(
        self,
        side: str,
        position: np.ndarray,
        rotation: np.ndarray,
        seed: np.ndarray,
        *,
        restarts: int = 0,
        max_delta: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Solve joints that put the TCP on ``position``/``rotation`` nearest ``seed``."""
        target = np.eye(4, dtype=np.float64)
        target[:3, :3] = rotation
        target[:3, 3] = np.asarray(position, dtype=np.float64)
        seed = np.asarray(seed, dtype=np.float64).reshape(7)
        if self._ik is not None:
            return self._ik(side, target, seed)
        adapter = R2KinematicsAdapter(side, waist_qpos=self._waist_qpos())
        limit = self.config.max_joint_delta if max_delta is None else max_delta
        low = np.asarray(
            R2_LEFT_ARM_LIMITS_LOW if side == "left" else R2_RIGHT_ARM_LIMITS_LOW,
            dtype=np.float64,
        )
        high = np.asarray(
            R2_LEFT_ARM_LIMITS_HIGH if side == "left" else R2_RIGHT_ARM_LIMITS_HIGH,
            dtype=np.float64,
        )
        best: Optional[tuple[float, np.ndarray]] = None
        for cand_idx, candidate in enumerate(self._seeds(side, seed, restarts)):
            solved = self._solve_segments(adapter, target, candidate)
            if solved is None:
                continue
            # Reject overhead shoulder-flipped branches (|J2| > 1.75 rad) that
            # swing the elbow over the head / shoulder during park transitions.
            if abs(float(solved[1])) > 1.75:
                continue
            travel = float(np.max(np.abs(solved - seed)))
            if travel > limit:
                continue
            # Penalize high-pitch / tucked-shoulder branches (J1 < -2.25 or
            # small |J2| at high pitch) that push arm_5_link toward head_link,
            # and prefer solutions with healthy joint-limit clearance when
            # multi-start search is active.
            head_penalty = 0.0
            if solved[0] < -2.25:
                head_penalty += 2.0 * (-2.25 - float(solved[0]))
            if solved[0] < -1.80 and abs(float(solved[1])) < 0.20:
                head_penalty += 2.5 * (0.20 - abs(float(solved[1])))
            limit_penalty = 0.0
            if restarts > 0:
                margin = float(np.min(np.minimum(solved - low, high - solved)))
                if margin < 0.10:
                    limit_penalty = 5.0 * (0.10 - margin)
            score = float(np.linalg.norm(solved - seed)) + head_penalty + limit_penalty
            if best is None or score < best[0]:
                best = (score, solved)
            # Fast early exit: if the current-joint seed (cand_idx == 0) already
            # converged nearby with zero head/limit penalty, skip 64 random restarts.
            if (
                restarts > 0
                and cand_idx == 0
                and travel < 0.25
                and head_penalty == 0.0
                and limit_penalty == 0.0
            ):
                return solved
            if restarts > 0 and cand_idx >= 8 and best is not None and best[0] < 0.35:
                break
        return None if best is None else best[1]

    def _solve_segments(
        self, adapter: R2KinematicsAdapter, target: np.ndarray, candidate: np.ndarray
    ) -> Optional[np.ndarray]:
        """Walk segmented DLS IK until the TCP reaches ``target`` within tolerance."""
        joints = np.asarray(candidate, dtype=np.float64).reshape(7)
        for _ in range(_IK_SEGMENTS):
            result = adapter.solve(target, joints)
            if not result.success:
                return None
            joints = np.asarray(result.q_target, dtype=np.float64).reshape(7)
            reached = adapter.fk(joints)
            position_error = float(np.linalg.norm(reached[:3, 3] - target[:3, 3]))
            rotation_error = float(
                Rotation.from_matrix(reached[:3, :3] @ target[:3, :3].T).magnitude()
            )
            if (
                position_error <= self.config.ik_position_tolerance
                and rotation_error <= self.config.ik_rotation_tolerance
            ):
                return joints
        return None

    def _require(self, solved: Optional[np.ndarray], what: str) -> np.ndarray:
        if solved is None:
            raise R2CubeFault(
                f"No IK solution within tolerance for {what}; the arm stays put "
                "and the cube state is unchanged."
            )
        return solved

    # ------------------------------------------------------------------
    # Motion helpers
    # ------------------------------------------------------------------

    def _recover_and_hold_on_fault(self, trigger: str) -> None:
        """Hold arms at measured posture, clear transient faults, and preserve holder grip."""
        if hasattr(self.connection, "hold"):
            with contextlib.suppress(Exception):
                self.connection.hold()
        if not self.config.auto_recover_faults:
            return
        if not (
            hasattr(self.connection, "recover")
            or hasattr(self.connection, "clear_errors")
        ):
            return
        with contextlib.suppress(Exception):
            diag = self.connection.diagnose()
            level_name = getattr(diag.level, "name", str(diag.level))
            if not diag.healthy and level_name != "UNRECOVERABLE_FAULT":
                if hasattr(self.connection, "recover"):
                    diag = self.connection.recover(trigger=trigger)
                elif self.connection.clear_errors():
                    diag = self.connection.diagnose()
                self.stats.retries += 1
                self._holder_grip_asserted.clear()
                self._pose_fresh_after_recenter = False
                if diag.healthy and self.holder in self._active_hold_cmd:
                    self.connection.move_body_smooth(
                        duration=0.25,
                        **{
                            f"{self.holder}_gripper": self.active_hold_command(
                                self.holder
                            )
                        },
                    )
                    self._holder_grip_asserted.add(self.holder)

    def _check_health(self) -> None:
        health = self.connection.diagnose()
        if health.healthy:
            return
        level_name = getattr(health.level, "name", str(health.level))
        if (
            self.config.auto_recover_faults
            and level_name != "UNRECOVERABLE_FAULT"
            and (
                hasattr(self.connection, "recover")
                or hasattr(self.connection, "clear_errors")
            )
        ):
            _LOGGER.warning(
                "R2CubeReal pre-primitive fault detected (%s: %s); attempting automatic recovery...",
                level_name,
                health.error_message,
            )
            with contextlib.suppress(Exception):
                if hasattr(self.connection, "recover"):
                    health = self.connection.recover(trigger="cube_health_check")
                elif self.connection.clear_errors():
                    health = self.connection.diagnose()
            if health.healthy:
                self.stats.retries += 1
                self._holder_grip_asserted.clear()
                self._pose_fresh_after_recenter = False
                if self.holder in self._active_hold_cmd:
                    with contextlib.suppress(Exception):
                        self.ensure_holder_grip(verify=False, force=True)
                return
            level_name = getattr(health.level, "name", str(health.level))
        raise R2CubeFault(f"R2 reports {level_name}: {health.error_message}")

    def _move(
        self,
        side: str,
        joints: np.ndarray,
        *,
        gripper: Optional[float] = None,
        duration: Optional[float] = None,
        velocity: Optional[float] = None,
    ) -> None:
        """Command one arm, optionally with its gripper, and wait for completion."""
        command: dict[str, Any] = {
            f"{side}_arm": np.asarray(joints, dtype=np.float64),
        }
        if gripper is not None:
            command[f"{side}_gripper"] = float(gripper)
        try:
            ok = self.connection.move_body_smooth(
                duration=duration,
                max_velocity=self._scaled_vel(velocity),
                **command,
            )
        except RuntimeError as exc:
            self.stats.control_steps += 1
            self._recover_and_hold_on_fault(f"{side}_move_exception")
            raise R2CubeFault(
                f"The {side} arm move aborted on hardware fault ({exc}); "
                "the robot recovered and is holding at its measured pose with cube state unchanged."
            ) from exc
        self.stats.control_steps += 1
        if not ok:
            self._recover_and_hold_on_fault(f"{side}_move_fault")
            raise R2CubeFault(
                f"The {side} arm move did not complete; the robot is holding at "
                "its measured pose and the cube state is unchanged."
            )

    def active_hold_command(self, side: Optional[str] = None) -> float:
        """Return the active clamping gripper command for ``side`` (default: current holder)."""
        key = self.holder if side is None else side
        return float(self._active_hold_cmd.get(key, self.config.hold_opening))

    def _wait_gripper_settle(
        self,
        side: str,
        *,
        timeout_s: float = 0.45,
        vel_tol: float = 0.003,
    ) -> float:
        """Poll ``side``'s gripper opening until stationary or ``timeout_s`` elapses."""
        poll_dt = min(0.03, max(0.001, self.config.settle_s * 0.2))
        deadline = time.monotonic() + max(poll_dt * 2.0, float(timeout_s))
        prev = self._opening(side)
        stable = 0
        while time.monotonic() < deadline:
            time.sleep(poll_dt)
            curr = self._opening(side)
            if abs(curr - prev) <= vel_tol:
                stable += 1
                if stable >= 2:
                    return curr
            else:
                stable = 0
            prev = curr
        return prev

    def _close_on_cube(self, side: str) -> float:
        """Close ``side``'s gripper continuously to ``hold_opening`` (default 0.0).

        ``1.0`` is fully open and ``0.0`` commands full closure (ServoJ
        ``closure=1.0``) under R2's built-in current limit (``0.5``), so the
        parallel pads close until firmly clamping the cube and do not release
        on contact.
        """
        commanded = float(self.config.hold_opening)
        before = self._opening(side)
        if commanded > before + 1e-3:
            raise R2CubeFault(
                f"The {side} gripper is already at opening {before:.2f}, so "
                f"commanding {commanded:.2f} would open it instead of gripping."
            )
        self._move(
            side,
            self._q(side),
            gripper=commanded,
            duration=self._scaled_dur(0.35, floor=0.20),
        )
        after = self._wait_gripper_settle(
            side, timeout_s=min(0.45, max(0.01, self.config.settle_s * 2.5))
        )
        self._active_hold_cmd[side] = commanded
        self._holder_grip_asserted.add(side)
        self.stats.last_grip_opening = after
        if (
            self.config.verify_grip
            and after - commanded < self.config.contact_tolerance
        ):
            raise R2CubeFault(
                f"The {side} gripper closed to {after:.3f} (commanded "
                f"{commanded:.2f}) without meeting the cube. Either the cube is "
                "not between the pads, or the gripper closed empty."
            )
        return after

    def ensure_holder_grip(self, *, verify: bool = False, force: bool = False) -> float:
        """Re-assert ``hold_opening`` (default 0.0) on the holding gripper.

        Skips redundant pauses when the holding gripper was already commanded to
        ``hold_opening`` in this session with no intervening fault recovery,
        unless ``force=True`` or ``verify=True``.
        """
        side = self.holder
        commanded = float(self.config.hold_opening)
        if (
            not force
            and not verify
            and side in self._holder_grip_asserted
            and abs(self._active_hold_cmd.get(side, -1.0) - commanded) < 1e-6
        ):
            after = self._opening(side)
            self.stats.last_grip_opening = after
            return after
        self._move(
            side,
            self._q(side),
            gripper=commanded,
            duration=self._scaled_dur(0.30, floor=0.20),
        )
        after = self._wait_gripper_settle(
            side, timeout_s=min(0.35, max(0.01, self.config.settle_s * 2.0))
        )
        self._active_hold_cmd[side] = commanded
        self._holder_grip_asserted.add(side)
        self.stats.last_grip_opening = after
        if (
            verify
            and self.config.verify_grip
            and after - commanded < self.config.contact_tolerance
        ):
            raise R2CubeFault(
                f"The holding {side} gripper closed to {after:.3f} (commanded "
                f"{commanded:.2f}) without meeting the cube."
            )
        return after

    def sync_free_park_from_fk(self) -> str:
        """Infer ``free_park`` ('top' or 'side') from the free arm's live FK position."""
        free = self.free_side
        cur_p = self._current_tcp(free)[:3, 3]
        top_p = self._park_pose(free, "top")[0]
        side_p = self._park_pose(free, "side")[0]
        self.free_park = (
            "side"
            if float(np.linalg.norm(cur_p - side_p))
            < float(np.linalg.norm(cur_p - top_p))
            else "top"
        )
        return self.free_park

    def normalize_holding_posture(
        self,
        *,
        max_rot_deg: float = 15.0,
        max_pos_m: float = 0.045,
    ) -> bool:
        """Return a mid-reorient holding arm smoothly to its upright horizontal hold.

        When a previous run was interrupted mid-reorient while ``holder`` stayed
        clamped on the cube, ``--already-holding`` starts from that tilted/overhead
        posture. Retracting the open free arm outboard first and rotating ``holder``
        back to its nominal upright body grasp restores the canonical start state
        without releasing the cube.
        """
        if self._ik is not None:
            return False
        side = self.holder
        free = self.free_side
        columns = _RIGHT_BODY_GRIPPER if side == "right" else _LEFT_BODY_GRIPPER
        nom_rot = _gripper_rotation(self._nominal_frame, columns, side)
        nom_pad = self.nominal_position + self._nominal_frame @ self._body_grasp(side)
        nom_pos = nom_pad - self.config.pad_depth * nom_rot[:, 2]

        tcp_now = self._current_tcp(side)
        pos_err = float(np.linalg.norm(tcp_now[:3, 3] - nom_pos))
        rot_err_deg = math.degrees(
            float(Rotation.from_matrix(tcp_now[:3, :3] @ nom_rot.T).magnitude())
        )
        if rot_err_deg <= max_rot_deg and pos_err <= max_pos_m:
            return False

        _LOGGER.warning(
            "Holding arm %s is %.1f deg / %.1f mm off upright hold; "
            "clearing %s arm outboard and returning %s smoothly while keeping grip...",
            side,
            rot_err_deg,
            pos_err * 1000.0,
            free,
            side,
        )
        self._check_health()
        self.ensure_holder_grip(verify=False)
        # 1) Retract the open free arm wide outboard so both hands stay > 15 cm apart
        self._move(free, self._q(free), gripper=self.config.open_opening, duration=0.35)
        self._place_free(
            free, "side_hover", self.config.open_opening, self.config.park_max_delta
        )
        # 2) Solve elbow-outboard nominal upright hold for the holding arm and return smoothly
        goal_q = self._require(
            self._solve(
                side,
                nom_pos,
                nom_rot,
                _START_CLEAR_Q[side],
                restarts=self.config.ik_restarts,
                max_delta=math.inf,
            ),
            f"{side} upright hold recovery",
        )
        self._move(
            side,
            goal_q,
            gripper=self.active_hold_command(side),
            duration=2.5,
            velocity=min(0.25, self.config.twist_velocity),
        )
        self._wait_arm_reached(side, goal_q, tol_rad=0.06, timeout_s=2.5)
        # 3) Park free arm cleanly overhead at top park
        self._place_free(
            free, "clear", self.config.open_opening, self.config.park_max_delta
        )
        self._place_free(
            free, "top", self.config.open_opening, self.config.park_max_delta
        )
        self.free_park = "top"
        self.cube_position = self.nominal_position.copy()
        self.cube_rotation = self._nominal_frame.copy()
        time.sleep(self.config.settle_s)
        return True

    # ------------------------------------------------------------------
    # Free-space park poses (always anchored to upright nominal workspace!)
    # ------------------------------------------------------------------

    def _park_pose(self, side: str, which: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a verified free-space park TCP pose anchored to ``nominal_position``."""
        y_sign = -1.0 if side == "right" else 1.0
        position = self.nominal_position
        rotation = self._nominal_frame
        if which == "top":
            offset = np.array(
                [
                    -self.config.start_back_off,
                    0.0,
                    _LAYER_GRASP_OFFSET + self.config.park_hover,
                ]
            )
            columns = _RIGHT_U_GRIPPER if side == "right" else _LEFT_U_GRIPPER
        elif which == "clear":
            outboard = _LAYER_GRASP_OFFSET + self.config.park_clear_clearance
            height = _LAYER_GRASP_OFFSET + self.config.park_hover
            offset = np.array([0.0, y_sign * outboard, height])
            columns = _RIGHT_U_GRIPPER if side == "right" else _LEFT_U_GRIPPER
        elif which in ("side", "side_hover"):
            outboard = _LAYER_GRASP_OFFSET + self.config.park_side_clearance
            height = (
                self.config.park_hover
                if which == "side_hover"
                else self.config.park_side_lift
            )
            offset = np.array([0.0, y_sign * outboard, height])
            columns = _RIGHT_BODY_GRIPPER if side == "right" else _LEFT_BODY_GRIPPER
        else:
            raise ValueError(f"Unknown park pose {which!r}.")
        park_rotation = _gripper_rotation(rotation, columns, side)
        pad = position + rotation @ offset
        return pad - self.config.pad_depth * park_rotation[:, 2], park_rotation

    def _place_free(self, side: str, which: str, grip: float, limit: float) -> None:
        """Solve one free-space park pose for ``side`` and command it."""
        position, rotation = self._park_pose(side, which)
        joints = self._require(
            self._solve(
                side,
                position,
                rotation,
                self._q(side),
                restarts=max(16, self.config.ik_restarts // 2),
                max_delta=limit,
            ),
            f"{side} {which} park",
        )
        self._move(
            side,
            joints,
            gripper=grip,
            duration=self._scaled_dur(0.55, floor=0.36),
        )

    def _move_free_to_park(self, target_park: str, grip: float) -> None:
        """Transition the free hand cleanly between ``top`` and ``side`` parks."""
        side = self.free_side
        limit = self.config.park_max_delta
        if self.free_park == target_park and self._ik is None:
            cur_p = self._current_tcp(side)[:3, 3]
            tgt_p = self._park_pose(side, target_park)[0]
            if float(np.linalg.norm(cur_p - tgt_p)) < 0.020:
                if abs(self._opening(side) - float(grip)) > 0.08:
                    self._move(
                        side,
                        self._q(side),
                        gripper=grip,
                        duration=self._scaled_dur(0.25, floor=0.18),
                    )
                return
        if self.free_park != target_park:
            self._place_free(side, "clear", grip, limit)
        if target_park == "side":
            self._place_free(side, "side_hover", grip, limit)
        self._place_free(side, target_park, grip, limit)
        self.free_park = target_park

    def _relative_grasp(
        self, side: str, offset: Sequence[float] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP pose for a cube-frame body grasp offset with clamped tilt."""
        columns = _RIGHT_BODY_GRIPPER if side == "right" else _LEFT_BODY_GRIPPER
        position, rotation = self.cube_pose()
        clamped = self._clamped_cube_rotation(rotation)
        tcp_rotation = _gripper_rotation(clamped, columns, side)
        pad = position + clamped @ np.asarray(offset, dtype=np.float64)
        return pad - self.config.pad_depth * tcp_rotation[:, 2], tcp_rotation

    # ------------------------------------------------------------------
    # Tilt compensation helper (mirrors MuJoCo _clamped_tilt_correction)
    # ------------------------------------------------------------------

    def _clamped_cube_rotation(
        self,
        rotation: Optional[np.ndarray] = None,
        max_deg: Optional[float] = None,
    ) -> np.ndarray:
        """Clamp ``rotation``'s deviation from ``_nominal_frame`` for IK safety."""
        rot = self.cube_rotation if rotation is None else rotation
        limit_deg = (
            self.config.max_twist_tilt_deg if max_deg is None else float(max_deg)
        )
        rel = self._nominal_frame.T @ rot
        slip_rv = Rotation.from_matrix(rel).as_rotvec()
        slip_mag = float(np.linalg.norm(slip_rv))
        max_rad = math.radians(limit_deg)
        if slip_mag > max_rad and slip_mag > 1e-8:
            slip_rv = slip_rv * (max_rad / slip_mag)
        return self._nominal_frame @ Rotation.from_rotvec(slip_rv).as_matrix()

    def _clamped_tilt_correction(
        self, target_rot: np.ndarray, actual_rot: np.ndarray
    ) -> np.ndarray:
        """Compute ``target_rot @ actual_rot.T`` with residual slip clamped for IK safety."""
        clamped_actual = self._clamped_cube_rotation(
            actual_rot, max_deg=self.config.tilt_correction_max_deg
        )
        return target_rot @ clamped_actual.T

    # ------------------------------------------------------------------
    # Layer twists (twist_top / twist_side)
    # ------------------------------------------------------------------

    def _arc_pose(
        self,
        side: str,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_columns: tuple,
        angle_deg: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the TCP pose for a pad point turned ``angle_deg`` about ``axis_local``."""
        position, raw_rotation = self.cube_pose()
        rotation = self._clamped_cube_rotation(raw_rotation)
        pad = position + rotation @ np.asarray(grasp_local, dtype=np.float64)
        axis = rotation @ np.asarray(axis_local, dtype=np.float64)
        spin = Rotation.from_rotvec(math.radians(angle_deg) * axis).as_matrix()
        tcp_rotation = spin @ _gripper_rotation(rotation, base_columns, side)
        return pad - self.config.pad_depth * tcp_rotation[:, 2], tcp_rotation

    def _verified_twist_start(
        self,
        side: str,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_columns: tuple,
        start_deg: float,
        end_deg: float,
        *,
        hover_distance: float = 0.0,
    ) -> np.ndarray:
        """Return a start IK configuration whose branch tracks hover, grasp, and arc."""
        current = self._q(side)
        seeds = self._seeds(side, current, self.config.ik_restarts)
        valid: list[np.ndarray] = []
        position0, rotation0 = self._arc_pose(
            side, grasp_local, axis_local, base_columns, start_deg
        )
        axis = self._clamped_cube_rotation() @ np.asarray(axis_local, dtype=np.float64)
        hover_position = position0 + axis * hover_distance
        for seed in seeds:
            start = self._solve(
                side, position0, rotation0, seed, restarts=0, max_delta=math.inf
            )
            if start is None:
                continue
            arc_seed = start
            if hover_distance > 0.0:
                hover_q = self._solve(
                    side, hover_position, rotation0, start, restarts=0
                )
                if hover_q is None:
                    continue
                grasp_q = self._solve(side, position0, rotation0, hover_q, restarts=0)
                if grasp_q is None:
                    continue
                arc_seed = grasp_q
            if self._arc_solvable(
                side,
                grasp_local,
                axis_local,
                base_columns,
                start_deg,
                end_deg,
                arc_seed,
            ):
                valid.append(start)
            if len(valid) >= 4 or (
                valid and float(np.linalg.norm(start - current)) < 0.15
            ):
                break
        if not valid:
            raise R2CubeFault(
                f"The {side} arm has no IK branch that tracks the whole "
                f"{start_deg:.0f}..{end_deg:.0f} deg twist arc."
            )
        return min(valid, key=lambda q: float(np.linalg.norm(q - current)))

    def _select_verified_twist_start(
        self,
        side: str,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_columns: tuple,
        start_candidates: Sequence[float],
        quarter_turns: int,
        hover_distance: float,
    ) -> tuple[float, float, np.ndarray]:
        """Try 90-deg-symmetric start angles in priority order and return the first solvable branch."""
        tried: list[str] = []
        for s_deg in start_candidates:
            start_deg = float(s_deg)
            end_deg = start_deg + 90.0 * quarter_turns
            tried.append(f"{start_deg:.0f}..{end_deg:.0f}")
            try:
                start_joints = self._verified_twist_start(
                    side,
                    grasp_local,
                    axis_local,
                    base_columns,
                    start_deg,
                    end_deg,
                    hover_distance=hover_distance,
                )
                _LOGGER.info(
                    "Selected %s twist arc %.0f..%.0f deg (J7=%.2f rad)",
                    side,
                    start_deg,
                    end_deg,
                    float(start_joints[6]),
                )
                return start_deg, end_deg, start_joints
            except R2CubeFault:
                continue
        raise R2CubeFault(
            f"The {side} arm has no IK branch that tracks any symmetric twist arc "
            f"(tried {', '.join(tried)} deg)."
        )

    def _arc_solvable(
        self,
        side: str,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_columns: tuple,
        start_deg: float,
        end_deg: float,
        start: np.ndarray,
    ) -> bool:
        """Return whether one IK branch follows the twist arc end to end."""
        steps = max(6, int(round(abs(end_deg - start_deg) / 5.0)))
        joints = start
        for index in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * index / steps))
            angle = start_deg + (end_deg - start_deg) * alpha
            position, rotation = self._arc_pose(
                side, grasp_local, axis_local, base_columns, angle
            )
            solved = self._solve(
                side, position, rotation, joints, restarts=0, max_delta=0.20
            )
            if solved is None:
                return False
            joints = solved
        return True

    def _execute_layer_twist(
        self,
        *,
        twister: str,
        face: str,
        grasp_local: np.ndarray,
        axis_local: np.ndarray,
        base_columns: tuple,
        start_candidates: Sequence[float],
        quarter_turns: int,
        park_kind: str,
    ) -> None:
        """Sense cube pose, approach the layer, turn 90/180 deg, release, and recenter."""
        self._check_health()
        self.ensure_holder_grip(verify=False)
        self._move_free_to_park(park_kind, grip=self.config.open_opening)

        repeat = abs(int(quarter_turns))
        step_turn = 1 if quarter_turns > 0 else -1

        # Reuse the freshly sensed pose from the preceding recenter when the holder
        # did not move; otherwise refresh 6D pose from FoundationPose (with FK fallback).
        if (
            self._pose_fresh_after_recenter
            and self.config.reuse_recenter_pose
            and self._ik is None
        ):
            raw_rotation = self.cube_rotation.copy()
        else:
            try:
                _, raw_rotation = self.sense_cube_pose("twist_pregrasp")
            except R2CubeFault as exc:
                _LOGGER.warning(
                    "Vision occluded at twist_pregrasp (%s); falling back to %s encoder-FK center.",
                    exc,
                    self.holder,
                )
                self.rebase_to_holder()
                raw_rotation = self.cube_rotation.copy()
        self._pose_fresh_after_recenter = False

        rotation = self._clamped_cube_rotation(raw_rotation)
        axis = rotation @ axis_local
        hover_distance = self.config.approach_hover
        if park_kind == "side":
            hover_distance *= 0.68

        start_deg, end_deg, start_joints = self._select_verified_twist_start(
            twister,
            grasp_local,
            axis_local,
            base_columns,
            start_candidates,
            step_turn,
            hover_distance,
        )
        grasp_position, grasp_rotation = self._arc_pose(
            twister, grasp_local, axis_local, base_columns, start_deg
        )
        hover_position = grasp_position + axis * hover_distance
        hover_joints = self._require(
            self._solve(
                twister, hover_position, grasp_rotation, start_joints, restarts=0
            ),
            f"{twister} twist hover",
        )
        grasp_joints = self._require(
            self._solve(
                twister, grasp_position, grasp_rotation, hover_joints, restarts=0
            ),
            f"{twister} twist grasp",
        )
        steps = max(6, int(round(90.0 / 5.0)))
        twist_plan: list[np.ndarray] = []
        plan_q = grasp_joints
        for index in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * index / steps))
            angle = start_deg + (end_deg - start_deg) * alpha
            target_position, target_rotation = self._arc_pose(
                twister, grasp_local, axis_local, base_columns, angle
            )
            plan_q = self._require(
                self._solve(
                    twister,
                    target_position,
                    target_rotation,
                    plan_q,
                    restarts=0,
                    max_delta=0.20,
                ),
                f"{twister} twist arc at {angle:.1f} deg",
            )
            twist_plan.append(plan_q)

        # Pre-compute straight-out retraction along the known twist axis (no redundant vision call)
        retract_position, retract_rotation = self._arc_pose(
            twister, grasp_local, axis_local, base_columns, end_deg
        )
        retract_joints = self._solve(
            twister,
            retract_position + axis * hover_distance,
            retract_rotation,
            twist_plan[-1],
            restarts=0,
        )

        # Commit exact Singmaster direction: step_turn=-1 -> CW (face), +1 -> CCW (face')
        move_tok = face if step_turn < 0 else f"{face}'"

        for turn_idx in range(repeat):
            self._move(
                twister,
                hover_joints,
                gripper=self.config.open_opening,
                duration=self._scaled_dur(0.50, floor=0.36),
            )
            self._move(
                twister,
                grasp_joints,
                duration=self._scaled_dur(0.36, floor=0.25),
            )
            self._close_on_cube(twister)
            self._execute_joint_plan(
                twister, twist_plan, velocity=self.config.twist_velocity
            )
            if self.config.settle_s > 0.0:
                time.sleep(min(0.12, self.config.settle_s))

            self._holder_grip_asserted.discard(twister)
            self._move(
                twister,
                twist_plan[-1],
                gripper=self.config.open_opening,
                duration=self._scaled_dur(0.25, floor=0.18),
            )
            self.cube.apply_move(move_tok)
            self.stats.twists_executed += 1

            if retract_joints is not None:
                self._move(
                    twister,
                    retract_joints,
                    duration=self._scaled_dur(0.36, floor=0.25),
                )

        self._move_free_to_park(park_kind, grip=self.config.open_opening)
        self._recenter_cube_to_nominal_hold()

    def twist_top(self, quarter_turns: int) -> None:
        """Twist the world-top layer (``+z``) with whichever arm is free."""
        if quarter_turns == 0:
            return
        if quarter_turns not in (-2, -1, 1, 2):
            raise ValueError(
                f"quarter_turns must be -1, 1, or ±2, got {quarter_turns}."
            )

        self._enter(f"twist_top {quarter_turns:+d}")
        step_turn = 1 if quarter_turns > 0 else -1
        twister = self.free_side
        columns = _RIGHT_U_GRIPPER if twister == "right" else _LEFT_U_GRIPPER
        # R2's 7th wrist joint is symmetric in [-1.45, +1.45] rad, so CW vs CCW
        # top twists prefer opposite 90-deg-symmetric start angles (90->0 vs 0->90).
        if twister == "right":
            start_candidates = (
                (0.0, 180.0, 90.0, -90.0)
                if step_turn > 0
                else (90.0, -90.0, 0.0, 180.0)
            )
        else:
            start_candidates = (
                (-90.0, 90.0, 0.0, 180.0)
                if step_turn > 0
                else (0.0, 180.0, -90.0, 90.0)
            )
        if self.free_park == "side":
            self._move_free_to_park("top", grip=self.config.open_opening)
        self._execute_layer_twist(
            twister=twister,
            face="U",
            grasp_local=np.array([0.0, 0.0, _LAYER_GRASP_OFFSET]),
            axis_local=np.array([0.0, 0.0, 1.0]),
            base_columns=columns,
            start_candidates=start_candidates,
            quarter_turns=quarter_turns,
            park_kind="top",
        )
        self.stats.top_twists_executed += abs(quarter_turns)

    def twist_side(self, quarter_turns: int) -> None:
        """Twist the outer side layer owned by the free arm (``R`` or ``L``)."""
        if quarter_turns == 0:
            return
        if quarter_turns not in (-2, -1, 1, 2):
            raise ValueError(
                f"quarter_turns must be -1, 1, or ±2, got {quarter_turns}."
            )

        self._enter(f"twist_side {quarter_turns:+d}")
        step_turn = 1 if quarter_turns > 0 else -1
        twister = self.free_side
        if twister == "right":
            face = "R"
            grasp_local = np.array([0.0, -_LAYER_GRASP_OFFSET, 0.0])
            axis_local = np.array([0.0, -1.0, 0.0])
            columns = _RIGHT_BODY_GRIPPER
            start_candidates = (
                (-90.0, 90.0, 0.0, 180.0)
                if step_turn > 0
                else (0.0, 180.0, 90.0, -90.0)
            )
        else:
            face = "L"
            grasp_local = np.array([0.0, _LAYER_GRASP_OFFSET, 0.0])
            axis_local = np.array([0.0, 1.0, 0.0])
            columns = _LEFT_BODY_GRIPPER
            start_candidates = (
                (0.0, 180.0, -90.0, 90.0)
                if step_turn > 0
                else (90.0, -90.0, 0.0, 180.0)
            )
        self._execute_layer_twist(
            twister=twister,
            face=face,
            grasp_local=grasp_local,
            axis_local=axis_local,
            base_columns=columns,
            start_candidates=start_candidates,
            quarter_turns=quarter_turns,
            park_kind="side",
        )
        self.stats.side_twists_executed += abs(quarter_turns)

    # ------------------------------------------------------------------
    # Handoffs (switch_holder / reorient_handoff)
    # ------------------------------------------------------------------

    def switch_holder(self) -> None:
        """Swap the holding hand in one handoff, actively leveling visual tilt slip."""
        self._enter("switch_holder")
        self._check_health()
        self.ensure_holder_grip(verify=False)
        old = self.holder
        new = self.free_side
        self._move_free_to_park("side", grip=self.config.handoff_opening)

        # Sense tilt and actively level old holder before new holder closes
        try:
            cube_pos, cube_rot0 = self.sense_cube_pose("switch_pre")
        except R2CubeFault as exc:
            _LOGGER.warning(
                "Vision occluded at switch_pre (%s); using %s encoder-FK cube pose.",
                exc,
                old,
            )
            cube_pos = self.rebase_to_holder()
            cube_rot0 = self.cube_rotation.copy()
        rel_slip = self._nominal_frame.T @ cube_rot0
        slip_mag = float(np.linalg.norm(Rotation.from_matrix(rel_slip).as_rotvec()))
        if slip_mag > math.radians(self.config.tilt_correction_threshold_deg):
            r_corr = self._clamped_tilt_correction(self._nominal_frame, cube_rot0)
            corr_rv = Rotation.from_matrix(r_corr).as_rotvec()
            start_tcp = self._current_tcp(old)
            start_pad_rel = self._current_pad_midpoint(old) - cube_pos
            start_rot = start_tcp[:3, :3]
            level_plan = self._plan_pose_arc(
                old,
                lambda a: self._rotated_tcp(
                    cube_pos, start_pad_rel, start_rot, corr_rv * a
                ),
                steps=10,
            )
            if level_plan is not None:
                self._execute_joint_plan(
                    old, level_plan, velocity=self.config.twist_velocity
                )
                time.sleep(self.config.settle_s * 0.5)
            else:
                _LOGGER.warning(
                    "Skipping pre-switch tilt leveling for %s (IK unreachable).", old
                )

        # Fresh visual re-localization right before receiving hand closes
        try:
            self.sense_cube_pose("switch_grab")
        except R2CubeFault as exc:
            _LOGGER.warning(
                "Vision occluded at switch_grab (%s); falling back to %s encoder-FK center.",
                exc,
                old,
            )
            self.rebase_to_holder()
            self.cube_rotation = self._nominal_frame.copy()
        grasp_position, grasp_rotation = self._relative_grasp(
            new, self._body_grasp(new)
        )
        joints = self._require(
            self._solve(
                new,
                grasp_position,
                grasp_rotation,
                self._q(new),
                restarts=self.config.ik_restarts,
                max_delta=self.config.park_max_delta,
            ),
            f"{new} body grasp",
        )
        self._move(
            new,
            joints,
            gripper=self.config.handoff_opening,
            duration=self._scaled_dur(0.55, floor=0.36),
        )
        self._close_on_cube(new)

        self._active_hold_cmd.pop(old, None)
        self._holder_grip_asserted.discard(old)
        self._pose_fresh_after_recenter = False
        self._move(
            old,
            self._q(old),
            gripper=self.config.handoff_opening,
            duration=self._scaled_dur(0.25, floor=0.18),
        )
        self._place_free(
            old, "side", self.config.open_opening, self.config.park_max_delta
        )

        self.holder = new
        self.free_park = "side"
        self.stats.handoffs_executed += 1
        self._recenter_cube_to_nominal_hold()

    def _rotated_tcp(
        self,
        pivot: np.ndarray,
        start_pad_rel: np.ndarray,
        start_tcp_rot: np.ndarray,
        rotvec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        r_delta = Rotation.from_rotvec(rotvec).as_matrix()
        pad = pivot + r_delta @ start_pad_rel
        tcp_rot = r_delta @ start_tcp_rot
        return pad - self.config.pad_depth * tcp_rot[:, 2], tcp_rot

    def reorient_handoff(self, axis: str, quarter_turns: int) -> None:
        """Rotate the whole cube 90 deg and transfer hold to the other hand in 1 handoff."""
        valid = (
            self.holder == "left" and (axis, quarter_turns) in (("y", 1), ("x", 1))
        ) or (self.holder == "right" and (axis, quarter_turns) in (("y", 1), ("x", -1)))
        if not valid:
            raise ValueError(
                f"Unsupported one-handoff reorient ({axis!r}, {quarter_turns}) "
                f"for holder={self.holder!r}."
            )
        self._enter(f"reorient_handoff {axis}{quarter_turns:+d}")
        self._check_health()
        self.ensure_holder_grip(verify=False)
        old = self.holder
        new = self.free_side
        self._move_free_to_park("side", grip=self.config.handoff_opening)

        try:
            cube_pos, cube_rot0 = self.sense_cube_pose("reorient_pre")
        except R2CubeFault as exc:
            _LOGGER.warning(
                "Vision occluded at reorient_pre (%s); falling back to %s encoder-FK center.",
                exc,
                old,
            )
            cube_pos = self.rebase_to_holder()
            cube_rot0 = self._nominal_frame.copy()
        axis_world = self._nominal_frame @ _AXIS_VECTORS[axis]
        nominal_rotvec = math.radians(90.0 * quarter_turns) * axis_world
        r_target_rot = (
            Rotation.from_rotvec(nominal_rotvec).as_matrix() @ self._nominal_frame
        )
        r_corr = self._clamped_tilt_correction(r_target_rot, cube_rot0)
        corr_rotvec = Rotation.from_matrix(r_corr).as_rotvec()

        start_tcp = self._current_tcp(old)
        start_pad_rel = self._current_pad_midpoint(old) - cube_pos
        start_tcp_rot = start_tcp[:3, :3]

        reorient_plan = self._plan_pose_arc(
            old,
            lambda a: self._rotated_tcp(
                cube_pos, start_pad_rel, start_tcp_rot, corr_rotvec * a
            ),
            steps=20,
        )
        if reorient_plan is None:
            _LOGGER.warning(
                "Tilt-compensated reorient arc unreachable for %s; falling back to nominal 90-deg arc.",
                old,
            )
            corr_rotvec = nominal_rotvec
            reorient_plan = self._plan_pose_arc(
                old,
                lambda a: self._rotated_tcp(
                    cube_pos, start_pad_rel, start_tcp_rot, corr_rotvec * a
                ),
                steps=20,
            )
        if reorient_plan is None:
            raise R2CubeFault(
                f"No IK solution for {old} reorient_handoff({axis!r}, {quarter_turns:+d}) arc; "
                "the arm stays put and the cube state is unchanged."
            )
        self._execute_joint_plan(
            old, reorient_plan, velocity=self.config.twist_velocity
        )
        time.sleep(self.config.settle_s)

        # Force global FoundationPose registration after the 90-deg reorientation
        # (with rotated encoder-FK fallback if cameras are occluded by the upper arm).
        r_executed = Rotation.from_rotvec(corr_rotvec).as_matrix()
        fk_grab_pos = self._current_pad_midpoint(old) - r_executed @ start_pad_rel
        try:
            pos_grab, _rot_grab = self.sense_cube_pose("reorient_grab")
            if (
                self._ik is None
                and float(np.linalg.norm(pos_grab - fk_grab_pos)) > 0.045
            ):
                _LOGGER.warning(
                    "reorient_grab vision outlier (%.1f mm from rotated FK); using encoder-FK center.",
                    float(np.linalg.norm(pos_grab - fk_grab_pos)) * 1000.0,
                )
                pos_grab = fk_grab_pos
                self.cube_position = fk_grab_pos.copy()
        except R2CubeFault as exc:
            _LOGGER.warning(
                "Vision occluded at reorient_grab (%s); falling back to %s rotated encoder-FK center.",
                exc,
                old,
            )
            pos_grab = fk_grab_pos
            self.cube_position = fk_grab_pos.copy()
        # Receiving hand approaches the cube at its upright world-aligned body grasp
        new_columns = _RIGHT_BODY_GRIPPER if new == "right" else _LEFT_BODY_GRIPPER
        new_rotation = _gripper_rotation(self._nominal_frame, new_columns, new)
        new_position = (
            pos_grab
            + self._nominal_frame @ self._body_grasp(new)
            - self.config.pad_depth * new_rotation[:, 2]
        )
        grasp_joints = self._require(
            self._solve(
                new,
                new_position,
                new_rotation,
                self._q(new),
                restarts=self.config.ik_restarts,
                max_delta=self.config.park_max_delta,
            ),
            f"{new} reorient grasp",
        )
        self._move(
            new,
            grasp_joints,
            gripper=self.config.handoff_opening,
            duration=self._scaled_dur(0.55, floor=0.36),
        )
        self._close_on_cube(new)

        # Old holder releases, backs out along its rotated palm axis, and parks at top
        self._active_hold_cmd.pop(old, None)
        self._holder_grip_asserted.discard(old)
        self._pose_fresh_after_recenter = False
        joints_old = self._q(old)
        self._move(
            old,
            joints_old,
            gripper=self.config.handoff_opening,
            duration=self._scaled_dur(0.25, floor=0.18),
        )
        end_pos, end_rot = self._rotated_tcp(
            cube_pos, start_pad_rel, start_tcp_rot, corr_rotvec
        )
        palm_retract = -end_rot[:, 2] * 0.040
        retract_joints = self._solve(
            old,
            end_pos + palm_retract,
            end_rot,
            joints_old,
            restarts=0,
        )
        if retract_joints is not None:
            self._move(
                old,
                retract_joints,
                duration=self._scaled_dur(0.38, floor=0.25),
            )
        if axis == "y":
            self._place_free(
                old, "clear", self.config.open_opening, self.config.park_max_delta
            )
        self._place_free(
            old, "top", self.config.open_opening, self.config.park_max_delta
        )

        self.cube.rotate_whole_cube(
            tuple(int(v) for v in _AXIS_VECTORS[axis]), quarter_turns
        )
        self.holder = new
        self.free_park = "top"
        self.cube_rotation = self._nominal_frame.copy()
        if self.on_discrete_reorient is not None:
            self.on_discrete_reorient()

        self.stats.reorients_executed += 1
        self.stats.handoffs_executed += 1
        self._recenter_cube_to_nominal_hold()

    # ------------------------------------------------------------------
    # Session setup & calibration utilities
    # ------------------------------------------------------------------

    def control_period_s(self) -> float:
        """Return the period of one commanded motion step."""
        return 1.0 / self.config.control_hz

    def sweep_gripper(
        self, openings: Sequence[float], dwell_s: float = 0.8
    ) -> list[tuple[float, float]]:
        """Command each opening in turn, returning ``(commanded, measured)`` pairs."""
        side = self.holder
        readings: list[tuple[float, float]] = []
        for opening in openings:
            self._move(side, self._q(side), gripper=float(opening), duration=0.5)
            time.sleep(dwell_s)
            readings.append((float(opening), self._opening(side)))
        return readings

    def start_targets(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return the TCP pose each arm takes in the handoff start pose."""
        return {
            "right": self._park_pose("right", "top"),
            "left": self._relative_grasp("left", self._body_grasp("left")),
        }

    def pose_report(self) -> dict[str, dict[str, Any]]:
        """Return each arm's measured TCP next to its FK and the start target."""
        state = self.connection.get_state()
        targets = self.start_targets()
        report: dict[str, dict[str, Any]] = {}
        for side in ("left", "right"):
            joints = np.asarray(
                state.left_joint_positions
                if side == "left"
                else state.right_joint_positions,
                dtype=np.float64,
            ).reshape(7)
            adapter = R2KinematicsAdapter(side, waist_qpos=self._waist_qpos())
            posed = adapter.fk(joints)
            reported = np.asarray(
                state.left_tcp_pose if side == "left" else state.right_tcp_pose,
                dtype=np.float64,
            ).reshape(6)
            target_position, target_rotation = targets[side]
            report[side] = {
                "joints": joints,
                "fk_position": posed[:3, 3].copy(),
                "fk_rotation": posed[:3, :3].copy(),
                "reported_position": reported[:3].copy(),
                "start_target": target_position.copy(),
                "start_pad": (
                    target_position + self.config.pad_depth * target_rotation[:, 2]
                ),
            }
        return report

    def _wait_arm_reached(
        self,
        side: str,
        target_joints: np.ndarray,
        *,
        tol_rad: float = 0.06,
        timeout_s: float = 3.0,
    ) -> float:
        """Poll measured joints until ``side`` converges within ``tol_rad`` or timeout."""
        goal = np.asarray(target_joints, dtype=np.float64).reshape(7)
        deadline = time.monotonic() + float(timeout_s)
        err = float(np.max(np.abs(self._q(side) - goal)))
        while err > tol_rad and time.monotonic() < deadline:
            time.sleep(0.05)
            err = float(np.max(np.abs(self._q(side) - goal)))
        return err

    def move_to_start(self) -> None:
        """Move both arms to the left-hold / right-pre-grasp start pose and verify arrival."""
        self._enter("move_to_start")
        self._check_health()
        self._active_hold_cmd.clear()
        self._holder_grip_asserted.clear()
        self._pose_fresh_after_recenter = False
        targets = self.start_targets()

        for side in ("right", "left"):
            q_cur = self._q(side)
            cur_z = float(self._current_tcp(side)[2, 3])
            clear_q = _START_CLEAR_Q[side]
            # When starting from low/home posture (TCP below 0.78 m), seed IK from
            # the raised outboard pose to pick an elbow-outward branch; when already
            # in the workspace, seed directly from the current measured joints.
            seed = clear_q if cur_z < 0.78 else q_cur
            target_q = self._require(
                self._solve(
                    side,
                    *targets[side],
                    seed,
                    restarts=self.config.ik_restarts,
                    max_delta=math.inf if cur_z < 0.78 else math.pi,
                ),
                f"{side} start pose",
            )
            # Right arm always moves directly from its current posture to the overhead
            # start pose (never dipping down through _START_CLEAR_Q where it could sweep
            # near the left arm). Left arm only uses outboard clearance if hanging low
            # below the tabletop (cur_z < 0.78 m).
            waypoints: list[tuple[str, np.ndarray, float]] = []
            if (
                side == "left"
                and cur_z < 0.78
                and float(np.max(np.abs(clear_q - q_cur))) > 0.15
            ):
                waypoints.append(
                    (
                        "outboard clearance",
                        clear_q,
                        max(2.0, self.config.start_duration * 0.6),
                    )
                )
            waypoints.append(("start", target_q, self.config.start_duration))

            for label, joints, dur in waypoints:
                ok = self.connection.move_body_smooth(
                    duration=dur,
                    max_velocity=self.config.start_velocity,
                    **{
                        f"{side}_arm": joints,
                        f"{side}_gripper": self.config.open_opening,
                    },
                )
                self.stats.control_steps += 1
                err = self._wait_arm_reached(side, joints, tol_rad=0.06, timeout_s=3.0)
                if not ok or err > 0.08:
                    diag = self.connection.diagnose()
                    raise R2CubeFault(
                        f"The {side} arm did not physically reach the {label} pose "
                        f"(ok={ok}, max_joint_err={err:.3f} rad / "
                        f"{math.degrees(err):.1f} deg, health={diag.level.name} "
                        f"{diag.error_message}); check controller mode / self-collision "
                        "clearance and retry."
                    )
                time.sleep(self.config.settle_s)

            opening = self._opening(side)
            if opening < 0.70:
                raise R2CubeFault(
                    f"The {side} gripper did not open at the start pose "
                    f"(measured opening={opening:.2f}, expected >= 0.70)."
                )

    def grip_cube(self) -> float:
        """Close the holding gripper on a cube placed between its pads."""
        self._enter("grip_cube")
        self._check_health()
        return self._close_on_cube(self.holder)

    # ------------------------------------------------------------------
    # Four-stage autonomous visual tabletop pickup
    # ------------------------------------------------------------------

    def _table_grasp_pose(
        self, position: np.ndarray, yaw_rad: float, pad_height: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the right-hand TCP that grasps a tabletop cube from above."""
        frame = Rotation.from_euler("z", float(yaw_rad)).as_matrix()
        pad = np.asarray(position, dtype=np.float64) + np.array(
            [0.0, 0.0, float(pad_height)]
        )
        rotation = _gripper_rotation(frame, _RIGHT_U_GRIPPER, "right")
        return pad - self.config.pad_depth * rotation[:, 2], rotation

    def survey_targets(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return outboard-and-above arm poses that clear head_camera's tabletop view."""
        targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side in ("left", "right"):
            y_sign = 1.0 if side == "left" else -1.0
            columns = _LEFT_U_GRIPPER if side == "left" else _RIGHT_U_GRIPPER
            pad = self.nominal_position + np.array(
                [0.0, y_sign * self.config.survey_side_offset, self.config.survey_lift]
            )
            rotation = _gripper_rotation(np.eye(3), columns, side)
            targets[side] = (
                pad - self.config.pad_depth * rotation[:, 2],
                rotation,
            )
        return targets

    def move_to_survey(self) -> None:
        """Raise both hands clear of the table for a head-camera survey."""
        self._enter("move_to_survey")
        self._check_health()
        for side, (position, rotation) in self.survey_targets().items():
            joints = self._require(
                self._solve(
                    side,
                    position,
                    rotation,
                    self._q(side),
                    restarts=self.config.ik_restarts,
                    max_delta=self.config.park_max_delta,
                ),
                f"{side} survey pose",
            )
            self._move(side, joints, gripper=self.config.open_opening, duration=1.2)

    def _plan_pose_arc(
        self,
        side: str,
        pose_fn: Callable[[float], tuple[np.ndarray, np.ndarray]],
        steps: int,
    ) -> Optional[list[np.ndarray]]:
        """Pre-solve a cosine-scheduled posed arc without commanding motion."""
        joints = self._q(side)
        plan: list[np.ndarray] = []
        for index in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * index / steps))
            position, rotation = pose_fn(alpha)
            solved = self._solve(
                side, position, rotation, joints, restarts=0, max_delta=0.20
            )
            if solved is None:
                return None
            joints = solved
            plan.append(joints)
        return plan

    def _execute_joint_plan(
        self,
        side: str,
        plan: Sequence[np.ndarray],
        velocity: Optional[float] = None,
    ) -> None:
        """Stream a pre-verified cosine-spaced joint trajectory continuously and verify arrival."""
        if not plan:
            return
        eff_vel = self._scaled_vel(
            self.config.twist_velocity if velocity is None else velocity
        )
        stream_fn = getattr(self.connection, f"move_{side}_arm_joint", None)
        if self.config.stream_arcs and callable(stream_fn) and len(plan) >= 2:
            prev = self._q(side)
            total_dist = 0.0
            for q in plan:
                q_arr = np.asarray(q, dtype=np.float64).reshape(7)
                total_dist += float(np.max(np.abs(q_arr - prev)))
                prev = q_arr
            # Cosine-spaced waypoints paced at uniform dt follow one continuous
            # raised-cosine velocity profile without intermediate stop-start braking.
            arc_dur = max(0.35, (math.pi / 2.0) * total_dist / max(eff_vel, 0.05))
            dt = arc_dur / float(len(plan))
            t0 = time.monotonic()
            has_fault_fn = getattr(self.connection, "_has_active_fault", None)
            for idx, q in enumerate(plan[:-1]):
                try:
                    stream_fn(np.asarray(q, dtype=np.float32))
                except RuntimeError as exc:
                    self.stats.control_steps += 1
                    self._recover_and_hold_on_fault(f"{side}_stream_exception")
                    raise R2CubeFault(
                        f"The {side} arm continuous arc aborted on hardware fault ({exc}); "
                        "the robot recovered and is holding at its measured pose."
                    ) from exc
                self.stats.control_steps += 1
                if callable(has_fault_fn) and has_fault_fn(check_mode=False):
                    self._recover_and_hold_on_fault(f"{side}_stream_fault")
                    raise R2CubeFault(
                        f"The {side} arm continuous arc detected a hardware fault; "
                        "the robot is holding at its measured pose."
                    )
                sleep_s = (t0 + (idx + 1) * dt) - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
            # Final waypoint uses move_body_smooth with duration >= 0.36 s so
            # R2Connection verifies physical joint arrival (err <= 0.06 rad).
            self._move(
                side,
                plan[-1],
                duration=max(dt, 0.36),
                velocity=velocity,
            )
            return

        period = 1.0 / self.config.control_hz
        last_idx = len(plan) - 1
        for idx, joints in enumerate(plan):
            step_dur = max(period, 0.36) if idx == last_idx else period
            self._move(side, joints, duration=step_dur, velocity=velocity)

    def _follow_pose_arc(
        self,
        side: str,
        pose_fn: Callable[[float], tuple[np.ndarray, np.ndarray]],
        steps: int,
        velocity: Optional[float] = None,
    ) -> None:
        """Pre-verify and walk one arm's TCP along a smooth cosine-scheduled posed arc."""
        plan = self._plan_pose_arc(side, pose_fn, steps)
        if plan is None:
            raise R2CubeFault(
                f"No IK solution within tolerance for {side} arc; "
                "the arm stays put and the cube state is unchanged."
            )
        self._execute_joint_plan(side, plan, velocity=velocity)

    def _table_lift_pose(
        self,
        grasp_pad: np.ndarray,
        lift_pad: np.ndarray,
        yaw_rad: float,
        alpha: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return right-hand TCP along the smooth yaw-leveling lift."""
        pad = (1.0 - alpha) * np.asarray(
            grasp_pad, dtype=np.float64
        ) + alpha * np.asarray(lift_pad, dtype=np.float64)
        frame = Rotation.from_euler("z", (1.0 - alpha) * float(yaw_rad)).as_matrix()
        rotation = _gripper_rotation(frame, _RIGHT_U_GRIPPER, "right")
        return pad - self.config.pad_depth * rotation[:, 2], rotation

    def pickup_from_table(self) -> dict[str, Any]:
        """Localize a tabletop cube via onboard RGB-D + FoundationPose, pick it up, and hand off."""
        if self.pose_provider is None:
            raise R2CubeFault(
                "Table pickup reads the cube pose from onboard RGB-D and no "
                "pose provider is attached; run with --pose-source foundationpose."
            )
        self._check_health()
        self.move_to_survey()

        # Stage 1: Wide-field head_camera global survey
        pos_survey, rot_survey = self.sense_cube_pose("table_survey")
        yaw_survey = math.atan2(float(rot_survey[1, 0]), float(rot_survey[0, 0]))

        # Stage 2: Move right wrist camera above cube & left arm to mid-air standby
        scan_position, scan_rotation = self._table_grasp_pose(
            pos_survey, yaw_survey, self.config.survey_height
        )
        standby_pad = self.nominal_position + np.array(
            [0.0, self.config.standby_offset_y, 0.0]
        )
        standby_rotation = _gripper_rotation(np.eye(3), _LEFT_BODY_GRIPPER, "left")
        standby_position = standby_pad - self.config.pad_depth * standby_rotation[:, 2]

        q_r_scan = self._require(
            self._solve(
                "right",
                scan_position,
                scan_rotation,
                self._q("right"),
                restarts=self.config.ik_restarts,
                max_delta=self.config.park_max_delta,
            ),
            "right table survey hover",
        )
        q_l_standby = self._require(
            self._solve(
                "left",
                standby_position,
                standby_rotation,
                self._q("left"),
                restarts=self.config.ik_restarts,
                max_delta=self.config.park_max_delta,
            ),
            "left mid-air standby",
        )
        self._move("left", q_l_standby, gripper=self.config.open_opening, duration=1.2)
        self._move("right", q_r_scan, gripper=self.config.open_opening, duration=1.2)
        time.sleep(self.config.settle_s)

        pos_table, rot_table = self.sense_cube_pose("table_closeup_verify")
        yaw_table = math.atan2(float(rot_table[1, 0]), float(rot_table[0, 0]))

        # Stage 3: Top-layer yaw-aligned grasp and smooth yaw-leveling lift
        pre_position, pre_rotation = self._table_grasp_pose(
            pos_table, yaw_table, _LAYER_GRASP_OFFSET + self.config.pre_grasp_hover
        )
        grasp_position, grasp_rotation = self._table_grasp_pose(
            pos_table, yaw_table, _LAYER_GRASP_OFFSET
        )
        q_r_pre = self._require(
            self._solve(
                "right",
                pre_position,
                pre_rotation,
                self._q("right"),
                restarts=16,
                max_delta=self.config.park_max_delta,
            ),
            "right table pre-grasp",
        )
        self._move("right", q_r_pre, gripper=self.config.open_opening, duration=0.8)
        q_r_grasp = self._require(
            self._solve("right", grasp_position, grasp_rotation, q_r_pre, restarts=0),
            "right table grasp",
        )
        self._move("right", q_r_grasp, duration=0.8)
        self._close_on_cube("right")

        grasp_pad = np.asarray(pos_table, dtype=np.float64) + np.array(
            [0.0, 0.0, _LAYER_GRASP_OFFSET]
        )
        lift_pad = self.nominal_position + np.array([0.0, 0.0, _LAYER_GRASP_OFFSET])
        self._follow_pose_arc(
            "right",
            lambda alpha: self._table_lift_pose(grasp_pad, lift_pad, yaw_table, alpha),
            self.config.pickup_lift_steps,
            velocity=self.config.twist_velocity,
        )
        time.sleep(self.config.settle_s)

        # Stage 4: 3-camera mid-air FoundationPose re-localization & left body grasp
        pos_air, _rot_air = self.sense_cube_pose("midair_handoff")
        grab_rotation = _gripper_rotation(
            self._nominal_frame, _LEFT_BODY_GRIPPER, "left"
        )
        grab_position = (
            pos_air
            + self._nominal_frame @ self._body_grasp("left")
            - self.config.pad_depth * grab_rotation[:, 2]
        )
        q_l_grab = self._require(
            self._solve(
                "left",
                grab_position,
                grab_rotation,
                self._q("left"),
                restarts=self.config.ik_restarts,
                max_delta=self.config.park_max_delta,
            ),
            "left mid-air body grasp",
        )
        self._move("left", q_l_grab, gripper=self.config.handoff_opening, duration=1.0)
        self._close_on_cube("left")

        self._move(
            "right", self._q("right"), gripper=self.config.open_opening, duration=0.4
        )
        self._place_free(
            "right", "top", self.config.open_opening, self.config.park_max_delta
        )

        self.holder = "left"
        self.free_park = "top"
        self.cube_rotation = self._nominal_frame.copy()
        self.stats.pickups_executed += 1
        self._recenter_cube_to_nominal_hold()
        pos_ready, _rot_ready = self.sense_cube_pose("pickup_complete")
        return {
            "survey_pos": [round(float(v), 5) for v in pos_survey],
            "survey_yaw_deg": round(math.degrees(yaw_survey), 3),
            "closeup_pos": [round(float(v), 5) for v in pos_table],
            "closeup_yaw_deg": round(math.degrees(yaw_table), 3),
            "midair_pos": [round(float(v), 5) for v in pos_air],
            "ready_pos": [round(float(v), 5) for v in pos_ready],
        }

    # ------------------------------------------------------------------
    # Negative-feedback visual recentering
    # ------------------------------------------------------------------

    def _recenter_cube_to_nominal_hold(self) -> None:
        """Compensate pad slip by shifting the holding hand toward ``nominal_position``."""
        try:
            position, _rotation = self.sense_cube_pose("recenter")
        except R2CubeFault as exc:
            _LOGGER.warning(
                "Vision occluded at recenter (%s); using %s encoder-FK cube center.",
                exc,
                self.holder,
            )
            position = self.rebase_to_holder()
        position = np.asarray(position, dtype=np.float64)
        error = self.nominal_position - position
        err_norm = float(np.linalg.norm(error))
        if err_norm <= self.config.recenter_threshold:
            self._pose_fresh_after_recenter = True
            return
        if err_norm > 0.065:
            _LOGGER.warning(
                "Skipping implausible recenter for %s (err=%.1f mm > 65 mm); "
                "keeping holder at current pose.",
                self.holder,
                err_norm * 1000.0,
            )
            self._pose_fresh_after_recenter = False
            return

        side = self.holder
        current = self._current_tcp(side)
        applied = np.clip(
            error, -self.config.recenter_limit, self.config.recenter_limit
        )
        seed = self._q(side)
        level_rot = _gripper_rotation(
            self._nominal_frame,
            _RIGHT_BODY_GRIPPER if side == "right" else _LEFT_BODY_GRIPPER,
            side,
        )

        # Try full correction at current orientation -> half step -> level orientation
        candidates = (
            (current[:3, 3] + applied, current[:3, :3], applied),
            (current[:3, 3] + 0.5 * applied, current[:3, :3], 0.5 * applied),
            (current[:3, 3] + applied, level_rot, applied),
        )
        joints: Optional[np.ndarray] = None
        used_applied = applied
        for tgt_pos, tgt_rot, delta_vec in candidates:
            joints = self._solve(
                side,
                tgt_pos,
                tgt_rot,
                seed,
                restarts=max(16, self.config.ik_restarts // 2),
                max_delta=self.config.park_max_delta,
            )
            if joints is not None:
                used_applied = delta_vec
                break

        if joints is None:
            if err_norm < 0.025:
                _LOGGER.warning(
                    "Skipping small recenter for %s (err=%.1f mm): IK near joint limit.",
                    side,
                    err_norm * 1000.0,
                )
                return
            self._require(None, f"{side} recenter")

        self._move(
            side,
            joints,
            gripper=self.active_hold_command(side),
            duration=self._scaled_dur(0.55, floor=0.36),
        )
        self.cube_position = position + used_applied
        self._pose_fresh_after_recenter = False
