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

"""Execute one bounded ARX5 command and verify measured settling."""

from __future__ import annotations

from math import ceil, radians
from threading import Event, Lock
from time import monotonic, sleep
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import ConfigDict, Field, FiniteFloat, validate_call
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from robots.arx5.hardware import read_state
from robots.arx5.thresholds import (
    BASELINE,
    CARTESIAN,
    CARTESIAN_FINAL,
    GRIPPER_STABLE_RAD,
)
from robots.arx5.tracking import PathTracking, TrackingConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from bimanual.core.kinematics import Kinematics
    from rlinf.robotics.parts.arms.arx5 import ARX5Arm

Position = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Quaternion = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]
MAX_PATH_WAYPOINTS = 24
Waypoints = Annotated[
    list[Position], Field(min_length=2, max_length=MAX_PATH_WAYPOINTS)
]
Joints = Annotated[list[FiniteFloat], Field(min_length=6, max_length=6)]
Matrix = Annotated[
    list[Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]],
    Field(min_length=4, max_length=4),
]

DEFAULT_MAX_ROTATION_RAD = 0.15
MAX_ROTATION_RAD = radians(20.0)
_PATH_SAMPLE_STEP_RAD = 0.02
_POSE_TOLERANCE_M = BASELINE.model_feedback_m
_TCP_COMPLETION_TOLERANCE_M = BASELINE.cartesian_m
_ROTATION_TOLERANCE_RAD = BASELINE.rotation_rad
_GRIPPER_TOLERANCE_RAD = BASELINE.gripper_endpoint_rad
_SETTLED_SPEED_RAD_S = BASELINE.stationary_rad_s
_SETTLE_WINDOW_S = 0.6
_TCP_SETTLE_WINDOW_S = 0.1
_PATH_COMMAND_INTERVAL_S = 0.05
_PATH_STREAM_INTERVAL_S = 0.04
_PATH_LOOKAHEAD_S = 0.10
_PATH_SPEED_MULTIPLIER = 2.0
_PATH_MAX_RAMP_S = 0.18
_PATH_TCP_SPEED_M_S = 0.023
_PATH_JOINT_SPEED_RAD_S = 0.23
_PATH_MAX_DURATION_S = 25.0
_INTERPOLATED_POSE_MAX_WAYPOINTS = 50
_INTERPOLATED_POSE_MAX_KNOT_STEP_M = 0.02
_FEEDBACK_INTERVAL_S = 0.05
_MAX_SAMPLE_GAP_S = 0.2
_SETTLE_TIMEOUT_S = 4.0
HOME_TOLERANCE_RAD = BASELINE.home_rad
_HOME_ENCODER_MARGIN_RAD = 0.005
_HOME_NOMINAL_SPEED_RAD_S = 0.12
HOME_MAX_SPEED_SCALE = 1.25
HOME_RPC_TIMEOUT_S = 90


def make_kinematics(arm_type: int) -> Kinematics:
    """Load the same joint model and limits as the ARX controller."""
    from bimanual.core.kinematics import Kinematics
    from bimanual.core.model import get_arm_model

    model = get_arm_model({"type": arm_type})
    return Kinematics(
        model.urdf_path,
        model.ee_link,
        [joint.urdf_name for joint in model.joints],
        verbose=False,
        doc_limits_deg=model.doc_limits_deg,
    )


def _path_phase(elapsed: float, cruise_time: float, ramp: float) -> float:
    """Map wall time to trajectory time with smooth acceleration at both ends."""
    remaining = cruise_time + ramp - elapsed
    edge = min(elapsed, remaining)
    if edge >= ramp:
        return elapsed - ramp / 2
    fraction = max(0.0, edge) / ramp
    phase = ramp * fraction**3 * (1 - fraction / 2)
    return phase if elapsed <= remaining else cruise_time - phase


def _pose_matches(
    state: dict[str, Any],
    xyz: np.ndarray,
    rotation: Rotation,
    *,
    position_tolerance_m: float = _POSE_TOLERANCE_M,
    rotation_tolerance_rad: float = _ROTATION_TOLERANCE_RAD,
) -> bool:
    measured_rotation = Rotation.from_quat(state["tcp_quaternion_xyzw"])
    return (
        np.linalg.norm(np.asarray(state["tcp_xyz_m"]) - xyz) <= position_tolerance_m
        and (rotation * measured_rotation.inv()).magnitude() <= rotation_tolerance_rad
    )


def _stationary(state: dict[str, Any]) -> bool:
    return np.max(np.abs(state["joint_velocities_rad_s"])) <= _SETTLED_SPEED_RAD_S


def validate_home_speed_scale(speed_scale: float) -> None:
    if not 0 < speed_scale <= HOME_MAX_SPEED_SCALE:
        raise ValueError(
            f"Joint home speed scale must be in (0, {HOME_MAX_SPEED_SCALE:g}]"
        )


def plan_joint_home(
    kinematics,
    start,
    home,
    *,
    speed_scale=1.0,
    home_tolerance_rad=HOME_TOLERANCE_RAD,
    table_from_base=None,
    tool_offset=None,
):
    """Validate the measured start and sample the joint-space path with FK."""
    validate_home_speed_scale(speed_scale)
    start, home = np.asarray(start, dtype=float), np.asarray(home, dtype=float)
    for name, joints, margin in (
        ("start", start, _HOME_ENCODER_MARGIN_RAD),
        ("home", home, 0),
    ):
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError(f"{name} must contain six finite joint angles")
        if np.any(joints < kinematics.q_min - margin) or np.any(
            joints > kinematics.q_max + margin
        ):
            raise ValueError(f"{name} is outside the ARX5 joint limits")

    travel = float(np.max(np.abs(home - start)))
    duration = max(2.0, travel / _HOME_NOMINAL_SPEED_RAD_S / speed_scale)
    # Leave a second for the RPC reply after settling on slow returns.
    if speed_scale < 1.0 and duration + _SETTLE_TIMEOUT_S + 1.0 > HOME_RPC_TIMEOUT_S:
        raise ValueError(
            "Joint home at this speed scale would exceed the reset RPC time budget"
        )
    count = max(11, ceil(travel / _PATH_SAMPLE_STEP_RAD) + 1)
    poses = np.asarray(
        [kinematics.fk_xyzrpy(joints) for joints in np.linspace(start, home, count)]
    )
    tcp = poses[:, :3]
    if not np.isfinite(poses).all():
        raise ValueError("Forward kinematics failed for the joint home path")
    clearance = {}
    if table_from_base is not None:
        table = np.asarray(table_from_base)
        normal, elevation = table[2, :3], table[2, 3]
        if not np.isclose(np.linalg.norm(normal), 1) or tool_offset is None:
            raise ValueError(
                "Joint home requires a calibrated table normal and TCP offset"
            )
        centers = tcp + Rotation.from_euler("xyz", poses[:, 3:]).apply(tool_offset)
        j6_height = float(np.min(tcp @ normal + elevation))
        tcp_height = float(np.min(centers @ normal + elevation))
        if j6_height < 0.05 or tcp_height < 0:
            raise ValueError("Joint home path lacks table clearance")
        clearance = {"min_j6_height_m": j6_height, "min_tcp_height_m": tcp_height}
    return {
        **clearance,
        "start_joints_rad": start.tolist(),
        "home_joints_rad": home.tolist(),
        "max_joint_travel_rad": travel,
        "duration_s": duration,
        "already_home": travel <= home_tolerance_rad,
        "tcp_path_m": tcp[np.linspace(0, count - 1, 11, dtype=int)].tolist(),
    }


class _OperatorStop(Exception):
    """Interrupt an in-flight command from the SDK owner's thread."""


class Arx5Motion:
    """Run a single-arm motion session without closing its SDK connection."""

    def __init__(
        self,
        arm: ARX5Arm,
        kinematics: Kinematics,
        *,
        early_recheck: bool = True,
        tracking: TrackingConfig | None = None,
        min_step_m: float = 0.0,
        max_rotation_rad: float = DEFAULT_MAX_ROTATION_RAD,
    ) -> None:
        if not np.isfinite(min_step_m) or min_step_m < 0:
            raise ValueError("min_step_m must be finite and nonnegative")
        self._min_step_m = min_step_m
        if not 0 < max_rotation_rad <= MAX_ROTATION_RAD:
            raise ValueError(f"max_rotation_rad must be in (0, {MAX_ROTATION_RAD}]")
        self._max_rotation_rad = max_rotation_rad
        self._arm = arm
        self._kinematics = kinematics
        self._token = uuid4().hex
        self._blocked: str | None = None
        self.cancel_event = Event()
        self._tracking = tracking
        self._last_trace: dict = {}
        self._early_recheck = early_recheck
        self._progress_lock = Lock()
        self._progress = {"phase": "idle", "motion_id": None}
        self._state = None

    def publish_feedback(self, state: dict) -> None:
        """Keep SDK feedback separate from newer joint-only stream samples."""
        with self._progress_lock:
            self._state = state

    def cached_state(self) -> dict:
        """Expose timestamped telemetry without publishing a command token."""
        with self._progress_lock:
            return {"state": self._state, **self._progress}

    def progress(self) -> dict:
        """Return a coherent copy of the current command progress."""
        with self._progress_lock:
            return dict(self._progress)

    def _publish(self, **fields) -> None:
        with self._progress_lock:
            self._progress.update(fields, updated_at_s=monotonic())

    def begin_motion(self) -> str:
        """Assign a correlation ID independent of the one-use control token."""
        motion_id = uuid4().hex
        with self._progress_lock:
            self._progress = {
                "phase": "preparing",
                "motion_id": motion_id,
                "updated_at_s": monotonic(),
            }
        return motion_id

    def last_tracking_trace(self) -> dict:
        """Return only the last finished Cartesian stream, with its motion ID."""
        with self._progress_lock:
            return self._last_trace.copy()

    def end_motion(self, status: str) -> None:
        """Finish telemetry even for rejected and interrupted commands."""
        self._publish(phase=status, remaining_s=0.0)

    def limits(self) -> dict[str, float | bool]:
        return {
            "arrival_rotation_rad": CARTESIAN.rotation_rad,
            "final_tcp_m": CARTESIAN_FINAL.final_tcp_m,
            "final_j6_m": CARTESIAN_FINAL.final_j6_m,
            "final_angle_deg": CARTESIAN_FINAL.final_angle_deg,
            "early_recheck": self._early_recheck,
            "partial_recheck": self._early_recheck,
            "min_step_m": self._min_step_m,
            "max_rotation_rad": self._max_rotation_rad,
            "joint_home_max_speed_scale": HOME_MAX_SPEED_SCALE,
            "move_path_max_waypoints": float(MAX_PATH_WAYPOINTS),
            "path_tcp_speed_m_s": _PATH_TCP_SPEED_M_S * _PATH_SPEED_MULTIPLIER,
            "path_joint_speed_rad_s": _PATH_JOINT_SPEED_RAD_S * _PATH_SPEED_MULTIPLIER,
            "operator_cancel": 1.0,
            "interpolated_move_pose": 1.0,
            "interpolated_pose_max_waypoints": float(_INTERPOLATED_POSE_MAX_WAYPOINTS),
        }

    def control_state(self) -> dict[str, Any]:
        """Return command eligibility and the current one-use command token."""
        return {
            "ready": not self._blocked,
            "token": None if self._blocked else self._token,
        }

    def acknowledge_unsettled(self, *, motion_id: str | None = None) -> dict[str, Any]:
        """Rearm a timed-out move only after observing the arm at rest."""
        if motion_id is not None and motion_id != self.progress()["motion_id"]:
            raise RuntimeError("The unsettled command has changed")
        if self._blocked != "not_reached":
            raise RuntimeError("Only a known unsettled command can be acknowledged")
        before = read_state(self._arm)
        xyz = np.asarray(before["tcp_xyz_m"])
        rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        settled, _ = self._wait_for_settle(
            lambda state: _pose_matches(state, xyz, rotation), monotonic()
        )
        if not settled:
            raise RuntimeError("ARX5 feedback did not confirm a stationary hold")
        self._blocked = None
        return self.control_state()

    def _home_plan(self, before, home, speed_scale, table_from_base, tool_offset):
        return plan_joint_home(
            self._kinematics,
            before["joint_positions_rad"],
            home,
            home_tolerance_rad=BASELINE.home_rad,
            speed_scale=speed_scale,
            table_from_base=table_from_base,
            tool_offset=tool_offset,
        )

    @validate_call(config=ConfigDict(strict=True))
    def preview_joint_home(
        self,
        *,
        token: str,
        home: Joints,
        speed_scale: FiniteFloat = 1.0,
        table_from_base: Matrix | None = None,
        tool_offset: Position | None = None,
    ) -> dict[str, Any]:
        """Check the joint-home path without sending a motor command."""
        return self._home_plan(
            self._before_command(token), home, speed_scale, table_from_base, tool_offset
        )

    @validate_call(config=ConfigDict(strict=True))
    def move_joint_home(
        self,
        *,
        token: str,
        home: Joints,
        expected_start: Joints,
        speed_scale: FiniteFloat = 1.0,
        table_from_base: Matrix | None = None,
        tool_offset: Position | None = None,
    ) -> dict[str, Any]:
        before = self._before_command(token)
        start = np.asarray(before["joint_positions_rad"])
        if np.max(np.abs(start - expected_start)) > BASELINE.home_start_rad:
            return self._report("start_changed_since_preview", False, before)
        plan = self._home_plan(before, home, speed_scale, table_from_base, tool_offset)
        if plan["already_home"]:
            return self._report("completed", False, before)
        target = np.asarray(home)
        duration = plan["duration_s"]
        return self._execute(
            lambda: self._arm.command_joint_position(target, duration),
            lambda state: (
                np.max(np.abs(np.asarray(state["joint_positions_rad"]) - target))
                <= BASELINE.home_rad
            ),
            duration_s=duration,
        )

    @validate_call(config=ConfigDict(strict=True))
    def move_delta(
        self, *, token: str, dxyz: Position, partial_recheck: bool = False
    ) -> dict[str, Any]:
        """Translate the measured TCP while preserving its orientation."""
        delta = np.asarray(dxyz)
        before = self._before_command(token)
        if np.linalg.norm(delta) < self._min_step_m - 1e-9:
            return self._report("below_minimum_translation", False, before)
        target = np.asarray(before["tcp_xyz_m"]) + delta
        return self._execute_cartesian_path(
            before,
            self._plan_interpolated_pose(before, target, None),
            delta=delta,
            partial_recheck=partial_recheck,
        )

    @validate_call(config=ConfigDict(strict=True))
    def move_path(self, *, token: str, waypoints: Waypoints) -> dict[str, Any]:
        """Stream a checked translation path while holding the initial orientation."""
        before = self._before_command(token)
        rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        rotations = Rotation.from_quat(
            np.tile(rotation.as_quat(), (len(waypoints) + 1, 1))
        )
        return self._execute_cartesian_path(
            before, self._plan_cartesian_path(before, waypoints, rotations)
        )

    @validate_call(config=ConfigDict(strict=True))
    def preview_interpolated_pose(
        self, *, token: str, xyz: Position, quaternion_xyzw: Quaternion | None = None
    ):
        """Plan the full waypoint curve without issuing a hardware command."""
        before = self._before_command(token)
        plan = self._plan_interpolated_pose(before, xyz, quaternion_xyzw)
        return {
            key: plan[key]
            for key in ("status", "waypoints", "duration_s", "failed_segment", "error")
            if key in plan
        }

    @validate_call(config=ConfigDict(strict=True))
    def move_interpolated_pose(
        self,
        *,
        token: str,
        xyz: Position,
        quaternion_xyzw: Quaternion | None = None,
        tool_offset: Position | None = None,
        partial_recheck: bool = False,
    ) -> dict[str, Any]:
        """Stream a checked pose or try the tool-center midpoint after IK rejection."""
        before = self._before_command(token)
        plan = self._plan_interpolated_pose(before, xyz, quaternion_xyzw)
        if plan["status"] != "ik_rejected" or tool_offset is None:
            return self._execute_cartesian_path(
                before, plan, partial_recheck=partial_recheck
            )

        offset = np.asarray(tool_offset)
        start = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        goal = start if quaternion_xyzw is None else Rotation.from_quat(quaternion_xyzw)
        middle = Rotation.from_rotvec((goal * start.inv()).as_rotvec() / 2) * start
        start_center = np.asarray(before["tcp_xyz_m"]) + start.apply(offset)
        end_center = np.asarray(xyz) + goal.apply(offset)
        target = (start_center + end_center) / 2 - middle.apply(offset)
        intermediate = self._plan_interpolated_pose(before, target, middle.as_quat())
        if intermediate["status"] != "prepared":
            return self._execute_cartesian_path(before, plan)

        result = self._execute_cartesian_path(before, intermediate)
        if result["ok"]:
            return {**result, "status": "completed_ik_half_step", "goal_reached": False}
        return result

    def _plan_interpolated_pose(self, before, xyz, quaternion):
        origin = np.asarray(before["tcp_xyz_m"])
        start = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        if quaternion is not None and not np.isclose(
            np.linalg.norm(quaternion), 1.0, atol=1e-6, rtol=0
        ):
            raise ValueError("quaternion_xyzw must have unit length")
        goal = start if quaternion is None else Rotation.from_quat(quaternion)
        delta = np.asarray(xyz) - origin
        distance = float(np.linalg.norm(delta))
        angle = float((goal * start.inv()).magnitude())
        if distance <= 1e-9 and angle <= 1e-9:
            return {"status": "completed", "waypoints": 0, "duration_s": 0.0}
        if distance < self._min_step_m - 1e-9 and angle <= _ROTATION_TOLERANCE_RAD:
            return {"status": "below_minimum_translation"}
        if distance > _PATH_TCP_SPEED_M_S * _PATH_MAX_DURATION_S:
            return {
                "status": "path_duration_limit",
                "error": "Translation alone exceeds the trajectory time budget; choose a clearance waypoint",
            }
        steps = max(
            1,
            ceil(distance / (0.85 * _INTERPOLATED_POSE_MAX_KNOT_STEP_M)),
            ceil(angle / (0.75 * self._max_rotation_rad)),
        )
        if steps > _INTERPOLATED_POSE_MAX_WAYPOINTS:
            return {
                "status": "path_waypoint_limit",
                "error": f"Pose needs {steps} internal knots; choose a clearance waypoint",
            }
        fractions = np.linspace(0.0, 1.0, steps + 1)
        rotations = Slerp(
            [0.0, 1.0], Rotation.from_quat([start.as_quat(), goal.as_quat()])
        )(fractions)
        waypoints = origin + fractions[1:, None] * delta
        return self._plan_cartesian_path(
            before, waypoints, rotations, interpolated=True
        )

    def _plan_cartesian_path(self, before, waypoints, rotations, *, interpolated=False):
        origin = np.asarray(before["tcp_xyz_m"])
        times = [0.0]
        xyz_points = np.vstack((origin, waypoints))
        measured_joints = np.asarray(before["joint_positions_rad"])
        lower, upper = self._kinematics.q_min, self._kinematics.q_max
        bounded_start = np.clip(measured_joints, lower, upper)
        if np.max(np.abs(bounded_start - measured_joints)) > _HOME_ENCODER_MARGIN_RAD:
            return {"status": "joint_limit"}
        # An encoder can report slightly past a model limit at the parked pose.
        # Begin the commanded curve inside the limits even in that case.
        joint_points = [bounded_start]
        state = before
        for target, rotation in zip(xyz_points[1:], rotations[1:], strict=True):
            if self.cancel_event.is_set():
                return {"status": "operator_cancelled"}
            segment = self._plan_segment(
                state,
                target,
                rotation,
                allow_short_translation=interpolated,
            )
            if segment["status"] != "prepared":
                return {"status": segment["status"], "failed_segment": len(times)}
            goal = segment["goal_joints"]
            duration = max(
                0.12,
                np.linalg.norm(target - xyz_points[len(times) - 1])
                / _PATH_TCP_SPEED_M_S,
                np.max(np.abs(goal - joint_points[-1])) / _PATH_JOINT_SPEED_RAD_S,
            )
            if times[-1] + duration > _PATH_MAX_DURATION_S:
                return {"status": "path_duration_limit"}
            times.append(times[-1] + duration)
            joint_points.append(goal)
            pose = self._kinematics.fk_xyzrpy(goal)
            state = {
                **before,
                "joint_positions_rad": goal,
                "tcp_xyz_m": pose[:3],
                "tcp_quaternion_xyzw": Rotation.from_euler("xyz", pose[3:]).as_quat(),
                "joint_velocities_rad_s": np.zeros(6),
            }

        curve = PchipInterpolator(times, joint_points, axis=0)
        # Sample each segment separately so a sample cannot nearly coincide
        # with a knot and amplify floating-point noise in the speed estimate.
        checked_times = np.concatenate(
            [
                np.linspace(start, end, ceil((end - start) / 0.02), endpoint=False)
                for start, end in zip(times, times[1:])
            ]
            + [np.asarray([times[-1]])]
        )
        joints = curve(checked_times)
        tcp = np.asarray([self._kinematics.fk_xyzrpy(q) for q in joints])
        if not np.isfinite(tcp).all():
            return {"status": "ik_rejected"}
        reference = np.column_stack(
            [np.interp(checked_times, times, xyz_points[:, axis]) for axis in range(3)]
        )
        reference_rotation = Slerp(times, rotations)(checked_times)
        if (
            np.any(joints < self._kinematics.q_min)
            or np.any(joints > self._kinematics.q_max)
            or np.max(np.linalg.norm(tcp[:, :3] - reference, axis=1))
            > _TCP_COMPLETION_TOLERANCE_M
            or np.max(
                (
                    Rotation.from_euler("xyz", tcp[:, 3:]) * reference_rotation.inv()
                ).magnitude()
            )
            > _ROTATION_TOLERANCE_RAD
        ):
            return {"status": "interpolated_path_rejected"}

        # Retiming preserves the checked geometry and limits the interpolated speed.
        speed_scale = max(
            1.0,
            np.max(np.abs(curve(checked_times, 1))) / _PATH_JOINT_SPEED_RAD_S,
            np.max(
                np.linalg.norm(np.diff(tcp[:, :3], axis=0), axis=1)
                / np.diff(checked_times)
            )
            / _PATH_TCP_SPEED_M_S,
        )
        baseline_duration = float(times[-1] * speed_scale)
        if baseline_duration > _PATH_MAX_DURATION_S:
            return {"status": "path_duration_limit"}
        speed_scale /= _PATH_SPEED_MULTIPLIER
        cruise_time = baseline_duration / _PATH_SPEED_MULTIPLIER
        ramp = min(_PATH_MAX_RAMP_S, cruise_time / 4)
        return {
            "status": "prepared",
            "waypoints": len(waypoints),
            "duration_s": cruise_time + ramp,
            "curve": curve,
            "speed_scale": speed_scale,
            "cruise_time": cruise_time,
            "ramp": ramp,
            "xyz": xyz_points[-1],
            "rotation": rotations[-1],
        }

    def _execute_cartesian_path(
        self, before, plan, *, delta=None, partial_recheck=False
    ):
        if plan["status"] != "prepared":
            detail = plan.get("error")
            if "failed_segment" in plan:
                detail = f"Trajectory rejected at segment {plan['failed_segment']}"
            return self._report(plan["status"], False, before, error=detail)
        fresh = read_state(self._arm)
        if (
            not _stationary(fresh)
            or np.max(
                np.abs(
                    np.asarray(fresh["joint_positions_rad"])
                    - before["joint_positions_rad"]
                )
            )
            > BASELINE.path_start_rad
        ):
            return self._report("start_changed_after_path_check", False, fresh)
        duration = plan["duration_s"]
        tracking = None
        if self._tracking is not None:
            adaptive = all(
                self._tracking.eligible(
                    delta, state["gripper_position_rad"] - self._arm.gripper_open
                )
                for state in (before, fresh)
            )
            tracking = PathTracking(self._tracking, self._kinematics, adaptive)
        result = self._execute(
            lambda: self._stream_path(plan, tracking),
            lambda state: _pose_matches(
                state,
                plan["xyz"],
                plan["rotation"],
                position_tolerance_m=BASELINE.cartesian_m,
                rotation_tolerance_rad=CARTESIAN.rotation_rad,
            ),
            duration_s=duration,
            settle_window_s=_TCP_SETTLE_WINDOW_S,
            goal=(plan["xyz"], plan["rotation"]),
            partial_recheck=partial_recheck and self._early_recheck,
        )

        if tracking is not None and tracking.samples:
            result["tracking"] = tracking.summary()
            with self._progress_lock:
                self._last_trace = {
                    "motion_id": self._progress["motion_id"],
                    "status": result["status"],
                    "tracking": result["tracking"],
                    "samples": tracking.samples,
                }
        return result

    def _stream_path(self, plan, tracking: PathTracking | None = None) -> float | None:
        curve, speed_scale = plan["curve"], plan["speed_scale"]
        duration, cruise_time, ramp = (
            plan["duration_s"],
            plan["cruise_time"],
            plan["ramp"],
        )
        started = monotonic()
        count = ceil(duration / _PATH_STREAM_INTERVAL_S)
        interval = duration / count
        adaptive = tracking is not None and tracking.adaptive
        # Each tick advances at least half an interval, even at maximum slowdown.
        for index in range(2 * count if adaptive else count):
            scheduled = index * interval
            elapsed = scheduled - (tracking.delay_s if adaptive else 0.0)
            delay = started + scheduled - monotonic()
            if delay > 0:
                sleep(delay)
            self._check_cancel()
            joints = self._arm.read_joint_positions()
            sampled = monotonic()
            if np.shape(joints) != (6,) or not np.isfinite(joints).all():
                raise RuntimeError("Invalid ARX5 joint feedback")
            remaining = duration - elapsed
            expected = curve(_path_phase(elapsed, cruise_time, ramp) / speed_scale)
            # Delay may be fractional. Do not issue a sub-tick final command.
            last = remaining <= interval + 1e-9 or (
                adaptive and tracking.delay_s > 0 and remaining < 2 * interval
            )
            try:
                sample = (
                    tracking.sample(sampled - started, elapsed, expected, joints)
                    if tracking is not None
                    else None
                )
                self._publish(
                    phase="near_target" if remaining <= 0.25 else "streaming",
                    progress=elapsed / duration,
                    remaining_s=remaining,
                    joint_positions_rad=joints.tolist(),
                    joint_sample_at_s=sampled,
                    **({"tracking_sample": sample} if sample is not None else {}),
                )
                if (
                    monotonic() - started - scheduled > BASELINE.lateness_s
                    or np.max(np.abs(joints - expected)) > BASELINE.tracking_rad
                ):
                    raise RuntimeError(
                        "ARX5 path timing or joint tracking exceeded its bound"
                    )
                if adaptive:
                    tracking.pace(0.0 if last else interval, remaining)
            except Exception:
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)
                raise
            # Stream a short look-ahead target before the preceding segment settles.
            horizon = min(_PATH_LOOKAHEAD_S, duration - elapsed)
            phase = _path_phase(elapsed + horizon, cruise_time, ramp)
            self._check_cancel()
            self._arm.command_joint_position(curve(phase / speed_scale), horizon)
            if last:
                return monotonic() + horizon if adaptive else None
        raise RuntimeError("ARX5 path exceeded its tick budget")

    @validate_call(config=ConfigDict(strict=True))
    def set_gripper(
        self, *, token: str, mode: Literal["open", "close"]
    ) -> dict[str, Any]:
        """Command one gripper endpoint while checking that the arm stays put."""
        before = self._before_command(token)
        target = self._arm.gripper_open if mode == "open" else self._arm.gripper_closed
        xyz = np.asarray(before["tcp_xyz_m"])
        rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])

        contact_anchor: float | None = None

        def reached(state: dict[str, Any]) -> bool:
            nonlocal contact_anchor
            opening = state["gripper_position_rad"]
            if not _pose_matches(state, xyz, rotation):
                contact_anchor = None
                return False
            if mode == "close" and BASELINE.contact_candidate(
                opening, before["gripper_position_rad"], self._arm.gripper_open, target
            ):
                # A fixed anchor catches slow drift across the settle window.
                if (
                    contact_anchor is None
                    or abs(opening - contact_anchor) > GRIPPER_STABLE_RAD
                ):
                    contact_anchor = opening
                    return False
                return True
            if contact_anchor is not None:
                # Start a fresh dwell when contact gives way to full closure.
                contact_anchor = None
                return False
            return abs(opening - target) <= BASELINE.gripper_endpoint_rad

        result = self._execute(
            lambda: self._arm.command_gripper(np.array([target])), reached, gripper=True
        )
        if result["ok"] and contact_anchor is not None:
            result["status"] = "stationary_contact"
        return result

    def _before_command(self, token: str) -> dict[str, Any]:
        if self._blocked:
            raise RuntimeError("ARX5 motion is blocked pending operator recovery")
        if token != self._token:
            raise ValueError(
                "Stale ARX5 command token; observe before issuing a new command"
            )
        before = read_state(self._arm)
        self.publish_feedback(before)
        if not _stationary(before):
            raise RuntimeError("ARX5 is moving; wait for stationary feedback")
        return before

    def _plan_segment(
        self, before, goal_xyz, goal_rotation, *, allow_short_translation
    ):
        """Plan from a measured snapshot without changing controller state."""
        if not _stationary(before):
            return {"status": "arm_moving"}
        current_xyz = np.asarray(before["tcp_xyz_m"])
        current_rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        distance = float(np.linalg.norm(goal_xyz - current_xyz))
        if not allow_short_translation and distance < self._min_step_m - 1e-9:
            return {"status": "below_minimum_translation"}
        angle = (goal_rotation * current_rotation.inv()).magnitude()
        if angle > self._max_rotation_rad + 1e-9:
            return {"status": "outside_motion_envelope"}

        joints = np.asarray(before["joint_positions_rad"])
        target = np.r_[goal_xyz, goal_rotation.as_euler("xyz")]
        planned, solved, _ = self._kinematics.ik(target, q_init=joints)
        if not solved:
            # Near a joint bound, a submillimeter residual can still be usable.
            planned, solved, _ = self._kinematics.ik(target, q_init=joints, eps=0.0005)
        if not solved or planned.shape != (6,) or not np.isfinite(planned).all():
            return {"status": "ik_rejected"}
        if np.any(planned < self._kinematics.q_min) or np.any(
            planned > self._kinematics.q_max
        ):
            return {"status": "joint_limit"}
        joint_travel = float(np.max(np.abs(planned - joints)))

        # Compare TCP feedback with the model before relying on its path bounds.
        start_pose = self._kinematics.fk_xyzrpy(joints)
        if (
            not np.isfinite(start_pose).all()
            or np.linalg.norm(start_pose[:3] - current_xyz) > BASELINE.model_feedback_m
            or (
                Rotation.from_euler("xyz", start_pose[3:]) * current_rotation.inv()
            ).magnitude()
            > _ROTATION_TOLERANCE_RAD
        ):
            return {"status": "model_feedback_mismatch"}
        samples = max(11, ceil(joint_travel / _PATH_SAMPLE_STEP_RAD) + 1)
        path = np.array(
            [
                self._kinematics.fk_xyzrpy(q)
                for q in np.linspace(joints, planned, samples)
            ]
        )
        if not np.isfinite(path).all():
            return {"status": "ik_rejected"}
        endpoint = path[-1]
        if (
            np.linalg.norm(endpoint[:3] - goal_xyz) > _POSE_TOLERANCE_M
            or (
                Rotation.from_euler("xyz", endpoint[3:]) * goal_rotation.inv()
            ).magnitude()
            > _ROTATION_TOLERANCE_RAD
        ):
            return {"status": "ik_rejected"}
        return {"status": "prepared", "goal_joints": planned}

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise _OperatorStop

    def _hold_after_cancel(self, *, gripper: bool) -> dict[str, Any]:
        try:
            measured = read_state(self._arm)
            joints = np.asarray(measured["joint_positions_rad"], dtype=float)
            opening = float(measured["gripper_position_rad"])
            if not np.isfinite(joints).all() or (gripper and not np.isfinite(opening)):
                raise ValueError("Non-finite ARX5 stop feedback")
            if gripper:
                self._arm.command_gripper(np.array([opening]))
            else:
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)

            def holding(feedback):
                return np.max(
                    np.abs(feedback["joint_positions_rad"] - joints)
                ) <= HOME_TOLERANCE_RAD and (
                    not gripper
                    or abs(feedback["gripper_position_rad"] - opening)
                    <= _GRIPPER_TOLERANCE_RAD
                )

            confirmed, feedback = self._wait_for_settle(
                holding,
                monotonic(),
                check_cancel=False,
            )
            if confirmed:
                return self._report("operator_stopped", True, feedback)
            error = "Feedback did not confirm a stationary position hold"
        except Exception as exc:
            error = str(exc)
        self._blocked = "execution_unknown"
        return self._report("operator_stop_unconfirmed", True, error=error)

    def _execute(
        self,
        command: Callable[[], float | None],
        reached: Callable[[dict[str, Any]], bool],
        *,
        duration_s: float = 0.0,
        settle_window_s: float = _SETTLE_WINDOW_S,
        gripper: bool = False,
        goal: tuple[np.ndarray, Rotation] | None = None,
        partial_recheck: bool = False,
    ) -> dict[str, Any]:
        # Invalidate the token before dispatch so a lost reply cannot replay a command.
        self._token = uuid4().hex
        started = monotonic()
        earliest = started + duration_s
        self._publish(phase="executing", remaining_s=duration_s)
        try:
            self._check_cancel()
        except _OperatorStop:
            return self._report("operator_cancelled", False)
        try:
            stream_end = command()
            if goal is not None and stream_end is not None:
                earliest = max(earliest, stream_end)
        except _OperatorStop:
            return self._hold_after_cancel(gripper=gripper)
        except Exception as error:
            self._blocked = "execution_unknown"
            return self._report("execution_unknown", None, error=str(error))

        streamed = monotonic()
        self._publish(phase="settling", stream_ms=(streamed - started) * 1000)
        try:
            settled, feedback = self._wait_for_settle(
                reached,
                earliest,
                settle_window_s=settle_window_s,
                goal=goal,
                partial_recheck=partial_recheck,
            )
            # A stiff load may still resist the old target. Hold measured joints
            # before the client considers a stationary shortfall for replanning.
            held = False
            if (
                partial_recheck
                and not settled
                and feedback is not None
                and self.progress().get("plateau")
                and np.linalg.norm(np.asarray(feedback["tcp_xyz_m"]) - goal[0])
                > CARTESIAN_FINAL.final_j6_m
            ):
                self._check_cancel()
                joints = np.asarray(feedback["joint_positions_rad"], dtype=float)
                if joints.shape != (6,) or not np.isfinite(joints).all():
                    raise ValueError("Invalid joint feedback for partial hold")
                anchor_xyz = np.asarray(feedback["tcp_xyz_m"])
                anchor_rot = Rotation.from_quat(feedback["tcp_quaternion_xyzw"])
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)
                held, feedback = self._wait_for_settle(
                    lambda state: (
                        np.max(np.abs(state["joint_positions_rad"] - joints))
                        <= HOME_TOLERANCE_RAD
                        and _pose_matches(state, anchor_xyz, anchor_rot)
                    ),
                    monotonic() + _PATH_COMMAND_INTERVAL_S,
                    settle_window_s=_TCP_SETTLE_WINDOW_S,
                    partial_recheck=True,
                )
                if not held:
                    raise RuntimeError("ARX5 partial hold was not confirmed")
        except _OperatorStop:
            return self._hold_after_cancel(gripper=gripper)
        except Exception as error:
            self._blocked = "execution_unknown"
            return self._report("execution_unknown", True, error=str(error))
        self._publish(settle_ms=(monotonic() - streamed) * 1000)
        if settled:
            return self._report("completed", True, feedback)
        self._blocked = "not_reached"
        result = self._report("not_reached", True, feedback)
        if held:
            result["hold_sent"] = True
        return result

    def _wait_for_settle(
        self,
        reached: Callable[[dict[str, Any]], bool],
        earliest: float,
        *,
        settle_window_s: float = _SETTLE_WINDOW_S,
        check_cancel: bool = True,
        goal: tuple[np.ndarray, Rotation] | None = None,
        partial_recheck: bool = False,
    ) -> tuple[bool, dict[str, Any] | None]:
        stable_since = previous = None
        anchor = None
        feedback = None
        deadline = earliest + _SETTLE_TIMEOUT_S
        while monotonic() < deadline:
            if check_cancel:
                self._check_cancel()
            feedback = read_state(self._arm)
            stamp = feedback["observed_at_s"]
            continuous = (
                previous is not None and 0 < stamp - previous <= _MAX_SAMPLE_GAP_S
            )
            if (
                partial_recheck
                and not np.isfinite(
                    [
                        stamp,
                        *feedback["tcp_xyz_m"],
                        *feedback["tcp_quaternion_xyzw"],
                        *feedback["joint_positions_rad"],
                        *feedback["joint_velocities_rad_s"],
                        feedback["gripper_position_rad"],
                    ]
                ).all()
            ):
                raise ValueError("Non-finite Cartesian motion feedback")
            self.publish_feedback(feedback)
            stationary = _stationary(feedback)
            matched = stamp >= earliest and stationary and reached(feedback)
            if goal is not None:
                xyz, rotation = goal
                pos = np.asarray(feedback["tcp_xyz_m"])
                rot = Rotation.from_quat(feedback["tcp_quaternion_xyzw"])
                distance = float(np.linalg.norm(pos - xyz))
                angle = (rotation * rot.inv()).magnitude()
                near_goal = distance <= BASELINE.final_j6_m and angle <= radians(
                    CARTESIAN.final_angle_deg
                )
                # A shortfall follows the interpolated wrist arc, not the final angle.
                shortfall = partial_recheck and distance > CARTESIAN_FINAL.final_j6_m
                # Compare to a fixed anchor so slow drift resets the dwell.
                if (
                    not continuous
                    or stamp < earliest
                    or not stationary
                    or matched
                    or not (near_goal or shortfall)
                ):
                    anchor = None
                elif (
                    anchor is None
                    or np.linalg.norm(pos - anchor[1]) > BASELINE.plateau_m
                    or (rot * anchor[2].inv()).magnitude() > BASELINE.plateau_rad
                ):
                    anchor = (stamp, pos, rot)
                plateau = anchor is not None and stamp - anchor[0] >= _SETTLE_WINDOW_S
                self._publish(
                    remaining_s=max(0.0, earliest - stamp),
                    stationary=stationary,
                    tcp_error_mm=distance * 1000,
                    orientation_error_deg=np.degrees(angle),
                    plateau=plateau,
                )
                if plateau and self._early_recheck:
                    self._check_cancel()
                    return False, feedback
            if not matched:
                stable_since = None
            elif stable_since is None or not continuous:
                stable_since = stamp
            elif stamp - stable_since >= settle_window_s and stamp <= deadline:
                return True, feedback
            previous = stamp
            sleep(_FEEDBACK_INTERVAL_S)
        return False, feedback

    def _report(
        self,
        status: str,
        command_sent: bool | None,
        feedback: dict[str, Any] | None = None,
        *,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": status == "completed",
            "status": status,
            "command_sent": command_sent,
            "feedback": feedback,
            "error": error,
            "control": self.control_state(),
        }
