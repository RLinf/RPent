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

from math import ceil, degrees, radians
from threading import Event, Lock
from time import monotonic, sleep
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, validate_call
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from robots.arx5.hardware import read_state
from robots.arx5.thresholds import BASELINE, contact_candidate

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
EarlyRecheck = bool | Literal["partial", "hold"] | None
Matrix = Annotated[
    list[Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]],
    Field(min_length=4, max_length=4),
]


class FingertipPath(BaseModel):
    """Open fingertip corners in J6 and the calibrated table plane in arm base."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tips_j6: Annotated[list[Position], Field(min_length=4, max_length=4)]
    table_normal: Position
    base_height_m: float
    clearance_m: float = Field(ge=0)

    def clears_table(self, xyz: np.ndarray, rotations: Rotation) -> bool:
        """Project the existing FK samples onto the table normal in one pass."""
        normal = np.asarray(self.table_normal)
        heights = xyz @ normal + self.base_height_m
        local_normals = normal @ rotations.as_matrix()
        lowest = heights + (local_normals @ np.asarray(self.tips_j6).T).min(axis=1)
        # Allow withdrawal after opening at a low release point, without
        # descending further or ending below the requested clearance.
        return bool(
            lowest.min() >= min(self.clearance_m, lowest[0]) - 1e-9
            and lowest[-1] >= self.clearance_m - 1e-9
        )


DEFAULT_MAX_ROTATION_RAD = 0.15
MAX_ROTATION_RAD = radians(20.0)
_PATH_SAMPLE_STEP_RAD = 0.02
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
# Only a measured homing start may use the wider encoder allowance.
_HOME_ENCODER_MARGIN_RAD = radians(1.0)
_PATH_ENCODER_MARGIN_RAD = 0.005
_HOME_NOMINAL_SPEED_RAD_S = 0.12
HOME_MAX_SPEED_SCALE = 1.25
DEFAULT_PATH_SPEED_M_S = _PATH_TCP_SPEED_M_S * _PATH_SPEED_MULTIPLIER
MAX_PATH_SPEED_M_S = 0.080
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
    position_tolerance_m: float = BASELINE.model_feedback_m,
) -> bool:
    measured_rotation = Rotation.from_quat(state["tcp_quaternion_xyzw"])
    return (
        np.linalg.norm(np.asarray(state["tcp_xyz_m"]) - xyz) <= position_tolerance_m
        and (rotation * measured_rotation.inv()).magnitude() <= BASELINE.rotation_rad
    )


def _stationary(state: dict[str, Any]) -> bool:
    return max(map(abs, state["joint_velocities_rad_s"])) <= BASELINE.stationary_rad_s


def validate_path_speed(speed: float) -> None:
    """Validate the linear limit before opening the arm."""
    if not DEFAULT_PATH_SPEED_M_S <= speed <= MAX_PATH_SPEED_M_S:
        raise ValueError(
            f"Expected path speed in [{DEFAULT_PATH_SPEED_M_S}, {MAX_PATH_SPEED_M_S}] m/s, got {speed}"
        )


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
        "already_home": travel <= BASELINE.home_rad,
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
        early_recheck: bool = False,
        path_speed_m_s: float = DEFAULT_PATH_SPEED_M_S,
        min_step_m: float = 0.0,
        max_rotation_rad: float = DEFAULT_MAX_ROTATION_RAD,
    ) -> None:
        if not np.isfinite(min_step_m) or min_step_m < 0:
            raise ValueError("min_step_m must be finite and nonnegative")
        self._min_step_m = min_step_m
        validate_path_speed(path_speed_m_s)
        self._path_speed_m_s = path_speed_m_s
        if not 0 < max_rotation_rad <= MAX_ROTATION_RAD:
            raise ValueError(f"max_rotation_rad must be in (0, {MAX_ROTATION_RAD}]")
        self._max_rotation_rad = max_rotation_rad
        self._arm = arm
        self._kinematics = kinematics
        self._token = uuid4().hex
        self._blocked: str | None = None
        self.cancel_event = Event()

        self._early_recheck = early_recheck
        self._progress_lock = Lock()
        self._progress: dict[str, Any] = {"phase": "idle", "motion_id": None}

    def progress(self) -> dict[str, Any]:
        """Return a consistent snapshot without accessing the arm or command token."""
        with self._progress_lock:
            return self._progress.copy()

    def _publish(self, **fields: Any) -> None:
        with self._progress_lock:
            self._progress.update(fields, updated_at_s=monotonic())

    def begin_motion(self) -> None:
        """Start fresh telemetry for a command, including rejected attempts."""
        with self._progress_lock:
            self._progress = {
                "phase": "preparing",
                "motion_id": uuid4().hex,
                "updated_at_s": monotonic(),
            }

    def end_motion(self, status: str) -> None:
        """Finish the current command's telemetry even after cancellation."""
        self._publish(phase=status, remaining_s=0.0)

    def limits(self) -> dict[str, float | bool]:
        return {
            "threshold_multiplier": 1,
            "record_pose_only": False,
            "early_recheck": self._early_recheck,
            "per_command_recheck": True,
            "close_target_rad": True,
            "partial_recheck": True,
            "hold_on_stall": True,
            "fingertip_path": True,
            "min_step_m": self._min_step_m,
            "max_rotation_rad": self._max_rotation_rad,
            "joint_home_max_speed_scale": HOME_MAX_SPEED_SCALE,
            "move_path_max_waypoints": float(MAX_PATH_WAYPOINTS),
            "path_tcp_speed_m_s": self._path_speed_m_s,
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

    def acknowledge_unsettled(self) -> dict[str, Any]:
        """Rearm a timed-out move only after observing the arm at rest."""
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
    def move_delta(self, *, token: str, dxyz: Position) -> dict[str, Any]:
        """Translate the measured TCP while preserving its orientation."""
        delta = np.asarray(dxyz)
        before = self._before_command(token)
        if np.linalg.norm(delta) < self._min_step_m - 1e-9:
            return self._report("below_minimum_translation", False, before)
        target = np.asarray(before["tcp_xyz_m"]) + delta
        return self._execute_cartesian_path(
            before, self._plan_interpolated_pose(before, target, None)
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
        self,
        *,
        token: str,
        xyz: Position,
        quaternion_xyzw: Quaternion | None = None,
        fingertip_path: FingertipPath | None = None,
    ):
        """Plan the full waypoint curve without issuing a hardware command."""
        before = self._before_command(token)
        plan = self._plan_interpolated_pose(
            before, xyz, quaternion_xyzw, fingertip_path=fingertip_path
        )
        preview = {
            key: plan[key]
            for key in ("status", "waypoints", "duration_s", "failed_segment", "error")
            if key in plan
        }
        if plan["status"] == "prepared":
            curve = plan["curve"]
            end = curve(curve.x[-1])
            margin = np.minimum(
                end - self._kinematics.q_min, self._kinematics.q_max - end
            )
            preview["goal_joint_margin_deg"] = float(np.rad2deg(margin.min()))
        return preview

    @validate_call(config=ConfigDict(strict=True))
    def move_interpolated_pose(
        self,
        *,
        token: str,
        xyz: Position,
        quaternion_xyzw: Quaternion | None = None,
        tool_offset: Position | None = None,
        fingertip_path: FingertipPath | None = None,
        early_recheck: EarlyRecheck = None,
    ) -> dict[str, Any]:
        """Stream a checked pose or try the tool-center midpoint after IK rejection."""
        before = self._before_command(token)
        plan = self._plan_interpolated_pose(
            before, xyz, quaternion_xyzw, fingertip_path=fingertip_path
        )
        if plan["status"] != "ik_rejected" or tool_offset is None:
            return self._execute_cartesian_path(
                before, plan, early_recheck=early_recheck
            )

        offset = np.asarray(tool_offset)
        start = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        goal = start if quaternion_xyzw is None else Rotation.from_quat(quaternion_xyzw)
        middle = Rotation.from_rotvec((goal * start.inv()).as_rotvec() / 2) * start
        start_center = np.asarray(before["tcp_xyz_m"]) + start.apply(offset)
        end_center = np.asarray(xyz) + goal.apply(offset)
        target = (start_center + end_center) / 2 - middle.apply(offset)
        intermediate = self._plan_interpolated_pose(
            before, target, middle.as_quat(), fingertip_path=fingertip_path
        )
        if intermediate["status"] != "prepared":
            return self._execute_cartesian_path(before, plan)

        result = self._execute_cartesian_path(before, intermediate)
        if result["ok"]:
            return {**result, "status": "completed_ik_half_step", "goal_reached": False}
        return result

    def _plan_interpolated_pose(self, before, xyz, quaternion, *, fingertip_path=None):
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
        if distance < self._min_step_m - 1e-9 and angle <= BASELINE.rotation_rad:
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
            before,
            waypoints,
            rotations,
            interpolated=True,
            fingertip_path=fingertip_path,
        )

    def _plan_cartesian_path(
        self, before, waypoints, rotations, *, interpolated=False, fingertip_path=None
    ):
        origin = np.asarray(before["tcp_xyz_m"])
        times = [0.0]
        xyz_points = np.vstack((origin, waypoints))
        measured_joints = np.asarray(before["joint_positions_rad"])
        lower, upper = self._kinematics.q_min, self._kinematics.q_max
        bounded_start = np.clip(measured_joints, lower, upper)
        if np.max(np.abs(bounded_start - measured_joints)) > _PATH_ENCODER_MARGIN_RAD:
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
        actual_rotation = Rotation.from_euler("xyz", tcp[:, 3:])
        if (
            np.any(joints < self._kinematics.q_min)
            or np.any(joints > self._kinematics.q_max)
            or np.max(np.linalg.norm(tcp[:, :3] - reference, axis=1))
            > BASELINE.cartesian_m
            or np.max((actual_rotation * reference_rotation.inv()).magnitude())
            > BASELINE.rotation_rad
        ):
            return {"status": "interpolated_path_rejected"}

        if fingertip_path is not None and not fingertip_path.clears_table(
            tcp[:, :3], actual_rotation
        ):
            return {
                "status": "fingertip_table_limit",
                "error": "Open fingertips lack table clearance along the path",
            }

        # Retiming preserves the checked geometry and limits the interpolated speed.
        joint_scale = np.max(np.abs(curve(checked_times, 1))) / _PATH_JOINT_SPEED_RAD_S
        speed_scale = max(
            1.0,
            joint_scale,
            np.max(
                np.linalg.norm(np.diff(tcp[:, :3], axis=0), axis=1)
                / np.diff(checked_times)
            )
            / _PATH_TCP_SPEED_M_S,
        )
        baseline_duration = float(times[-1] * speed_scale)
        if baseline_duration > _PATH_MAX_DURATION_S:
            return {"status": "path_duration_limit"}
        # Keep the original joint cap and ramp acceleration. Short paths have
        # less time to accelerate, so they may never reach the linear limit.
        nominal = baseline_duration / _PATH_SPEED_MULTIPLIER
        gain = min(
            self._path_speed_m_s / DEFAULT_PATH_SPEED_M_S,
            max(1.0, np.sqrt(nominal / (4 * _PATH_MAX_RAMP_S))),
            speed_scale / max(1.0e-12, joint_scale),
        )
        if not np.any(np.diff(xyz_points, axis=0)):
            gain = 1.0
        speed_scale /= _PATH_SPEED_MULTIPLIER * gain
        cruise_time = nominal / gain
        ramp = min(_PATH_MAX_RAMP_S * gain, cruise_time / 4)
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

    def _execute_cartesian_path(self, before, plan, *, early_recheck=None):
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
        return self._execute(
            lambda: self._stream_path(plan),
            lambda state: _pose_matches(
                state,
                plan["xyz"],
                plan["rotation"],
                position_tolerance_m=BASELINE.cartesian_m,
            ),
            duration_s=duration,
            settle_window_s=_TCP_SETTLE_WINDOW_S,
            goal=(plan["xyz"], plan["rotation"]),
            early_recheck=early_recheck,
        )

    def _stream_path(self, plan) -> None:
        curve, speed_scale = plan["curve"], plan["speed_scale"]
        duration, cruise_time, ramp = (
            plan["duration_s"],
            plan["cruise_time"],
            plan["ramp"],
        )
        started = monotonic()
        count = ceil(duration / _PATH_STREAM_INTERVAL_S)
        interval = duration / count
        for index in range(count):
            elapsed = index * interval
            delay = started + elapsed - monotonic()
            if delay > 0:
                sleep(delay)
            self._check_cancel()
            joints = self._arm.read_joint_positions()
            remaining = duration - elapsed
            self._publish(
                phase="near_target" if remaining <= 0.25 else "streaming",
                progress=elapsed / duration,
                remaining_s=remaining,
            )
            expected = curve(_path_phase(elapsed, cruise_time, ramp) / speed_scale)
            lag = monotonic() - started - elapsed
            errors = np.abs(joints - expected)
            if (
                lag > 2 * _PATH_COMMAND_INTERVAL_S
                or errors.max() > BASELINE.tracking_rad
            ):
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)
                worst = errors.argmax()
                raise RuntimeError(
                    "ARX5 path timing or joint tracking exceeded its bound: "
                    f"lag_ms={lag * 1000:.2f}, J{worst + 1}_error_rad={errors[worst]:.6f}"
                )
            # Stream a short look-ahead target before the preceding segment settles.
            horizon = min(_PATH_LOOKAHEAD_S, duration - elapsed)
            phase = _path_phase(elapsed + horizon, cruise_time, ramp)
            self._check_cancel()
            self._arm.command_joint_position(curve(phase / speed_scale), horizon)

    @validate_call(config=ConfigDict(strict=True))
    def set_gripper(
        self,
        *,
        token: str,
        mode: Literal["open", "close"],
        early_recheck: bool = False,
        close_target_rad: FiniteFloat | None = None,
    ) -> dict[str, Any]:
        """Close to an optional motor position or use the usual endpoints."""
        before = self._before_command(token)
        target = self._arm.gripper_open if mode == "open" else self._arm.gripper_closed
        if close_target_rad is not None:
            if mode != "close" or not (
                self._arm.gripper_closed < close_target_rad < self._arm.gripper_open
                and close_target_rad <= before["gripper_position_rad"]
            ):
                raise ValueError(
                    "Expected an interior gripper target in the closing direction"
                )
            target = close_target_rad
        xyz = np.asarray(before["tcp_xyz_m"])
        rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])

        def reached(state: dict[str, Any]) -> bool:
            return abs(
                state["gripper_position_rad"] - target
            ) <= BASELINE.gripper_endpoint_rad and _pose_matches(state, xyz, rotation)

        def contact(state: dict[str, Any]) -> bool:
            return contact_candidate(
                state["gripper_position_rad"],
                before["gripper_position_rad"],
                self._arm.gripper_open,
                target,
            ) and _pose_matches(state, xyz, rotation)

        return self._execute(
            lambda: self._arm.command_gripper(np.array([target])),
            reached,
            gripper=True,
            goal=(xyz, rotation) if mode == "open" and early_recheck else None,
            open_target=target if mode == "open" and early_recheck else None,
            early_recheck=early_recheck,
            contact=contact if mode == "close" and early_recheck else None,
        )

    def _before_command(self, token: str) -> dict[str, Any]:
        if self._blocked:
            raise RuntimeError("ARX5 motion is blocked pending operator recovery")
        if token != self._token:
            raise ValueError(
                "Stale ARX5 command token; observe before issuing a new command"
            )
        before = read_state(self._arm)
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
            > BASELINE.rotation_rad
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
            np.linalg.norm(endpoint[:3] - goal_xyz) > BASELINE.model_feedback_m
            or (
                Rotation.from_euler("xyz", endpoint[3:]) * goal_rotation.inv()
            ).magnitude()
            > BASELINE.rotation_rad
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
                ) <= BASELINE.home_rad and (
                    not gripper
                    or abs(feedback["gripper_position_rad"] - opening)
                    <= BASELINE.gripper_endpoint_rad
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
        command: Callable[[], None],
        reached: Callable[[dict[str, Any]], bool],
        *,
        duration_s: float = 0.0,
        settle_window_s: float = _SETTLE_WINDOW_S,
        gripper: bool = False,
        goal: tuple[np.ndarray, Rotation] | None = None,
        early_recheck: EarlyRecheck = None,
        open_target: float | None = None,
        contact: Callable[[dict[str, Any]], bool] | None = None,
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
            command()
        except _OperatorStop:
            return self._hold_after_cancel(gripper=gripper)
        except Exception as error:
            self._blocked = "execution_unknown"
            return self._report("execution_unknown", None, error=str(error))
        finally:
            streamed = monotonic()
            self._publish(stream_ms=(streamed - started) * 1000)

        self._publish(phase="settling", progress=1.0)
        hold_sent = False
        try:
            settled, feedback = self._wait_for_settle(
                reached,
                earliest,
                settle_window_s=settle_window_s,
                goal=goal,
                early_recheck=early_recheck,
                open_target=open_target,
                contact=contact,
            )
            # Replace a pending target before releasing a gripped load can
            # remove resistance. Use the last measured joints, never the goal.
            if (
                not settled
                and early_recheck == "hold"
                and goal is not None
                and feedback is not None
                and _stationary(feedback)
                and np.linalg.norm(np.asarray(feedback["tcp_xyz_m"]) - goal[0])
                > BASELINE.final_j6_m
            ):
                self._check_cancel()
                joints = np.asarray(feedback["joint_positions_rad"], dtype=float)
                if joints.shape != (6,) or not np.isfinite(joints).all():
                    raise ValueError("Invalid joint feedback for stationary hold")
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)
                hold_sent = True
                # Sample after the hold takes effect and the wrist rebounds.
                # Only the existing acknowledgement can rearm a shortfall.
                _, feedback = self._wait_for_settle(
                    lambda _: True,
                    monotonic() + _PATH_COMMAND_INTERVAL_S,
                    settle_window_s=_TCP_SETTLE_WINDOW_S,
                    sample_hold=True,
                )
        except _OperatorStop:
            return self._hold_after_cancel(gripper=gripper)
        except Exception as error:
            self._blocked = "execution_unknown"
            return self._report("execution_unknown", True, error=str(error))
        finally:
            self._publish(settle_ms=(monotonic() - streamed) * 1000)
        if settled:
            return self._report("completed", True, feedback)
        self._blocked = "not_reached"
        result = self._report("not_reached", True, feedback)
        if hold_sent:
            result["hold_sent"] = True
        return result

    def _wait_for_settle(
        self,
        reached: Callable[[dict[str, Any]], bool],
        earliest: float,
        *,
        settle_window_s: float = _SETTLE_WINDOW_S,
        check_cancel: bool = True,
        sample_hold: bool = False,
        goal: tuple[np.ndarray, Rotation] | None = None,
        early_recheck: EarlyRecheck = None,
        open_target: float | None = None,
        contact: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        stable_since = previous = None
        anchor = None
        contact_anchor = None
        if early_recheck is None:
            early_recheck = self._early_recheck
        # Only clients that can verify a partial stop opt into the wider
        # reporting range. Neither the reached predicate nor the latch changes.
        report_distance = (
            BASELINE.replan_position_m
            if early_recheck == "partial"
            else BASELINE.final_j6_m
        )
        feedback = None
        deadline = earliest + (_SETTLE_WINDOW_S if sample_hold else _SETTLE_TIMEOUT_S)
        while monotonic() < deadline:
            if check_cancel:
                self._check_cancel()
            feedback = read_state(self._arm)
            stamp = feedback["observed_at_s"]
            continuous = (
                previous is not None and 0 < stamp - previous <= _MAX_SAMPLE_GAP_S
            )
            stationary = _stationary(feedback)
            matched = stamp >= earliest and stationary and reached(feedback)
            if (sample_hold and matched) or goal is not None:
                pos = np.asarray(feedback["tcp_xyz_m"])
                rot = Rotation.from_quat(feedback["tcp_quaternion_xyzw"])
            if sample_hold and matched:
                if (
                    anchor is None
                    or stable_since is None
                    or not continuous
                    or np.linalg.norm(pos - anchor[1]) > BASELINE.plateau_m
                    or (rot * anchor[2].inv()).magnitude() > BASELINE.plateau_rad
                ):
                    anchor = (stamp, pos, rot)
                    stable_since = stamp
            elif goal is not None:
                xyz, rotation = goal
                distance = float(np.linalg.norm(pos - xyz))
                angle = (rotation * rot.inv()).magnitude()
                opening = feedback["gripper_position_rad"]
                # A near miss only shortens the wait for not_reached. The
                # normal client verification must still clear the blocked arm.
                if not (
                    continuous
                    and earliest <= stamp <= deadline
                    and stationary
                    and not matched
                    and (early_recheck == "hold" or distance <= report_distance)
                    and angle <= radians(BASELINE.final_angle_deg)
                    and (
                        open_target is None
                        or abs(opening - open_target) <= BASELINE.gripper_endpoint_rad
                    )
                ):
                    anchor = None
                elif (
                    anchor is None
                    or np.linalg.norm(pos - anchor[1]) > BASELINE.plateau_m
                    or (rot * anchor[2].inv()).magnitude() > BASELINE.plateau_rad
                    or (
                        open_target is not None
                        and abs(opening - anchor[3]) > BASELINE.gripper_plateau_rad
                    )
                ):
                    # Compare against a fixed sample to detect slow drift.
                    anchor = (stamp, pos, rot, opening)
                plateau = anchor is not None and stamp - anchor[0] >= _SETTLE_WINDOW_S
                self._publish(
                    remaining_s=max(0.0, earliest - stamp),
                    stationary=stationary,
                    j6_error_mm=distance * 1000,
                    orientation_error_deg=degrees(angle),
                    plateau=plateau,
                )
                if plateau and early_recheck:
                    self._check_cancel()
                    return False, feedback
            if contact is not None:
                # Only shorten the wait for a blocked close. The client still
                # verifies contact on both sides of the acknowledgement.
                opening = feedback["gripper_position_rad"]
                if not (
                    continuous
                    and earliest <= stamp <= deadline
                    and stationary
                    and not matched
                    and contact(feedback)
                ):
                    contact_anchor = None
                elif (
                    contact_anchor is None
                    or abs(opening - contact_anchor[1]) > BASELINE.gripper_plateau_rad
                ):
                    contact_anchor = (stamp, opening)
                elif stamp - contact_anchor[0] >= _SETTLE_WINDOW_S:
                    self._check_cancel()
                    self._publish(plateau=True)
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
