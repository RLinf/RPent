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
from threading import Event
from time import monotonic, sleep
from typing import TYPE_CHECKING, Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import ConfigDict, Field, FiniteFloat, validate_call
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from robots.arx5.hardware import read_state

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

DEFAULT_MAX_STEP_M = 0.02
MAX_STEP_M = 0.50
MAX_WORKSPACE_RADIUS_M = 0.20
_DIRECT_DELTA_MAX_M = 0.20
_WORKSPACE_RADIUS_M = 0.04
DEFAULT_MAX_ROTATION_RAD = 0.15
MAX_ROTATION_RAD = radians(20.0)
_NOMINAL_JOINT_SPEED_RAD_S = 0.2
_PATH_SAMPLE_STEP_RAD = 0.02
_MOVE_DURATION_S = 1.0
_POSE_TOLERANCE_M = 0.0015
_TCP_COMPLETION_TOLERANCE_M = 0.003
_ROTATION_TOLERANCE_RAD = 0.025
_GRIPPER_TOLERANCE_RAD = 0.1
_SETTLED_SPEED_RAD_S = 0.08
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
_PATH_TRACKING_LIMIT_RAD = 0.12
_FEEDBACK_INTERVAL_S = 0.05
_MAX_SAMPLE_GAP_S = 0.2
_SETTLE_TIMEOUT_S = 4.0
HOME_TOLERANCE_RAD = 0.015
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
) -> bool:
    measured_rotation = Rotation.from_quat(state["tcp_quaternion_xyzw"])
    return (
        np.linalg.norm(np.asarray(state["tcp_xyz_m"]) - xyz) <= position_tolerance_m
        and (rotation * measured_rotation.inv()).magnitude() <= _ROTATION_TOLERANCE_RAD
    )


def _stationary(state: dict[str, Any]) -> bool:
    return max(map(abs, state["joint_velocities_rad_s"])) <= _SETTLED_SPEED_RAD_S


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
    workspace_center=None,
    workspace_radius=None,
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
    if workspace_radius is not None:
        center = tcp[0] if workspace_center is None else workspace_center
        if np.max(np.linalg.norm(tcp - center, axis=1)) > workspace_radius:
            raise ValueError("Joint home path exceeds the configured workspace radius")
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
        "already_home": travel <= HOME_TOLERANCE_RAD,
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
        max_step_m: float = DEFAULT_MAX_STEP_M,
        min_step_m: float = 0.0,
        workspace_radius_m: float | None = None,
        limit_workspace: bool = True,
        max_rotation_rad: float = DEFAULT_MAX_ROTATION_RAD,
    ) -> None:
        if not 0 < max_step_m <= MAX_STEP_M:
            raise ValueError(f"max_step_m must be in (0, {MAX_STEP_M}]")
        if not 0 <= min_step_m <= max_step_m:
            raise ValueError("min_step_m must be between zero and max_step_m")
        self._min_step_m = min_step_m
        self._max_step_m = max_step_m
        if not limit_workspace and workspace_radius_m is not None:
            raise ValueError("workspace radius requires workspace limiting")
        if limit_workspace and workspace_radius_m is None:
            workspace_radius_m = max(_WORKSPACE_RADIUS_M, min(max_step_m, 0.05))
        if (
            workspace_radius_m is not None
            and not 0 < workspace_radius_m <= MAX_WORKSPACE_RADIUS_M
        ):
            raise ValueError(
                f"workspace_radius_m must be in (0, {MAX_WORKSPACE_RADIUS_M}]"
            )
        self._workspace_radius_m = workspace_radius_m
        if not 0 < max_rotation_rad <= MAX_ROTATION_RAD:
            raise ValueError(f"max_rotation_rad must be in (0, {MAX_ROTATION_RAD}]")
        self._max_rotation_rad = max_rotation_rad
        self._arm = arm
        self._kinematics = kinematics
        self._anchor: np.ndarray | None = None
        self._token = uuid4().hex
        self._blocked: str | None = None
        self.cancel_event = Event()

    def limits(self) -> dict[str, float]:
        return {
            "min_step_m": self._min_step_m,
            "max_step_m": self._max_step_m,
            **(
                {"workspace_radius_m": self._workspace_radius_m}
                if self._workspace_radius_m is not None
                else {}
            ),
            "max_rotation_rad": self._max_rotation_rad,
            "nominal_joint_speed_rad_s": _NOMINAL_JOINT_SPEED_RAD_S,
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
            workspace_center=self._anchor,
            workspace_radius=self._workspace_radius_m,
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
        if np.max(np.abs(start - expected_start)) > 0.010:
            return self._report("start_changed_since_preview", False, before)
        plan = self._home_plan(before, home, speed_scale, table_from_base, tool_offset)
        if plan["already_home"]:
            return self._report("completed", False, before)
        target = np.asarray(home)
        duration = plan["duration_s"]
        if self._workspace_radius_m is not None and self._anchor is None:
            self._anchor = np.asarray(before["tcp_xyz_m"])
        return self._execute(
            lambda: self._arm.command_joint_position(target, duration),
            lambda state: (
                np.max(np.abs(np.asarray(state["joint_positions_rad"]) - target))
                <= HOME_TOLERANCE_RAD
            ),
            duration_s=duration,
        )

    @validate_call(config=ConfigDict(strict=True))
    def move_delta(self, *, token: str, dxyz: Position) -> dict[str, Any]:
        """Translate the measured TCP while preserving its orientation."""
        delta = np.asarray(dxyz)
        distance = float(np.linalg.norm(delta))
        if distance <= _DIRECT_DELTA_MAX_M + 1e-9:
            return self._move_short_delta(token, delta)
        before = self._before_command(token)
        if distance > self._max_step_m + 1e-9:
            return self._report("outside_motion_envelope", False, before)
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
    ) -> dict[str, Any]:
        """Stream a checked pose or try the tool-center midpoint after IK rejection."""
        before = self._before_command(token)
        plan = self._plan_interpolated_pose(before, xyz, quaternion_xyzw)
        if plan["status"] != "ik_rejected" or tool_offset is None:
            return self._execute_cartesian_path(before, plan)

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
        # Leave margin for the IK residual when checking the next absolute knot.
        # Keep the IK knots dense even when the public move limit is larger.
        knot_step = min(self._max_step_m, _INTERPOLATED_POSE_MAX_KNOT_STEP_M)
        steps = max(
            1,
            ceil(distance / (0.85 * knot_step)),
            ceil(angle / (0.75 * self._max_rotation_rad)),
        )
        if distance > _PATH_TCP_SPEED_M_S * _PATH_MAX_DURATION_S:
            return {
                "status": "path_duration_limit",
                "error": "Translation alone exceeds the trajectory time budget; choose a clearance waypoint",
            }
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
        anchor = origin if self._anchor is None else self._anchor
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
            segment = self.plan_motion(
                state,
                target,
                rotation.as_quat(),
                relative=False,
                allow_short_translation=interpolated,
                workspace_anchor=anchor,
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
            or (
                self._workspace_radius_m is not None
                and np.max(np.linalg.norm(tcp[:, :3] - anchor, axis=1))
                > self._workspace_radius_m + 1e-9
            )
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

    def _execute_cartesian_path(self, before, plan):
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
            > 0.004
        ):
            return self._report("start_changed_after_path_check", False, fresh)
        if self._workspace_radius_m is not None and self._anchor is None:
            self._anchor = np.asarray(before["tcp_xyz_m"])
        duration = plan["duration_s"]
        return self._execute(
            lambda: self._stream_path(plan),
            lambda state: _pose_matches(
                state,
                plan["xyz"],
                plan["rotation"],
                position_tolerance_m=_TCP_COMPLETION_TOLERANCE_M,
            ),
            duration_s=duration,
            settle_window_s=_TCP_SETTLE_WINDOW_S,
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
            expected = curve(_path_phase(elapsed, cruise_time, ramp) / speed_scale)
            if (
                monotonic() - started - elapsed > 2 * _PATH_COMMAND_INTERVAL_S
                or np.max(np.abs(joints - expected)) > _PATH_TRACKING_LIMIT_RAD
            ):
                self._arm.command_joint_position(joints, _PATH_COMMAND_INTERVAL_S)
                raise RuntimeError(
                    "ARX5 path timing or joint tracking exceeded its bound"
                )
            # Stream a short look-ahead target before the preceding segment settles.
            horizon = min(_PATH_LOOKAHEAD_S, duration - elapsed)
            phase = _path_phase(elapsed + horizon, cruise_time, ramp)
            self._check_cancel()
            self._arm.command_joint_position(curve(phase / speed_scale), horizon)

    @validate_call(config=ConfigDict(strict=True))
    def set_gripper(
        self, *, token: str, mode: Literal["open", "close"]
    ) -> dict[str, Any]:
        """Command one gripper endpoint while checking that the arm stays put."""
        before = self._before_command(token)
        target = self._arm.gripper_open if mode == "open" else self._arm.gripper_closed
        xyz = np.asarray(before["tcp_xyz_m"])
        rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])

        def reached(state: dict[str, Any]) -> bool:
            return abs(
                state["gripper_position_rad"] - target
            ) <= _GRIPPER_TOLERANCE_RAD and _pose_matches(state, xyz, rotation)

        return self._execute(
            lambda: self._arm.command_gripper(np.array([target])), reached, gripper=True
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

    def _move_short_delta(self, token: str, delta: np.ndarray) -> dict[str, Any]:
        before = self._before_command(token)
        plan = self.plan_motion(before, delta, None, relative=True)
        if plan["status"] != "prepared":
            return self._report(plan["status"], False, before)
        planned = plan["goal_joints"]
        goal_xyz = plan["goal_xyz"]
        goal_rotation = plan["goal_rotation"]
        duration = plan["duration_s"]
        return self._execute(
            lambda: self._arm.command_joint_position(planned, duration),
            lambda state: _pose_matches(
                state,
                goal_xyz,
                goal_rotation,
                position_tolerance_m=_TCP_COMPLETION_TOLERANCE_M,
            ),
            duration_s=duration,
            settle_window_s=_TCP_SETTLE_WINDOW_S,
        )

    def plan_motion(
        self,
        before,
        xyz,
        quaternion,
        *,
        relative,
        allow_short_translation=False,
        workspace_anchor=None,
    ):
        """Plan from a measured snapshot without changing controller state."""
        if not _stationary(before):
            return {"status": "arm_moving"}
        current_xyz = np.asarray(before["tcp_xyz_m"])
        current_rotation = Rotation.from_quat(before["tcp_quaternion_xyzw"])
        goal_xyz = current_xyz + xyz if relative else xyz
        goal_rotation = (
            current_rotation if quaternion is None else Rotation.from_quat(quaternion)
        )
        distance = float(np.linalg.norm(goal_xyz - current_xyz))
        if not allow_short_translation and distance < self._min_step_m - 1e-9:
            return {"status": "below_minimum_translation"}
        radius = self._workspace_radius_m
        anchor = self._anchor if workspace_anchor is None else workspace_anchor
        if anchor is None:
            anchor = current_xyz
        if (
            distance > self._max_step_m + 1e-9
            or (goal_rotation * current_rotation.inv()).magnitude()
            > self._max_rotation_rad + 1e-9
        ):
            return {"status": "outside_motion_envelope"}
        if radius is not None and np.linalg.norm(goal_xyz - anchor) > radius + 1e-9:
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
            or np.linalg.norm(start_pose[:3] - current_xyz) > _POSE_TOLERANCE_M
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
        if (
            radius is not None
            and np.max(np.linalg.norm(path[:, :3] - anchor, axis=1)) > radius + 1e-9
        ):
            return {"status": "outside_motion_envelope"}
        duration = max(
            _MOVE_DURATION_S,
            _MOVE_DURATION_S * distance / DEFAULT_MAX_STEP_M,
            joint_travel / _NOMINAL_JOINT_SPEED_RAD_S,
        )
        return {
            "status": "prepared",
            "start_joints": joints,
            "goal_joints": planned,
            "goal_xyz": goal_xyz,
            "goal_rotation": goal_rotation,
            "duration_s": duration,
        }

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
        command: Callable[[], None],
        reached: Callable[[dict[str, Any]], bool],
        *,
        duration_s: float = 0.0,
        settle_window_s: float = _SETTLE_WINDOW_S,
        gripper: bool = False,
    ) -> dict[str, Any]:
        # Invalidate the token before dispatch so a lost reply cannot replay a command.
        self._token = uuid4().hex
        earliest = monotonic() + duration_s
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

        try:
            settled, feedback = self._wait_for_settle(
                reached, earliest, settle_window_s=settle_window_s
            )
        except _OperatorStop:
            return self._hold_after_cancel(gripper=gripper)
        except Exception as error:
            self._blocked = "execution_unknown"
            return self._report("execution_unknown", True, error=str(error))
        if settled:
            return self._report("completed", True, feedback)
        self._blocked = "not_reached"
        return self._report("not_reached", True, feedback)

    def _wait_for_settle(
        self,
        reached: Callable[[dict[str, Any]], bool],
        earliest: float,
        *,
        settle_window_s: float = _SETTLE_WINDOW_S,
        check_cancel: bool = True,
    ) -> tuple[bool, dict[str, Any] | None]:
        stable_since = previous = None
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
            if stamp < earliest or not (_stationary(feedback) and reached(feedback)):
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
