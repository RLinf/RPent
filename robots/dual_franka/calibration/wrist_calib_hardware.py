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

"""One active wrist camera and arm for fixed-board eye-in-hand acquisition."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import numpy as np

if __package__:
    from .common import check_camera, check_state, delta, rigid_transform, transform
else:
    from common import check_camera, check_state, delta, rigid_transform, transform

# Distances are metres, angles are radians. Bounds apply to the measured EE,
# not every point on the arm, camera mount, fingers or calibration board.
ANCHOR_RADIUS_M = 0.055
ANCHOR_ANGLE_RAD = np.deg2rad(24)
MIN_WRIST_SPACING_M = 0.30
MIN_EE_BASE_Z_M = 0.15
MAX_LEG_M = 0.08
MAX_LEG_RAD = np.deg2rad(30)
POSITION_TOL_M = 0.003
ANGLE_TOL_RAD = np.deg2rad(1)
MAX_APPROACH_XY_M = 0.35
MAX_APPROACH_LIFT_M = 0.25
TRANSIT_LEG_M = 0.045
TRANSIT_CORRIDOR_M = 0.005


def _robot_record(robot: Any, state: Any) -> dict:
    """Match the libfranka reader's column-major JSON representation."""
    return {
        "host_time_s": time.time(),
        "robot_time_ms": state.time.to_msec(),
        "robot_mode": int(state.robot_mode),
        "has_errors": bool(robot.has_errors),
        **{
            key: np.asarray(getattr(state, key).matrix).ravel(order="F").tolist()
            for key in ("O_T_EE", "F_T_EE", "EE_T_K")
        },
        "q": np.asarray(state.q).reshape(7).tolist(),
        "dq": np.asarray(state.dq).reshape(7).tolist(),
    }


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    leg = b - a
    denom = np.dot(leg, leg)
    t = np.clip(np.dot(point - a, leg) / denom, 0, 1) if denom > 0 else 0.0
    return float(np.linalg.norm(point - a - t * leg))


class _ColorCamera:
    def __init__(self, serial: str) -> None:
        self.serial = serial
        self._last_frame = -1

    def __enter__(self) -> _ColorCamera:
        import pyrealsense2 as rs

        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)
        try:
            if (
                profile.get_device().get_info(rs.camera_info.serial_number)
                != self.serial
            ):
                raise RuntimeError("RealSense opened an unexpected serial number")
            # Allow auto-exposure to settle before any robot-image-robot bracket.
            for _ in range(12):
                self._next_frame()
        except BaseException:
            self._pipeline.stop()
            raise
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._pipeline.stop()

    def _next_frame(self) -> Any:
        frame = self._pipeline.wait_for_frames(3000).get_color_frame()
        if not frame:
            raise RuntimeError("No color frame from camera")
        number = frame.get_frame_number()
        if number <= self._last_frame:
            raise RuntimeError("Color camera returned an old or restarted frame")
        self._last_frame = number
        return frame

    def capture(self) -> tuple[np.ndarray, dict]:
        """Return a fresh native BGR8 frame and its color optical intrinsics."""
        # The first unread set can predate the opening robot state. Sample
        # two frame intervals later, even if the controller just moved.
        for _ in range(3):
            frame = self._next_frame()
        received = time.time()
        k = frame.profile.as_video_stream_profile().get_intrinsics()
        camera = {
            "serial": self.serial,
            "host_received_s": received,
            "frame_number": self._last_frame,
            "camera_timestamp_ms": frame.get_timestamp(),
            "timestamp_domain": str(frame.get_frame_timestamp_domain()),
            "width": k.width,
            "height": k.height,
            "K": [[k.fx, 0.0, k.ppx], [0.0, k.fy, k.ppy], [0.0, 0.0, 1.0]],
            "distortion_model": str(k.model),
            "distortion": list(k.coeffs),
        }
        try:
            check_camera(camera, camera)
        except ValueError as exc:
            raise RuntimeError(f"Invalid color camera metadata: {exc}") from exc
        return np.asanyarray(frame.get_data()).copy(), camera


def capture_base(rig: dict) -> tuple[np.ndarray, dict]:
    """Open only the overhead color camera and release it after one fresh capture."""
    serial = str(rig["cameras"]["observation"]["base"][0]["serial"])
    with _ColorCamera(serial) as camera:
        return camera.capture()


class WristHardware:
    """Own both RLinf arm claims but command only the selected side, with no reset.

    Use successive contexts for the two arms. The second robot connection
    monitors its resting pose during each move. The caller must clear the
    swept volume of both robot links and tooling before authorizing motion.
    """

    def __init__(self, rig: dict, arm: str) -> None:
        if arm not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        self.arm = arm
        self.other = "right" if arm == "left" else "left"
        self.ips = {s: rig["robot"]["arms"][s]["ip"] for s in ("left", "right")}
        if self.ips["left"] == self.ips["right"]:
            raise ValueError("Left and right arms must have distinct FCI addresses")
        cameras = rig["cameras"]["observation"]
        self.serial = str(cameras[f"{arm}_wrist"][0]["serial"])
        if self.serial == str(cameras[f"{self.other}_wrist"][0]["serial"]):
            raise ValueError("Wrist cameras must have distinct serial numbers")
        self._right_from_left = rigid_transform(
            rig["perception"]["base_frames"]["T_right_base_left_base"]["matrix"]
        )
        ws = rig["workspace"]
        idx = ("left", "right").index(arm)
        self._low = np.asarray(ws["ee_pose_limit_min"][idx][:3], dtype=float)
        self._high = np.asarray(ws["ee_pose_limit_max"][idx][:3], dtype=float)
        if not np.all(np.isfinite([self._low, self._high])) or not np.all(
            self._low < self._high
        ):
            raise ValueError("Invalid rig XYZ workspace bounds")
        self._robots: dict[str, Any] = {}
        self._stack = ExitStack()
        self._moving = False
        self._faulted = False
        self._route: list[np.ndarray] = []

    def __enter__(self) -> WristHardware:
        import franky
        from rlinf.robotics.parts.claims import DeviceClaim

        self._franky = franky
        try:
            for ip in sorted(self.ips.values()):
                self._stack.enter_context(
                    DeviceClaim(f"franky-arm:{ip}", "WristCalibration")
                )
            # Opening the explicit stream and FCI sessions may be refused by
            # another owner. Never stop other processes or recover a reflex.
            self._camera = self._stack.enter_context(_ColorCamera(self.serial))
            self._stack.callback(self._robots.clear)
            for side in (self.other, self.arm):
                self._robots[side] = franky.Robot(
                    self.ips[side],
                    relative_dynamics_factor=0.025,
                    realtime_config=franky.RealtimeConfig.Enforce,
                )
            self._home = transform(self.read_state())
            self._anchor = self._home.copy()
            passive = self._idle_state(self.other)
            self._passive_pose = transform(passive)
            self._passive_q = np.asarray(passive["q"])
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, *_exc: Any) -> None:
        try:
            if self._moving:
                self._stop()
        finally:
            self._stack.close()

    @property
    def anchor(self) -> np.ndarray:
        """Measured sampling origin in the active arm base, updated after approach."""
        return self._anchor.copy()

    def _state(self, side: str) -> dict:
        robot = self._robots[side]
        return _robot_record(robot, robot.state)

    def _idle_state(self, side: str) -> dict:
        state = self._state(side)
        try:
            check_state(state)
        except ValueError as exc:
            raise RuntimeError(
                f"{side} state unsuitable for acquisition: {exc}"
            ) from exc
        return state

    def read_state(self) -> dict:
        """Read the active arm and reject non-idle or moving acquisition poses."""
        return self._idle_state(self.arm)

    def capture(self) -> tuple[np.ndarray, dict]:
        """Read a fresh BGR frame from the selected wrist."""
        return self._camera.capture()

    def _right_xyz(self, side: str, pose: np.ndarray) -> np.ndarray:
        return (self._right_from_left @ pose if side == "left" else pose)[:3, 3]

    def _check_workspace(self, pose: np.ndarray) -> None:
        xyz = pose[:3, 3]
        if (
            np.any(xyz < self._low)
            or np.any(xyz > self._high)
            or xyz[2] < MIN_EE_BASE_Z_M
        ):
            raise ValueError(f"{self.arm} EE outside calibration workspace: {xyz}")

    def _check_envelope(
        self, pose: np.ndarray, center: np.ndarray, pos_tol: float, ang_tol: float
    ) -> None:
        self._check_workspace(pose)
        distance, angle = delta(pose, center)
        if distance > ANCHOR_RADIUS_M + pos_tol or angle > ANCHOR_ANGLE_RAD + ang_tol:
            raise ValueError(
                f"{self.arm} EE exceeds calibration envelope about initial pose"
            )

    def _check_spacing(
        self, start: np.ndarray, end: np.ndarray, passive: np.ndarray
    ) -> None:
        a = self._right_xyz(self.arm, start)
        b = self._right_xyz(self.arm, end)
        other = self._right_xyz(self.other, passive)
        if _segment_distance(other, a, b) < MIN_WRIST_SPACING_M:
            raise ValueError(
                "Calibration segment approaches the parked wrist within 0.30 m"
            )

    def validate_target(self, target: np.ndarray) -> None:
        """Validate a sampling candidate about the current sampling origin."""
        self.validate_sampling_target(self._anchor, target)

    def validate_sampling_target(self, center: np.ndarray, target: np.ndarray) -> None:
        """Validate a prospective sampling target without moving or reading devices."""
        center = rigid_transform(center)
        target = rigid_transform(target)
        self._check_workspace(center)
        self._check_envelope(target, center, 1e-9, 1e-9)
        self._check_spacing(center, target, self._passive_pose)

    def _check_transit(self, pose: np.ndarray, pos_tol: float, ang_tol: float) -> None:
        self._check_workspace(pose)
        shift = pose[:3, 3] - self._home[:3, 3]
        _, angle = delta(self._home, pose)
        if (
            np.linalg.norm(shift[:2]) > MAX_APPROACH_XY_M + pos_tol
            or not -pos_tol <= shift[2] <= MAX_APPROACH_LIFT_M + pos_tol
            or angle > ang_tol
        ):
            raise ValueError(
                "Transit pose exceeds home-relative travel or orientation limits"
            )

    def plan_approach(self, observation_pose: np.ndarray) -> list[np.ndarray]:
        """Plan an upright transit in base coordinates, including home and observation poses.

        Keep the home orientation. Ascend over the initial wrist location, translate
        horizontally at clearance height, then descend over the observation location.
        This static check uses the parked wrist pose captured on entering the context.
        """
        target = rigid_transform(observation_pose)
        self._check_transit(target, 1e-9, 1e-7)
        self._check_transit(self._home, 1e-9, 1e-7)
        self._check_spacing(self._home, self._home, self._passive_pose)
        route = [self._home.copy()]
        if np.linalg.norm(target[:3, 3] - self._home[:3, 3]) <= POSITION_TOL_M:
            return route
        max_z = min(self._high[2], self._home[2, 3] + MAX_APPROACH_LIFT_M)
        clearance_z = min(max(self._home[2, 3] + 0.060, target[2, 3] + 0.025), max_z)
        lateral = np.linalg.norm(target[:2, 3] - self._home[:2, 3])
        if lateral > POSITION_TOL_M and clearance_z < self._home[2, 3] + 0.05:
            raise ValueError(
                "Insufficient vertical clearance for horizontal wrist transit"
            )
        up = self._home[:3, 3].copy()
        up[2] = clearance_z
        across = target[:3, 3].copy()
        across[2] = clearance_z
        for destination in (up, across, target[:3, 3]):
            origin = route[-1][:3, 3].copy()
            displacement = destination - origin
            count = int(np.ceil(np.linalg.norm(displacement) / TRANSIT_LEG_M))
            for i in range(1, count + 1):
                pose = self._home.copy()
                pose[:3, 3] = origin + displacement * i / count
                self._check_transit(pose, 1e-9, 1e-7)
                self._check_spacing(route[-1], pose, self._passive_pose)
                route.append(pose)
        return route

    def _follow_route(self, route: list[np.ndarray]) -> None:
        for a, b in zip(route, route[1:]):

            def guard(pose: np.ndarray, end: np.ndarray) -> None:
                try:
                    rigid_transform(pose, "transit pose")
                    self._check_transit(pose, POSITION_TOL_M, ANGLE_TOL_RAD)
                    if (
                        _segment_distance(pose[:3, 3], a[:3, 3], b[:3, 3])
                        > TRANSIT_CORRIDOR_M
                    ):
                        raise ValueError(
                            "Wrist left the planned straight transit segment"
                        )
                    if np.linalg.norm(end[:3, 3] - pose[:3, 3]) > 0.05:
                        raise ValueError(
                            "Transit leg exceeds 50 mm from the measured pose"
                        )
                    self._check_spacing(pose, end, self._parked())
                except ValueError as exc:
                    raise RuntimeError(
                        f"Live transit outside guarded path: {exc}"
                    ) from exc

            self._move_leg(b, guard)

    def approach(self, observation_pose: np.ndarray) -> None:
        """Execute one approved transit from the original pose and set the sampling origin."""
        if self._faulted or self._route:
            raise RuntimeError(
                "Approach requires a healthy context at its original pose"
            )
        route = self.plan_approach(observation_pose)
        try:
            initial = transform(self.read_state())
            distance, angle = delta(self._home, initial)
            if distance > POSITION_TOL_M or angle > ANGLE_TOL_RAD:
                raise RuntimeError("Active wrist has moved away from the planned start")
            self._parked()
            self._follow_route(route)
            self._anchor = transform(self.read_state())
            self._route = route
        except BaseException:
            self._faulted = True
            raise

    def return_home(self) -> None:
        """Return via the saved route on explicit request after successful acquisition."""
        if self._faulted:
            raise RuntimeError("Return disabled after a failed calibration movement")
        try:
            self.move_to(self._anchor)
            self._follow_route(self._route[::-1])
            self._anchor = self._home.copy()
            self._route.clear()
        except BaseException:
            self._faulted = True
            raise

    def _parked(self) -> np.ndarray:
        state = self._idle_state(self.other)
        pose = transform(state)
        distance, angle = delta(pose, self._passive_pose)
        if (
            distance > POSITION_TOL_M
            or angle > ANGLE_TOL_RAD
            or np.max(np.abs(np.asarray(state["q"]) - self._passive_q)) > 0.025
        ):
            raise RuntimeError(f"Parked {self.other} arm moved during calibration")
        return pose

    def _stop(self) -> None:
        robot = self._robots[self.arm]
        try:
            if robot.is_in_control:
                robot.stop()
                try:
                    joined = robot.join_motion(timeout=3.0)
                except self._franky.ControlException:
                    # libfranka StopMove preempts the active motion thread.
                    if robot.is_in_control or int(robot.state.robot_mode) == 2:
                        raise
                    joined = True
                if not joined:
                    raise RuntimeError(
                        "Robot did not acknowledge stop; use the physical stop"
                    )
        finally:
            self._moving = False

    def _check_live_position(self, pose: np.ndarray, end: np.ndarray) -> None:
        try:
            rigid_transform(pose, "live wrist pose")
            self._check_envelope(pose, self._anchor, POSITION_TOL_M, ANGLE_TOL_RAD)
            self._check_spacing(pose, end, self._parked())
        except ValueError as exc:
            raise RuntimeError(f"Live pose violates calibration bounds: {exc}") from exc

    def move_to(self, target: np.ndarray) -> None:
        """Run one bounded absolute movement and verify the measured endpoint."""
        if self._faulted:
            raise RuntimeError("Motion disabled after a failed calibration movement")
        self.validate_target(target)
        try:
            self._move_leg(target, self._check_live_position)
        except BaseException:
            self._faulted = True
            raise

    def _move_leg(
        self, target: np.ndarray, guard: Callable[[np.ndarray, np.ndarray], None]
    ) -> None:
        robot = self._robots[self.arm]
        start_state = self.read_state()
        start = transform(start_state)
        guard(start, target)
        distance, angle = delta(start, target)
        if distance > MAX_LEG_M + POSITION_TOL_M or angle > MAX_LEG_RAD + ANGLE_TOL_RAD:
            raise ValueError("Calibration leg is too large; use an intermediate pose")
        if distance <= POSITION_TOL_M and angle <= ANGLE_TOL_RAD:
            return
        motion = self._franky.CartesianMotion(
            self._franky.Affine(target), self._franky.ReferenceType.Absolute
        )
        self._moving = True
        try:
            robot.move(motion, asynchronous=True)
            deadline = time.monotonic() + 20.0
            while not robot.join_motion(timeout=0.05):
                state = robot.state
                if int(state.robot_mode) not in (1, 2) or robot.has_errors:
                    raise RuntimeError(f"{self.arm} arm reported {state.robot_mode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{self.arm} calibration motion timed out")
                pose = np.asarray(state.O_T_EE.matrix)
                guard(pose, pose)
            self._moving = False
        except BaseException:
            self._stop()
            raise
        # Check the actual EE rather than the motion generator's commanded pose.
        deadline = time.monotonic() + 2.0
        while True:
            final = self._state(self.arm)
            if final["has_errors"] or final["robot_mode"] not in (1, 2):
                raise RuntimeError(f"Unexpected post-motion state on {self.arm}")
            if final["robot_mode"] == 1 and np.max(np.abs(final["dq"])) <= 0.015:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.arm} arm did not settle")
            time.sleep(0.04)
        try:
            check_state(final)
        except ValueError as exc:
            raise RuntimeError(f"Invalid post-motion state: {exc}") from exc
        measured = transform(final)
        guard(measured, measured)
        distance, angle = delta(measured, target)
        if distance > POSITION_TOL_M or angle > ANGLE_TOL_RAD:
            raise RuntimeError(
                f"{self.arm} missed target by {distance * 1000:.1f} mm, "
                f"{np.rad2deg(angle):.1f} deg"
            )
