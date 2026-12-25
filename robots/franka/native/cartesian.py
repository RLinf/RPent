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

"""Native FR3 Cartesian motion and monitored stop handling."""

import signal
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

START_HOLD_MS = 20
DEFAULT_DURATION_S = 5.0
DEFAULT_STATIONARY_TIMEOUT_S = 2.0
OBSERVER_STOP_MIN_DYNAMICS = 0.15
# Decoupled (velocity, acceleration, jerk) relative dynamics ratios to prevent
# grasp-breakaway slip and FR3 joint-jerk (9000 rad/s^3) reflex faults.
DEFAULT_ACCEL_TO_VEL_RATIO = 0.6
DEFAULT_JERK_TO_VEL_RATIO = 0.35
HOLDING_DYNAMICS_SCALE = 0.70


class ObserverStop(InterruptedError):
    """A stop was requested for this active Cartesian trajectory."""


def joint_bounds(config: dict[str, Any]) -> np.ndarray:
    """Read the seven joint position intervals from the configured URDF."""
    model = ET.parse(config["robot_urdf"]).getroot()
    limits = {
        joint.attrib["name"]: joint.find("limit") for joint in model.findall("joint")
    }
    bounds = []
    for index in range(7):
        candidates = [
            value
            for name, value in limits.items()
            if name
            in {f"joint{index + 1}", f"fr3_joint{index + 1}", f"panda_joint{index + 1}"}
        ]
        if len(candidates) != 1 or candidates[0] is None:
            raise ValueError("Cannot identify actual FR3 joint limits")
        bounds.append(
            [
                float(candidates[0].attrib["lower"]),
                float(candidates[0].attrib["upper"]),
            ]
        )
    bounds = np.asarray(bounds)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid controller URDF joint position limits")
    return bounds


def dynamics_factor(duration_s: float) -> float:
    """Map the requested duration to relative Franky dynamics."""
    if (
        not isinstance(duration_s, (int, float, np.number))
        or isinstance(duration_s, bool)
        or not np.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("duration_s must be finite and positive")
    return min(0.1, 0.25 / duration_s)


def is_stationary(raw: Any, idle_mode: Any) -> bool:
    """Check whether the controller reports idle mode."""
    return raw.robot_mode == idle_mode


def require_stationary(raw: Any, idle_mode: Any) -> None:
    """Require the controller to report idle mode before motion."""
    if not is_stationary(raw, idle_mode):
        raise RuntimeError("FR3 is not idle")


def wait_for_stationary(
    robot: Any,
    check: Callable[[Any], None],
    idle_mode: Any,
    *,
    timeout_s: float = DEFAULT_STATIONARY_TIMEOUT_S,
) -> Any:
    """Confirm the measured endpoint before acknowledging the trajectory."""
    deadline = time.monotonic() + timeout_s
    while True:
        state = robot.state
        check(state)
        if is_stationary(state, idle_mode):
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"FR3 is not idle after {timeout_s:g} s: "
                f"mode={state.robot_mode}, dq_rad_s={list(state.dq)}"
            )
        time.sleep(min(0.01, remaining))


def run_native(
    robot: Any,
    motion: Any,
    check: Callable[[Any], None],
    idle_mode: Any,
    *,
    observer_stop_motion: Callable[[], Any] | None = None,
) -> Any:
    """One native trajectory. Timed joins allow cancellation and state checks."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Motion interrupted by signal {signum}")

    start = robot.state
    check(start)
    require_stationary(start, idle_mode)
    handlers = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                handlers[sig] = signal.signal(sig, interrupt)
        try:
            robot.move(motion, asynchronous=True)
            while not robot.join_motion(0.02):
                check(robot.state)
            return wait_for_stationary(robot, check, idle_mode)
        except BaseException as cause:
            try:
                if robot.is_in_control:
                    if (
                        isinstance(cause, ObserverStop)
                        and observer_stop_motion is not None
                    ):
                        robot.move(observer_stop_motion(), asynchronous=True)
                    else:
                        robot.stop()
                    robot.join_motion()
                if isinstance(cause, ObserverStop):
                    wait_for_stationary(
                        robot,
                        lambda _: None,
                        idle_mode,
                        timeout_s=DEFAULT_STATIONARY_TIMEOUT_S,
                    )
            except Exception as stop_error:
                if isinstance(cause, ObserverStop):
                    raise RuntimeError(
                        f"Franky could not confirm observer stop: {type(stop_error).__name__}: {stop_error}"
                    ) from stop_error
                raise RuntimeError(f"Franky stop/join failed: {stop_error}") from cause
            raise
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


def make_relative_dynamics(
    api: Any,
    vel_factor: float,
    *,
    accel_factor: float | None = None,
    jerk_factor: float | None = None,
) -> Any:
    """Build a Franky RelativeDynamicsFactor with decoupled vel/acc/jerk when supported."""
    vel = float(vel_factor)
    acc = (
        vel * DEFAULT_ACCEL_TO_VEL_RATIO
        if accel_factor is None
        else float(accel_factor)
    )
    jerk = (
        vel * DEFAULT_JERK_TO_VEL_RATIO if jerk_factor is None else float(jerk_factor)
    )
    try:
        return api.RelativeDynamicsFactor(vel, acc, jerk)
    except TypeError:
        return api.RelativeDynamicsFactor(vel)


def move_cartesian(
    arm: Any,
    command: np.ndarray,
    duration_s: float,
    check: Callable[[Any], None],
    *,
    motion_log: Path | None = None,
    holding: bool = False,
) -> Any:
    """Execute one absolute controller-frame Cartesian trajectory."""
    api = arm._franky
    motion_vel = dynamics_factor(duration_s) * (
        HOLDING_DYNAMICS_SCALE if holding else 1.0
    )
    dynamics = make_relative_dynamics(api, motion_vel)
    stop_vel = max(motion_vel, OBSERVER_STOP_MIN_DYNAMICS)
    stop_dynamics = make_relative_dynamics(
        api, stop_vel, accel_factor=stop_vel, jerk_factor=stop_vel
    )
    # Keep the initial setpoint constant while FCI starts accepting commands.
    # A relative identity holds the current pose within the same native motion.
    start = api.CartesianState(api.RobotPose(api.Affine(np.eye(4))))
    target = api.CartesianState(api.RobotPose(api.Affine(command)))
    motion = api.CartesianWaypointMotion(
        [
            api.CartesianWaypoint(
                start,
                api.ReferenceType.Relative,
                hold_target_duration=api.Duration(START_HOLD_MS),
            ),
            api.CartesianWaypoint(target, api.ReferenceType.Absolute),
        ],
        relative_dynamics_factor=dynamics,
    )

    def execute(check_state):
        return run_native(
            arm._robot,
            motion,
            check_state,
            api.RobotMode.Idle,
            observer_stop_motion=lambda: api.CartesianStopMotion(stop_dynamics),
        )

    if motion_log is None:
        return execute(check)

    from .fault_trace import MotionTrace

    trace = MotionTrace(motion_log, arm._robot.fci_hostname)

    def checked_state(raw):
        trace.observe(raw)
        check(raw)

    try:
        result = execute(checked_state)
    except Exception as exc:
        # Native control has stopped before any disk I/O.
        trace.write(exc, arm._robot)
        raise
    else:
        trace.write(None, arm._robot)
        return result
    finally:
        trace.close()
