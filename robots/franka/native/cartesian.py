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

DEFAULT_DURATION_S = 5.0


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
    """Check controller mode and measured joint velocities."""
    return raw.robot_mode == idle_mode and np.all(np.abs(raw.dq) <= 0.01)


def require_stationary(raw: Any, idle_mode: Any) -> None:
    """Require an idle, stationary controller before motion."""
    if not is_stationary(raw, idle_mode):
        raise RuntimeError("FR3 is not idle and stationary")


def wait_for_stationary(
    robot: Any, check: Callable[[Any], None], idle_mode: Any
) -> Any:
    """Confirm the measured endpoint before acknowledging the trajectory."""
    deadline = time.monotonic() + 0.5
    while True:
        state = robot.state
        check(state)
        if is_stationary(state, idle_mode):
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"FR3 is not idle and stationary after 0.5 s: "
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
                    wait_for_stationary(robot, lambda _: None, idle_mode)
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


def move_cartesian(
    arm: Any,
    command: np.ndarray,
    duration_s: float,
    check: Callable[[Any], None],
    *,
    motion_log: Path | None = None,
) -> Any:
    """Execute one absolute controller-frame Cartesian trajectory."""
    api = arm._franky
    dynamics = api.RelativeDynamicsFactor(dynamics_factor(duration_s))
    motion = api.CartesianMotion(
        api.CartesianState(api.RobotPose(api.Affine(command))),
        api.ReferenceType.Absolute,
        dynamics,
    )

    def execute(check_state):
        return run_native(
            arm._robot,
            motion,
            check_state,
            api.RobotMode.Idle,
            observer_stop_motion=lambda: api.CartesianStopMotion(dynamics),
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
