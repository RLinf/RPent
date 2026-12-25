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

"""Capture Waypoint motion diagnostics without changing the upstream controller."""

from __future__ import annotations

import time
import traceback
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from robots.franka.native.fault_trace import motion_event
from rpent.utils.logging import get_logger

_LOG_ROOT = Path(__file__).resolve().parents[3] / "runs" / "native_motion"
_LOGGER = get_logger("rpent.franka.waypoint_trace")


class _TracedSDK:
    """Pass through Franky unchanged and observe the generated Cartesian commands."""

    def __init__(self, sdk: Any):
        self.sdk = sdk
        self.samples = deque(maxlen=4096)
        self.dynamics = None
        self.motion_type = None

    def __getattr__(self, name):
        return getattr(self.sdk, name)

    def CartesianWaypointMotion(self, *args, **kwargs):
        motion = self.sdk.CartesianWaypointMotion(*args, **kwargs)
        self.motion_type = type(motion).__name__
        factor = kwargs["relative_dynamics_factor"]
        self.dynamics = [factor.velocity, factor.acceleration, factor.jerk]
        # Franky dispatches this callback on its separate sequential executor.
        # Retain copies provided by the SDK. Convert them after motion stops.
        append = self.samples.append

        def observe(*sample):
            append(sample)

        motion.register_callback(observe)
        return motion

    def save_window(self, path: Path) -> int:
        rows = list(self.samples)
        if not rows:
            return 0
        raw, dt, relative, _, command = zip(*rows, strict=True)
        np.savez(
            path,
            time_ms=[s.time.to_msec() for s in raw],
            period_ms=[v.to_msec() for v in dt],
            relative_ms=[v.to_msec() for v in relative],
            success_rate=[s.control_command_success_rate for s in raw],
            command=np.array([c.O_T_EE for c in command])
            .reshape(-1, 4, 4)
            .transpose(0, 2, 1),
            commanded=[s.O_T_EE_c.matrix for s in raw],
            desired=[s.O_T_EE_d.matrix for s in raw],
            measured=[s.O_T_EE.matrix for s in raw],
            q=[s.q for s in raw],
            dq=[s.dq for s in raw],
            ddq_d=[s.ddq_d for s in raw],
            wrench=[s.K_F_ext_hat_K for s in raw],
            velocity=[s.O_dP_EE_c.linear for s in raw],
            desired_velocity=[s.O_dP_EE_d.linear for s in raw],
            desired_angular_velocity=[s.O_dP_EE_d.angular for s in raw],
            acceleration=[s.O_ddP_EE_c.linear for s in raw],
            angular_velocity=[s.O_dP_EE_c.angular for s in raw],
            angular_acceleration=[s.O_ddP_EE_c.angular for s in raw],
        )
        return len(rows)


@contextmanager
def trace_motion(arm: Any, request: dict, feedback: dict):
    """Store the error chain even if a second exception occurs during stop/join."""
    directory = (
        _LOG_ROOT / f"{time.strftime('%Y%m%d_%H%M%S')}_{arm._robot_ip}_{time.time_ns()}"
    )
    log = directory / "native_motion.jsonl"
    try:
        directory.mkdir(parents=True)
        motion_event(log, "request", request=request, gripper=feedback)
    except Exception:
        _LOGGER.exception("Could not create native motion trace")
        yield
        return
    sdk = _TracedSDK(arm._franky)
    old_log = arm.motion_log
    arm.motion_log, arm._franky = log, sdk
    try:
        yield
    except BaseException as exc:
        try:
            motion_event(
                log, "motion_error", error=str(exc), traceback=traceback.format_exc()
            )
        except Exception:
            _LOGGER.exception("Could not save native exception chain")
        raise
    finally:
        arm._franky, arm.motion_log = sdk.sdk, old_log
        try:
            count = sdk.save_window(directory / "cycles.npz")
            motion_event(
                log,
                "sdk_callbacks",
                samples=count,
                dynamics=sdk.dynamics,
                motion_type=sdk.motion_type,
            )
        except Exception:
            _LOGGER.exception("Could not save Franky callback samples")
