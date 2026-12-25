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

"""RLinf device adapters for native motion and checked Robotiq commands."""

import time
from pathlib import Path
from typing import Any

import numpy as np
from rlinf.robotics.parts.arms.franky import FrankyArm
from rlinf.robotics.parts.end_effectors import EndEffector
from rlinf.robotics.parts.end_effectors.grippers.robotiq import RobotiqGripper

from .cartesian import ObserverStop, move_cartesian


class NoRecoveryArm(FrankyArm):
    """Attach to an FR3 and propagate faults without automatic recovery."""

    def __init__(
        self,
        robot_ip: str,
        *,
        execution_bounds: np.ndarray,
        collision_settings: dict[str, float],
        motion_log: Path | None,
    ) -> None:
        super().__init__(robot_ip, realtime_config="enforce")
        self.execution_bounds = execution_bounds
        self.collision_settings = collision_settings
        self.motion_log = motion_log

    def _open(self):
        import franky

        self._claim.acquire()
        self._franky = franky
        try:
            self._robot = franky.Robot(
                self._robot_ip,
                **self.collision_settings,
                realtime_config=getattr(
                    franky.RealtimeConfig, self.REALTIME_CONFIGS[self._realtime_config]
                ),
            )
            # The prior control-session error must not block a new connection.
            # check_errors still checks the live controller's fault flags.
            self._tracking_error = None
            self.check_errors()
            return self._robot
        except BaseException:
            self._robot = None
            self._claim.release()
            raise

    def check_errors(self) -> None:
        """Raise when the controller reports an active fault."""
        self._check_tracking_motion()
        errors = self._robot.state.current_errors
        active = [
            name
            for name in dir(errors)
            if not name.startswith("_") and getattr(errors, name) is True
        ]
        if active:
            raise RuntimeError(
                "FR3 reports errors; no automatic recovery: " + ", ".join(active)
            )

    cancel_requested = None
    observer_stop_requested = None

    def check_motion_state(self, raw: Any) -> None:
        """Check measured joint bounds, controller faults and stop requests."""
        if self.cancel_requested is not None and self.cancel_requested():
            raise InterruptedError("Task cancelled during native motion")
        if raw.robot_mode not in (
            self._franky.RobotMode.Idle,
            self._franky.RobotMode.Move,
        ):
            raise RuntimeError(f"FR3 controller mode: {raw.robot_mode}")
        if (
            any(raw.joint_collision)
            or any(raw.cartesian_collision)
            or any(
                getattr(raw.current_errors, k) is True
                for k in dir(raw.current_errors)
                if not k.startswith("_")
            )
        ):
            raise RuntimeError(
                f"FR3 collision or controller fault: {raw.current_errors}"
            )
        q = np.asarray(raw.q)
        if not np.all(
            (self.execution_bounds[:, 0] <= q) & (q <= self.execution_bounds[:, 1])
        ):
            raise RuntimeError("Measured joint position outside FR3 URDF limits")
        if self.observer_stop_requested is not None and self.observer_stop_requested():
            raise ObserverStop("mid-ACT observer requested a controlled stop")

    def move_ee_motion(
        self, command: np.ndarray, duration_s: float, *, holding: bool = False
    ) -> Any:
        """Submit the target EE pose and return settled controller state."""
        return move_cartesian(
            self,
            command,
            duration_s,
            self.check_motion_state,
            motion_log=self.motion_log,
            holding=holding,
        )


@EndEffector.register("rpent_robotiq")
class ExistingRobotiq(RobotiqGripper):
    """Connect to a previously activated Robotiq gripper."""

    def _activate(self):
        self.checked_status()
        self._activated = True

    def read_feedback(self) -> dict[str, Any]:
        """Return serializable feedback to the arm owner."""
        try:
            return {"ok": True, **self.checked_status()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def checked_status(self) -> dict[str, int]:
        """Read a settled activation state and reject communication faults."""
        deadline = time.monotonic() + 0.5
        status = self._read_status()
        while (
            status
            and status["gACT"] == 1
            and status["gSTA"] == 3
            and status["fault"] == 9
        ):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Robotiq communication fault persisted during read-only warmup"
                )
            time.sleep(0.05)
            status = self._read_status()
        if (
            not status
            or status["gACT"] != 1
            or status["gSTA"] != 3
            or status["fault"] != 0
        ):
            raise RuntimeError(
                f"Robotiq not already active/fault-free: {status}; no reset or activation"
            )
        return status
