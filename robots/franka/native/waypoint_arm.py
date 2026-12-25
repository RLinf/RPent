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

"""Franky owner shared by the single and dual RPent hardware services."""

from typing import Any

from rlinf.robotics.parts.arms.base import Arm
from rlinf.robotics.parts.arms.franky import FrankyArm


@Arm.register("rpent_franky")
class WaypointFrankyArm(FrankyArm):
    """Run either controller on one exclusive FCI connection."""

    def supports_waypoints(self) -> bool:
        """Check the loaded SDK without starting a controller."""
        return hasattr(self._franky, "ContinuousCartesianWaypointMotion")

    def get_native_state(
        self, pad: list[float], feedback: dict[str, Any]
    ) -> dict[str, Any]:
        """Read the measured TCP on the owner without starting a controller."""
        try:
            from robots.franka.native.cartesian import START_HOLD_MS
            from robots.franka.native.waypoint_motion import native_session

            with native_session(
                self, {"grasp_tcp_flange_xyz_m": pad}, feedback
            ) as native:
                return {
                    "ok": True,
                    "start_hold_ms": START_HOLD_MS,
                    "commanded_gap_compensation": hasattr(
                        self._franky, "ContinuousCartesianWaypointMotion"
                    ),
                    "f_t_ee": self._robot.state.F_T_EE.matrix.tolist(),
                    **native.get_robot_state(),
                }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def move_native_pose(
        self, request: dict[str, Any], feedback: dict[str, Any]
    ) -> dict[str, Any]:
        """Hand this worker's exclusive FCI session to the upstream native driver."""
        try:
            from robots.franka.native.waypoint_motion import (
                move_native_pose,
                native_session,
            )

            if not self.supports_waypoints():
                return {
                    "ok": False,
                    "error": "Build robots/franka/native/sdk/build.sh and restart the Franka RPC to load the local Franky extension.",
                }
            self._check_tracking_motion()
            self._stop_tracking_motion()
            self._stop_cart_tracking_motion()
            self._robot.join_motion()
            with native_session(self, request, feedback) as native:
                return move_native_pose(native, request)
        except Exception as exc:
            # Ray must never retry a controller command with an unknown outcome.
            self._controller_fault = f"Waypoint motion: {exc}"
            return {"controller_fault": self._controller_fault}
