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

"""ARX5 motion thresholds shared by the station and planner."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class MotionThresholds:
    home_rad: float = 0.015
    cartesian_m: float = 0.003
    rotation_rad: float = 0.025
    final_tcp_m: float = 0.005
    final_j6_m: float = 0.005
    final_angle_deg: float = 3.0
    model_feedback_m: float = 0.0015
    min_step_m: float = 0.002
    gripper_endpoint_rad: float = 0.1
    observation_m: float = 0.004
    observation_rad: float = 0.035
    path_start_rad: float = 0.004
    home_start_rad: float = 0.01
    stationary_rad_s: float = 0.08
    plateau_m: float = 0.00025
    plateau_rad: float = 0.002
    tracking_rad: float = 0.12
    lateness_s: float = 0.10

    def contact_candidate(
        self, opening: float, before: float, open_rad: float, closed_rad: float
    ) -> bool:
        """Check for closing travel ending between the two gripper endpoints."""
        return (
            closed_rad + self.gripper_endpoint_rad < opening < open_rad - 0.30
            and before - opening >= 0.15
        )


# A partial stop is checked against the commanded segment, never the endpoint.
REPLAN_PATH_M = 0.012
REPLAN_ROTATION_RAD = 0.15
GRIPPER_STABLE_RAD = 0.02
BASELINE = MotionThresholds()
# Retain the controller's arrival and plateau criteria during motion.
CARTESIAN = replace(BASELINE, rotation_rad=0.05, final_angle_deg=6.0)
# A stationary arm may resume at these limits. Arrival still requires BASELINE.
CARTESIAN_FINAL = replace(
    CARTESIAN, final_tcp_m=0.015, final_j6_m=0.015, final_angle_deg=18.0
)


def from_observation(observation: dict, *, cartesian: bool = False) -> MotionThresholds:
    """Use the wider recheck only when the serving controller advertises it."""
    limits = observation.get("motion_limits", {})
    if not cartesian:
        return BASELINE
    if (
        limits.get("final_tcp_m") == CARTESIAN_FINAL.final_tcp_m
        and limits.get("final_j6_m") == CARTESIAN_FINAL.final_j6_m
        and limits.get("final_angle_deg") == CARTESIAN_FINAL.final_angle_deg
    ):
        return CARTESIAN_FINAL
    if limits.get("final_angle_deg") == CARTESIAN.final_angle_deg:
        return CARTESIAN
    return BASELINE
