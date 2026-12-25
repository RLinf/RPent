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

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionThresholds:
    """Shared controller and feedback verification limits."""

    home_rad: float = 0.015
    home_recheck_deg: float = 2.0
    cartesian_m: float = 0.003
    rotation_rad: float = 0.025
    final_tcp_m: float = 0.005
    final_j6_m: float = 0.005
    replan_position_m: float = 0.012
    final_angle_deg: float = 3.0
    model_feedback_m: float = 0.0015
    min_step_m: float = 0.002
    gripper_endpoint_rad: float = 0.1
    gripper_plateau_rad: float = 0.01
    path_start_rad: float = 0.004
    home_start_rad: float = 0.01
    stationary_rad_s: float = 0.08
    plateau_m: float = 0.00025
    plateau_rad: float = 0.002
    tracking_rad: float = 0.12


BASELINE = MotionThresholds()


def contact_candidate(
    opening: float, before: float, opened: float, closed: float
) -> bool:
    """Match the existing close recheck travel and interior opening limits."""
    return (
        closed + BASELINE.gripper_endpoint_rad < opening < opened - 0.30
        and before - opening >= 0.15
    )
