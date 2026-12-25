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

"""Shared ``move_to`` motion helpers (parallel-jaw symmetry and stall detection)."""

from __future__ import annotations

from rpent.tools.move_to.gripper_symmetry import (
    DEFAULT_APPROACH_AXIS,
    DEFAULT_FLIP_THRESHOLD_RAD,
    DEFAULT_TIE_MARGIN_RAD,
    DEFAULT_WRIST_SAFE_MARGIN_RAD,
    allow_parallel_jaw_flip,
    canonicalize_parallel_jaw_goal,
    flip_goal_about_axis,
    flip_goal_local_z_pi,
    min_parallel_jaw_orientation_error_rad,
    resolve_parallel_jaw_goal,
)
from rpent.tools.move_to.motion_stall import PlanarStallDetector, PoseStallDetector

__all__ = [
    "DEFAULT_APPROACH_AXIS",
    "DEFAULT_FLIP_THRESHOLD_RAD",
    "DEFAULT_TIE_MARGIN_RAD",
    "DEFAULT_WRIST_SAFE_MARGIN_RAD",
    "PlanarStallDetector",
    "PoseStallDetector",
    "allow_parallel_jaw_flip",
    "canonicalize_parallel_jaw_goal",
    "flip_goal_about_axis",
    "flip_goal_local_z_pi",
    "min_parallel_jaw_orientation_error_rad",
    "resolve_parallel_jaw_goal",
]
