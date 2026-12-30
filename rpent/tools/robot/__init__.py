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

"""Standard embodied robot tool providers, snapshot stores, and capability protocols."""

from __future__ import annotations

from rpent.tools.robot.capabilities import (
    ArmDriver,
    ArmSpec,
    BoundedMotionDriver,
    CoordinatedArmDriver,
    GripperDriver,
    ObservationProvider,
    ObservationSource,
    PoseArmDriver,
    RobotSnapshot,
    SnapshotStore,
    StoredMask,
)
from rpent.tools.robot.frame import CalibratedFrame
from rpent.tools.robot.motion import (
    MOTION_ACTION_CONTRACT,
    ArmTarget,
    MotionToolProvider,
    ServoConvergence,
    ServoResult,
    positive_finite,
    servo_move_to,
)
from rpent.tools.robot.observation import (
    ObservationToolProvider,
    snapshot_to_tool_result,
)
from rpent.tools.robot.store import (
    DiskSnapshotStore,
    InMemoryObservationStore,
)

__all__ = [
    "MOTION_ACTION_CONTRACT",
    "ArmDriver",
    "ArmSpec",
    "ArmTarget",
    "BoundedMotionDriver",
    "CalibratedFrame",
    "CoordinatedArmDriver",
    "DiskSnapshotStore",
    "GripperDriver",
    "InMemoryObservationStore",
    "MotionToolProvider",
    "ObservationProvider",
    "ObservationSource",
    "ObservationToolProvider",
    "PoseArmDriver",
    "RobotSnapshot",
    "ServoConvergence",
    "ServoResult",
    "SnapshotStore",
    "StoredMask",
    "positive_finite",
    "servo_move_to",
    "snapshot_to_tool_result",
]
