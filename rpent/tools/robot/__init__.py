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

from rpent.tools.robot.action_model import (
    TOOLKIT_RESERVED_KEYS,
    ActionModelProvider,
    ActionModelRunResult,
    ActionModelStopReason,
    CheckCancelled,
    ChunkOutcome,
    PromptToolHook,
    ResultFormatter,
    default_format_result,
    no_prompt,
    optional_prompt,
    required_prompt,
    run_action_model,
    step_actions_with_cancel,
)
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
    "TOOLKIT_RESERVED_KEYS",
    "ActionModelProvider",
    "ActionModelRunResult",
    "ActionModelStopReason",
    "ArmDriver",
    "ArmSpec",
    "ArmTarget",
    "BoundedMotionDriver",
    "CalibratedFrame",
    "CheckCancelled",
    "ChunkOutcome",
    "CoordinatedArmDriver",
    "DiskSnapshotStore",
    "GripperDriver",
    "InMemoryObservationStore",
    "MotionToolProvider",
    "ObservationProvider",
    "ObservationSource",
    "ObservationToolProvider",
    "PoseArmDriver",
    "PromptToolHook",
    "ResultFormatter",
    "RobotSnapshot",
    "ServoConvergence",
    "ServoResult",
    "SnapshotStore",
    "StoredMask",
    "default_format_result",
    "no_prompt",
    "optional_prompt",
    "positive_finite",
    "required_prompt",
    "run_action_model",
    "servo_move_to",
    "snapshot_to_tool_result",
    "step_actions_with_cancel",
]
