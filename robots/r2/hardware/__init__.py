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

"""Robbyant R2 hardware connection, motion streaming, and URDF kinematics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robots.r2.hardware.r2 import (
        R2Connection,
        R2IKConfig,
        R2IKResult,
        R2KinematicsAdapter,
        R2RobotState,
        deferred_interrupts,
        get_r2_robot_description_xml,
        unlock_r2_robot,
    )

__all__ = [
    "R2Connection",
    "R2IKConfig",
    "R2IKResult",
    "R2KinematicsAdapter",
    "R2RobotState",
    "deferred_interrupts",
    "get_r2_robot_description_xml",
    "unlock_r2_robot",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from robots.r2.hardware import r2

        return getattr(r2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
