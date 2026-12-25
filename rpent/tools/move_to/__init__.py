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

"""Shared algorithms for robot-owned move_to tools."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rpent.tools.move_to.controller import (
        ServoConvergence,
        ServoResult,
        planned_move_to,
        servo_move_to,
    )

__all__ = ["ServoConvergence", "ServoResult", "planned_move_to", "servo_move_to"]


def __getattr__(name: str) -> Any:
    """Load the motion controller when a robot requests an algorithm."""
    if name in __all__:
        from rpent.tools.move_to import controller

        return getattr(controller, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
