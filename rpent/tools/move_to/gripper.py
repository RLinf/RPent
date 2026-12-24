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

"""Signed commands for arms with a normalized gripper opening."""

from typing import Literal

Arm = Literal["left", "right"]


def signed_opening(command: float | Literal["hold"], previous: float) -> float:
    """Map -1 to open and +1 to closed. Zero and hold keep the caller's reference."""
    if command == "hold" or command == 0:
        return previous
    if not -1 <= command <= 1:
        raise ValueError(f"gripper must be in [-1, 1], got {command!r}")
    return (1.0 - command) / 2.0


def resolve_gripper_args(
    *,
    arm: Arm | None,
    default_arm: Arm,
    val: float | None,
    gripper: float | None,
    steps: int | None,
) -> tuple[Arm, int]:
    """Resolve native val or signed gripper defaults before platform step validation."""
    if (val is None) == (gripper is None):
        raise ValueError("supply exactly one of val and gripper")
    if val is not None and arm is None:
        raise ValueError("val requires an explicit arm")
    count = 5 if gripper is not None else 10
    return (default_arm if arm is None else arm), (count if steps is None else steps)
