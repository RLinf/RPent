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

"""Adapt the RoboDojo gripper tool at its normal Toolkit registration."""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np

from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.toolkit import RoboDojoToolkit
from rpent.tools import ToolResult

GRIPPER_DESCRIPTION = (
    "Move one gripper toward val (0 closed, 1 open) over steps native action targets. "
    "Starts from the last requested/controller target, not measured opening. "
    "gripper_target is the requested target; verify grasp through images. "
    "After EE control, arm targets begin at measured joints."
)


def set_gripper_target(
    primitives: RoboDojoPrimitives,
    *,
    arm: Literal["left", "right"],
    val: float,
    steps: int = 10,
) -> ToolResult:
    """Interpolate the official controller target using the shared execution path."""
    if arm not in ("left", "right") or not np.isfinite(val) or not 0 <= val <= 1:
        raise ValueError("Invalid arm or gripper target")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    state_key = f"{arm}_gripper_target"
    state = primitives.env.get_motion_state()
    values = np.linspace(state[state_key], val, steps + 1)[1:]
    result = primitives._execute(
        [{"arm": arm, "gripper": float(value)} for value in values]
    )
    try:
        result["gripper_target"] = primitives.env.get_motion_state()[state_key]
    except Exception as exc:
        result["feedback_error"] = str(exc)
    return ToolResult(
        data=result, execution_uncertain=result.get("execution_uncertain") is True
    )


class PolicyToolkit(RoboDojoToolkit):
    """Use RoboDojo tool construction and capture with public target feedback."""

    def _register_robodojo_tools(self, vla_backend: str) -> None:
        super()._register_robodojo_tools(vla_backend)
        release = self._tools["release"].with_handler(self._release)
        self.add_tool(release, replace=True)
        gripper = self._tools["set_gripper"].with_handler(self._set_gripper)
        self.add_tool(
            dataclasses.replace(gripper, description=GRIPPER_DESCRIPTION), replace=True
        )

    def _set_gripper(
        self, *, arm: Literal["left", "right"], val: float, steps: int = 10
    ) -> ToolResult:
        return set_gripper_target(self._primitives, arm=arm, val=val, steps=steps)

    def _release(
        self, *, arm: Literal["left", "right"], val: float = 1.0, steps: int = 10
    ) -> ToolResult:
        return self._set_gripper(arm=arm, val=val, steps=steps)
