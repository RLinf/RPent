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

"""Task prompts for the RoboLab DROID environment."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt.utils import PromptNode

ROLE = "Control one RoboLab DROID simulation episode. Follow the current task language and preserve completed subgoals."
OBSERVE = (
    "Inspect the external and wrist camera images before acting and after each action."
)
RESULT = "Stop acting when terminated or truncated is true. Use state.success to judge the task, and report uncertainty without a terminal result."


def _control(variables: Mapping[str, object] | None, prefix: str) -> str:
    has_policy = (variables or {}).get("policy_backend", "pi05") == "pi05"
    if not has_policy:
        return f"Use {prefix}execute_action for one native 8-value DROID joint-position action."
    if prefix:
        return "Use robo.pi05_act for short policy chunks or robo.execute_action for one native 8-value DROID joint-position action."
    return "Use pi05_act for a short policy chunk, or execute_action for one native 8-value DROID joint-position action."


def _motion(variables: Mapping[str, object] | None, prefix: str) -> str | None:
    if not (variables or {}).get("supports_droid_motion"):
        return None
    return (
        "Read state.robot.eef_position_world_m and state.robot.eef_quaternion_xyzw. "
        f"Use {prefix}move_delta for relative motion or {prefix}move_pose for absolute numeric poses. "
        "Use world coordinates, meters and radians. "
        f"Use {prefix}set_gripper to open (-1), close (+1) or hold (0). "
        "A stalled close can raise the TCP target by up to 9 mm. "
        "Check tool_result.stop_reason, the measured pose and the images after each motion."
    )


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the registered control and observation tools."""
    return {
        "ROLE": ROLE,
        "OBSERVE": f"Start with view_env_state(step=0). {OBSERVE}",
        "MOTION": _motion(variables, ""),
        "CONTROL": _control(variables, ""),
        "RESULT": RESULT,
    }


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the observations and controls used in RoboLab Python cells."""
    return {
        "ROLE": ROLE,
        "OBSERVE": f"Start with robo.view_env_state(step=0) in its own cell. {OBSERVE} Yield after an action to inspect fresh images.",
        "MOTION": _motion(variables, "robo."),
        "CONTROL": _control(variables, "robo."),
        "RESULT": RESULT,
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the selected benchmark task and seed."""
    del variables
    return {
        "TASK": "RoboLab task: {{task}}; seed: {{seed}}.",
        "BEGIN": "Call {{tool_prefix}}view_env_state(step=0), read the task language, then choose the first short action.",
    }
