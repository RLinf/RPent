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

"""Prompt bundle assembly for the single-Franka environment."""

from __future__ import annotations

from collections.abc import Mapping

from robots.franka.prompts import system as system_parts
from robots.franka.prompts import user as user_parts
from rpent.prompt.stateless_code import STATELESS_RETURN_CONTRACT, StatelessCodePrompt
from rpent.prompt.utils import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the Franka system prompt."""
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
        "WORKFLOW": Numbered(system_parts.WORKFLOW),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the task-specific initial user prompt."""
    if (variables or {}).get("policy_mode") == "code":
        return {"TASK": user_parts.TASK, "TASK CONSTRAINTS": user_parts.CONSTRAINTS}
    return {
        "TASK": user_parts.TASK,
        "TASK CONSTRAINTS": user_parts.CONSTRAINTS,
        "BEGIN": user_parts.BEGIN,
    }


def code_system_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode | StatelessCodePrompt:
    """Return Franka's runtime and safety rules for Python cells."""
    if (variables or {}).get("planner") == "stateless":
        available_tools = (variables or {}).get("_stateless_robot_tools") or ()
        has_ground = any(tool.name == "ground" for tool in available_tools)
        return StatelessCodePrompt(
            runtime_rules="Read the current observation and data.state() before acting. Use only the listed tools. Keep motions bounded, inspect measured pose and images after motion, and express motion deltas in the robot base frame. Stop immediately if state, camera images or motion feedback disagree. Respect controller faults and operator stops.",
            persistence_and_budget="max_cells limits decisions for the whole task. max_act_calls and timeout_s apply to each cell. Physical actions already issued are not rolled back if a cell fails or times out. Read the latest measured state before replanning and never automatically replay the cell. Finish successfully when current images and measured robot state confirm the requested physical outcome. If safe progress is impossible, finish with stuck and explain the observation. Never infer success solely from a completed command.",
            sections={
                "ROBOT": system_parts.ROLE,
                **(
                    {
                        "VISUAL TARGETS": """For a visible object or placement destination that may move, use move_pose with a visual
target to acquire a fresh frame and locate it immediately before that move. For example:
r = robo.move_pose(target={"query": description, "camera": "agentview", "intent": "pregrasp", "offset_xyz": [0, 0, clearance_m]})
Use intent="locate" for placement. Offsets are in base-frame metres. Reissue the visual
target when approaching a moved object or retrying a grasp. Use position_xyz for a
known fixed coordinate. Command the gripper separately."""
                    }
                    if has_ground
                    else {}
                ),
                "FEEDBACK": """Inside a cell, data.state() reads the current recorded step: robot contains the
measured pose and gripper, and result contains selected fields of its action receipt.
For the action you just issued, inspect its direct return r. A rejection can put
error at the top level. An executed action can report an error inside r["result"].
In the next decision request, state.step_feedback[i]["result"] is the projected
receipt of a retained call. History is supplied in the request, not by data.state().
For a translation, check the receipt before issuing a dependent action:
r = robo.move_delta(delta_xyz=delta)
receipt = r.get("result", {})
error = r.get("error") or receipt.get("error")
arrived = not error and receipt.get("ok") is True and receipt.get("target_reached", True) is True
Use the same arrival check for move_pose. Inspect failures before another action.
Check images and available gripper feedback for object retention before lifting.""",
            },
            return_contract={
                **(
                    {
                        "ground": "A successful ground call returns world_xyz directly as a Python list [x, y, z] in base metres. Check for that key before using it."
                    }
                    if has_ground
                    else {}
                ),
                "terminal": STATELESS_RETURN_CONTRACT["terminal"],
                "motion": "Check r['result']['ok'] and, when provided, target_reached. Inspect final_error_m or final_error_rad for measured error.",
                "gripper": "Check r['result']['ok'] and the measured gripper_open state. Neither alone proves object retention. Inspect images and, when available, the native gripper fields position_echo, fault and gOBJ.",
                "state": "Read the measured TCP position from data.state()['robot']['eef_position_world_m'].",
            },
            task=str((variables or {}).get("instruction") or "") or None,
        )
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
    }
