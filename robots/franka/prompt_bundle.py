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
from rpent.prompt.stateless_code import StatelessCodePrompt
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
        return StatelessCodePrompt(
            runtime_rules="Read the current observation and data.state() before acting. Use only the listed tools. Keep motions bounded, inspect measured pose and images after motion, and respect controller faults and operator stops.",
            persistence_and_budget="Continue within the host's cell and action budgets. Finish successfully when current images and measured robot state confirm the requested physical outcome. If safe progress is impossible, finish with stuck and explain the observation. Never infer success solely from a completed command.",
            sections={
                "ROBOT": system_parts.ROLE,
                "FEEDBACK": "Read the result and robot entries in data.state(). A motion receipt can include ok, aborted, command_completed, target_reached, final_error_m and final_error_rad. A native gripper receipt includes the measured gripper status. Confirm object retention before lifting. Ground returns world_xyz in base metres, raw_world_xyz, applied_offset_base_m, camera and step_idx.",
            },
            task=str((variables or {}).get("instruction") or "") or None,
        )
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
    }
