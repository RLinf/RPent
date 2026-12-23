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


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the registered control and observation tools."""
    has_policy = (variables or {}).get("policy_backend", "pi05") == "pi05"
    return {
        "ROLE": ROLE,
        "OBSERVE": (
            f"Start with observe(). {OBSERVE} "
            "Use data_state() for state alone and view_env_state(step=...) for history."
        ),
        "CONTROL": (
            "Use pi05_act for a short policy chunk, or execute_action for one native 8-value DROID joint-position action."
            if has_policy
            else "Use execute_action for one native 8-value DROID joint-position action."
        ),
        "RESULT": RESULT,
    }


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the observations and controls used in RoboLab Python cells."""
    has_policy = (variables or {}).get("policy_backend", "pi05") == "pi05"
    current = (
        "Use the observation supplied each turn."
        if (variables or {}).get("context_strategy") not in (None, "", "default")
        else "robo.observe() returns the same current views as robo.view_env_state(step=-1)."
    )
    return {
        "ROLE": ROLE,
        "OBSERVE": (
            f"{current} {OBSERVE} Yield after an action to inspect fresh images. "
            "Use robo.data_state() for state alone and robo.view_env_state(step=...) for history."
        ),
        "CONTROL": (
            "Use robo.pi05_act for short policy chunks or robo.execute_action for one native 8-value DROID joint-position action."
            if has_policy
            else "Use robo.execute_action for one native 8-value DROID joint-position action."
        ),
        "RESULT": RESULT,
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the selected benchmark task and seed."""
    del variables
    return {
        "TASK": "RoboLab task: {{task}}; seed: {{seed}}.",
        "BEGIN": "Read the task language before choosing the first short action.",
    }
