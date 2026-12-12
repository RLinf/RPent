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

"""BEHAVIOR prompt bundle assembly."""

from collections.abc import Mapping

from robots.behavior.prompts import evaluate as evaluate_parts
from robots.behavior.prompts import user as user_parts
from rpent.prompt.utils import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the available action and how to use its receipt."""
    navigate = bool(variables and variables.get("enable_navigate_to"))
    approach = evaluate_parts.VLA_APPROACH
    if navigate:
        approach += "\n" + evaluate_parts.NAVIGATION
    sections = {
        "CONTROL": evaluate_parts.CONTROL + "\n" + approach,
        "MOTION": evaluate_parts.MOTION,
        "CONTACT": evaluate_parts.CONTACT,
    }
    if variables and not variables.get("enable_move_to", True):
        sections["MOTION"] = evaluate_parts.VLA_ONLY.format(
            body="arms" if navigate else "robot"
        )
    if variables and variables.get("memory_dir"):
        lookup = (
            "The task-specific note is included in the task message. Use list_dir on "
            "{{memory_dir}} and read_text_file only for additional notes. "
            if variables.get("task_memory")
            else "After observing the task, use list_dir on {{memory_dir}} and read_text_file for matching notes. "
        )
        sections["TASK NOTES"] = (
            lookup
            + "If none match, use the defaults. For a prescribed wrist rotation, use the measured TCP and gripper=0. "
            "Use only enabled tools and verify the contact point and approach before a prescribed contact assist."
        )
    return sections


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the configured task and scene identity."""
    sections = {"TASK": user_parts.TASK}
    if variables and variables.get("task_memory"):
        sections["TASK REFERENCE"] = "<task_memory>\n{{task_memory}}\n</task_memory>"
    return sections
