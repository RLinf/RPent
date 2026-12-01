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

"""Prompt factories for the BEHAVIOR planner."""

from collections.abc import Mapping
from pathlib import Path

from rpent.prompt.utils import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Describe the available action and how to use its receipt."""
    sections = {
        "CONTROL": (
            "Stop on termination, truncation, or unknown execution. Use the tools listed for this run. "
            "Choose the object or part needed next. Query its pose. When hand_to_part_m is available, "
            "compare the latest value for each wrist. Choose a free hand with a clear path in the "
            "camera views. Let vla_act() approach a distant target while the gap closes."
        ),
        "MOTION": (
            "When progress stalls near the target, use move_to once to align the fingers. "
            "Compare the selected wrist's gap to that part before and after. If alignment worsens, "
            "reassess the approach. After ik_failed, use a whole-body block and remeasure before "
            "retrying. A new query at the same scene_step sees the same pose.\n"
            "Before handing control back to the VLA, check where BOTH wrists will start. If a free "
            "wrist is closing on a control that the task does not yet require, withdraw that wrist "
            "with move_to. Pick a free path away from the control and verify the gap "
            "grew. If the next block takes the wrist back, locate the intended item again before "
            "choosing another motion."
        ),
        "CONTACT": (
            "The VLA follows the original task; moving an arm cannot command the base to turn.\n"
            "When the wrist view shows the fingers lined up beside the intended surface, give the VLA "
            "one block to make contact and check the resulting object state. Watch the item "
            "through lift and the first transport block. If it descends toward its support, check the "
            "wrist and item together before another block. If they separate, reacquire at a visible "
            "grasp surface. Preserve a confirmed hold. At a closed destination, use a free hand for an "
            "accessible opening part; verify opening, insertion and release before operating it."
        ),
    }
    if variables and not variables.get("enable_move_to", True):
        sections["MOTION"] = "Only vla_act() can move the robot in this run."
    if variables and variables.get("memory_dir"):
        root = Path(str(variables["memory_dir"]))
        notes = sorted((root / "global").glob("*.md"))
        task_name = str(variables.get("task_name", ""))
        if task_name.isidentifier():
            notes.append(root / "task-specific" / f"{task_name}.md")
        memory = "\n\n".join(
            path.read_text(encoding="utf-8").strip() for path in notes if path.is_file()
        )
        if memory:
            sections["MEMORY"] = memory
    return sections


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Supply the configured task and scene identity."""
    return {
        "TASK": "Complete {{task}} in BEHAVIOR instance {{instance}}. "
        "Start with view_env_state() to read the instruction and see the three camera views."
    }
