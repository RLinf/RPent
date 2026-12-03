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
from pathlib import Path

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
    return {"TASK": user_parts.TASK}
