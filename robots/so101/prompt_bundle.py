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

"""Prompt bundle assembly for the SO-101 robot."""

from __future__ import annotations

from collections.abc import Mapping

from robots.so101.prompts import system as system_parts
from robots.so101.prompts import user as user_parts
from rpent.prompt.utils import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the SO-101 system prompt."""
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
        "WORKFLOW": Numbered(system_parts.WORKFLOW),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the task-specific initial user prompt."""
    if (variables or {}).get("policy_mode") == "code":
        return {
            "TASK": user_parts.TASK,
            "TASK CONSTRAINTS": user_parts.CONSTRAINTS,
        }
    return {
        "TASK": user_parts.TASK,
        "TASK CONSTRAINTS": user_parts.CONSTRAINTS,
        "BEGIN": user_parts.BEGIN,
    }


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return the SO-101 operating rules that stay in force for Python cells."""
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
    }


__all__ = ["code_system_prompt", "system_prompt", "user_prompt"]
