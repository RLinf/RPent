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

"""Prompt bundle assembly for the Robbyant R2 Rubik's Cube solver."""

from __future__ import annotations

from collections.abc import Mapping

from robots.r2.prompts import code_policy as code_parts
from robots.r2.prompts import explore as explore_parts
from robots.r2.prompts import system as system_parts
from robots.r2.prompts import user as user_parts
from rpent.prompt.utils import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the R2 system prompt for evaluation or exploration."""
    if (variables or {}).get("mode") == "explore":
        return explore_parts.system_prompt()
    return {
        "ROLE": system_parts.ROLE,
        "COORDINATES AND CUBE NOTATION": system_parts.COORDINATES_AND_CUBE,
        "OPERATING RULES": Numbered(system_parts.RULES),
    }


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return R2 operating knowledge for Code as Policy Python cells."""
    del variables
    return code_parts.system_prompt()


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the initial R2 task user prompt."""
    vars_map = variables or {}
    if vars_map.get("policy_mode") == "code":
        return {"TASK": user_parts.TASK}
    node: dict[str, PromptNode] = {
        "TASK": user_parts.TASK,
        "BEGIN": (
            explore_parts.BEGIN
            if vars_map.get("mode") == "explore"
            else user_parts.BEGIN
        ),
    }
    return node
