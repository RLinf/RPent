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

"""LIBERO prompt bundle assembly."""

from __future__ import annotations

from collections.abc import Mapping

from robots.libero.prompts import code_policy as code_parts
from robots.libero.prompts import evaluate as evaluate_parts
from robots.libero.prompts import explore as explore_parts
from robots.libero.prompts import user as user_parts
from rpent.prompt.utils import PromptNode


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Assemble the LIBERO system prompt for the selected run mode."""
    variables = variables or {}

    if (
        variables.get("mode", "eval") == "explore"
        and variables.get("policy_kind") != "wam"
    ):
        return explore_parts.system_prompt(variables)

    return evaluate_parts.system_prompt(variables)


def code_system_prompt(variables: Mapping[str, object] | None = None) -> object:
    """Return operating guidance for Python cells."""
    vars_ = variables or {}
    if vars_.get("code_api") == "lento":
        if vars_.get("planner") == "stateless":
            from robots.libero.lento.prompts import (
                stateless_code_prompt as lento_stateless_code_prompt,
            )

            return lento_stateless_code_prompt(vars_)
        from robots.libero.lento.prompts import (
            code_system_prompt as lento_code_system_prompt,
        )

        return lento_code_system_prompt(vars_)
    return code_parts.system_prompt(policy_kind=vars_.get("policy_kind", "vla"))


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Assemble the LIBERO user prompt tree."""
    variables = variables or {}

    if variables.get("policy_mode") == "code":
        return {"CELL": "- suite: {{suite}}\n- task: {{task}}\n- seed: {{seed}}"}

    if variables.get("policy_kind") == "wam":
        return {
            "CELL": user_parts.CELL,
            "MEMORY": user_parts.WAM_MEMORY,
            "BEGIN": user_parts.WAM_BEGIN,
        }
    mode = user_parts.GEOMETRY_MODE if variables.get("geometry") else user_parts.MODE

    return {
        "CELL": user_parts.CELL,
        "MODE": mode,
        "BEGIN": user_parts.BEGIN,
    }


__all__ = ["code_system_prompt", "system_prompt", "user_prompt"]
