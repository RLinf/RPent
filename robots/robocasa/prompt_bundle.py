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

"""RoboCasa prompt bundle assembly."""

from __future__ import annotations

from collections.abc import Mapping

from robots.robocasa.prompts import code_policy as code_parts
from robots.robocasa.prompts import evaluate as evaluate_parts
from robots.robocasa.prompts import explore as explore_parts
from rpent.prompt.utils import PromptNode
from rpent.robots.prompt_bundle import PromptBundle


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> PromptNode:
    """Return the RoboCasa system prompt tree."""
    if (variables or {}).get("mode", "eval") == "explore":
        return explore_parts.system_prompt()
    return evaluate_parts.system_prompt(variables)


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return operating guidance for Python cells."""
    return code_parts.system_prompt(
        action_model=not (variables or {}).get("no_am", False)
    )


def user_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return the first user message tree."""
    if (variables or {}).get("policy_mode") == "code":
        return {"Task": "- task: {{task_name}} / {{split}}\n- seed: {{seed}}"}
    mode = (
        explore_parts.USER_MODE
        if (variables or {}).get("mode", "eval") == "explore"
        else evaluate_parts.USER_MODE
    )
    return {
        "Task": """
        - task:    {{task_name}} / {{split}}
        - seed:    {{seed}}
        - output_dir: {{output_dir}}
        - output:  {{output_dir}}/
          - audit filename:  {{recipe_tag}}.json
        """,
        "Mode": mode,
    }


class RoboCasaPromptBundle(PromptBundle):
    """Use the student layout only for the mobile Lento API."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        if (variables or {}).get("code_api") == "lento":
            from rpent.prompt.stateless_code import FULL_FEEDBACK_LAYOUT

            return FULL_FEEDBACK_LAYOUT
        return super().stateless_full_feedback_layout(variables)

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        if variant == "system" and variables and variables.get("code_api") == "lento":
            from robots.robocasa.lento.prompts import render_lento_system

            return render_lento_system(variables)
        return super().render(variant, variables=variables)
