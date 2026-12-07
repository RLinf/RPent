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

"""Prompt bundle dataclass for robot-contributed LLM prompts.

Lives in :mod:`rpent.robots` so each robot's own prompt module can import it
without depending on the RPC transport layer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from rpent.prompt.code_policy import system_prompt as code_policy_system_prompt
from rpent.prompt.utils import PromptNode, format_prompt

PromptFactory = Callable[..., PromptNode]


def _robot_provides_explanation(node: PromptNode | None) -> bool:
    """Return True if a robot's ``code_system`` already embeds explanation rules."""
    if node is None:
        return False
    return "explanation keyword argument" in format_prompt(node).lower().replace(
        "`", ""
    )


@dataclass(frozen=True)
class PromptBundle:
    """Python-defined prompt factories for one robot."""

    system: PromptFactory
    user: PromptFactory
    #: Optional robot-specific operating knowledge for Python mode.
    code_system: PromptFactory | None = None

    def stateless_full_feedback_layout(
        self,
        variables: Mapping[str, object] | None = None,
    ) -> str | None:
        """Return the robot's opted-in stateless full_feedback layout, or None."""
        vars_ = variables or {}
        if (
            vars_.get("policy_mode") != "code"
            or vars_.get("planner") != "stateless"
            or self.code_system is None
        ):
            return None
        from rpent.prompt.stateless_code import StatelessCodePrompt

        robot_knowledge = self.code_system(vars_)
        if isinstance(robot_knowledge, StatelessCodePrompt):
            return robot_knowledge.full_feedback_layout
        return None

    def render(
        self,
        variant: str,
        *,
        variables: Mapping[str, object] | None = None,
    ) -> str:
        """Render one prompt variant (``"system"`` or ``"user"``)."""
        if variant == "system" and (variables or {}).get("policy_mode") == "code":
            if (variables or {}).get("planner") == "stateless":
                from rpent.prompt.stateless_code import (
                    StatelessCodePrompt,
                    render_stateless_code_prompt,
                )
                from rpent.prompt.stateless_code import (
                    system_prompt as stateless_code_system_prompt,
                )

                robot_knowledge = (
                    self.code_system(variables) if self.code_system else None
                )
                if isinstance(robot_knowledge, StatelessCodePrompt):
                    return render_stateless_code_prompt(
                        robot_knowledge, variables=variables
                    )
                core_vars = variables
                if (
                    variables
                    and variables.get("code_explanation")
                    and _robot_provides_explanation(robot_knowledge)
                ):
                    core_vars = {**variables, "code_explanation": False}

                prompt: PromptNode = {
                    **stateless_code_system_prompt(core_vars),
                    "Robot operating knowledge": robot_knowledge,
                    "API reference": "{{code_policy_api}}",
                    "Execution limits": "{{execution_limits}}"
                    if "execution_limits" in (variables or {})
                    else None,
                }
            else:
                prompt = {
                    **code_policy_system_prompt(),
                    "Robot operating knowledge": self.code_system(variables)
                    if self.code_system
                    else None,
                    "API reference": "{{code_policy_api}}",
                }
        else:
            prompt = getattr(self, variant)(variables)
        render_vars = (
            {
                key: value
                for key, value in variables.items()
                if not key.startswith("_stateless_")
            }
            if variables is not None
            else None
        )
        return format_prompt(prompt, variables=render_vars)
