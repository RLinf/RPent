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
from rpent.prompt.stateless_code import system_prompt as stateless_system_prompt
from rpent.prompt.utils import PromptNode, format_prompt

PromptFactory = Callable[..., PromptNode]


def uses_custom_context(variables: Mapping[str, object] | None) -> bool:
    """Return whether this prompt uses a non-default context strategy."""
    return (variables or {}).get("context_strategy") not in (None, "", "default")


@dataclass(frozen=True)
class PromptBundle:
    """Python-defined prompt factories for one robot."""

    system: PromptFactory
    user: PromptFactory
    #: Optional robot-specific operating knowledge for Python mode.
    code_system: PromptFactory | None = None

    def render(
        self,
        variant: str,
        *,
        variables: Mapping[str, object] | None = None,
    ) -> str:
        """Render one prompt variant (``"system"`` or ``"user"``)."""
        vars_map = variables or {}
        if variant == "system" and vars_map.get("policy_mode") == "code":
            raw_limits = vars_map.get("execution_limits")
            execution_limits = raw_limits if isinstance(raw_limits, Mapping) else None
            base_prompt = (
                stateless_system_prompt(execution_limits=execution_limits)
                if uses_custom_context(vars_map)
                else code_policy_system_prompt()
            )
            prompt = {
                **base_prompt,
                "Robot operating knowledge": self.code_system(variables)
                if self.code_system
                else None,
                "API reference": "{{code_policy_api}}",
            }
        else:
            prompt = getattr(self, variant)(variables)
        return format_prompt(prompt, variables=variables)
