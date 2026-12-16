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

"""Select RoboTwin's local additions to the shared planner workflow."""

from collections.abc import Mapping

from robots.robotwin.prompts import action_models, system, user
from robots.robotwin.prompts import code_policy as code_parts
from robots.robotwin.prompts import explore as exploration
from rpent.prompt import evaluate, explore, workflow
from rpent.prompt.utils import PromptNode


def _backend(variables: Mapping[str, object]) -> str:
    default = "wam" if variables.get("policy_kind") == "wam" else "lingbot"
    return str(variables.get("policy_backend") or default)


def _guidance(backend: str, variables: Mapping[str, object]) -> str:
    if backend in action_models.GUIDANCE:
        return action_models.GUIDANCE[backend]
    if variables.get("policy_kind") == "wam" or backend == "wam":
        return action_models.DEFAULT_WAM_GUIDANCE
    return ""


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return the RoboTwin system prompt for the selected backend and run mode."""
    variables = variables or {}
    backend = _backend(variables)
    guidance = _guidance(backend, variables)
    if backend not in {"lingbot", "uniwam"}:
        # Preserve a compact 2-section prompt for non-UniWAM WAM adapters.
        return {
            "ROLE AND TASK": (
                f"{system.ROLE}\n\n{workflow.RUNTIME}\n\n"
                f"{system.WAM_ACCESS}\n\n{system.SUCCESS}"
            ),
            "ACTION AND VERIFICATION": guidance,
        }

    exploring = variables.get("mode") == "explore"
    mode_workflow = explore if exploring else evaluate
    read_order = exploration.READ_ORDER if exploring else system.READ_ORDER
    action = f"{system.CONTROL}\n\n{guidance}" if guidance else system.CONTROL
    generic_tools = variables.get("generic_tools")
    if backend == "lingbot" and generic_tools:
        action += "\n\n" + action_models.LINGBOT_RGBD.format(
            segmentation=action_models.LINGBOT_SEGMENT
            if variables.get("sam3_enabled")
            else ""
        )
    extra = {"proposal": exploration.PROPOSAL} if exploring else {}
    return mode_workflow.system_prompt(
        role=system.ROLE,
        runtime="" if exploring else system.EVAL_ACCESS,
        initialization=read_order,
        perception=system.PERCEPTION.format(
            world_lookup=system.RGBD_LOOKUP
            if generic_tools
            else system.WORLD_MAP_LOOKUP
        ),
        action=action,
        recovery=exploration.RECOVERY if exploring else system.BUDGET,
        success=exploration.SUCCESS if exploring else system.SUCCESS,
        **extra,
    )


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return operating guidance for Python cells."""
    variables = variables or {}
    return code_parts.system_prompt(
        policy_kind=variables.get("policy_kind", "vla"),
        generic_tools=bool(variables.get("generic_tools")),
    )


def user_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return the RoboTwin user prompt for the selected backend."""
    variables = variables or {}
    if variables.get("policy_mode") == "code":
        prompt = {"CELL": user.TASK}
    elif _backend(variables) not in {"lingbot", "uniwam"}:
        prompt = workflow.user_prompt(user.WAM_TASK, user.WAM_BEGIN)
    else:
        prompt = workflow.user_prompt(user.TASK, user.BEGIN)
    if variables.get("generic_tools"):
        coordinates = user.RGBD_TOOLS
        if variables.get("sam3_enabled"):
            coordinates += f"\n{user.SEGMENT}"
        prompt["COORDINATE TOOLS"] = coordinates
    return prompt


__all__ = ["code_system_prompt", "system_prompt", "user_prompt"]
