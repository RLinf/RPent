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

"""Minimal LIBERO exploration additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping

from robots.libero.prompts import evaluate as evaluate_parts
from rpent.prompt import explore
from rpent.prompt.utils import PromptNode

INITIALIZATION = """Start with `view_env_state(step=0)` and inspect `agentview_high.png`.
Read `{{memory_dir}}/MEMORY.md`, relevant memory under `{{memory_dir}}`, and notes under `{{memory_inbox}}/wip/`."""

RECOVERY = (
    evaluate_parts.RECOVERY
    + "\n\n"
    + """Session {{session_number}}/{{session_max}}. Before reset, archive the failed
attempt under `{{output_dir}}/` and append a handoff note to `{{memory_inbox}}/wip/notes.md`."""
)

SUCCESS = (
    evaluate_parts.SUCCESS
    + " Write task-family or global memory proposals under `{{memory_inbox}}/`."
)


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the LIBERO exploration system prompt."""
    variables = variables or {}
    perception = (
        evaluate_parts.GEOMETRY_PERCEPTION
        if variables.get("geometry")
        else evaluate_parts.PERCEPTION
    )
    return explore.system_prompt(
        role=evaluate_parts.ROLE,
        initialization=INITIALIZATION,
        perception=perception,
        action=evaluate_parts.ACTION,
        recovery=RECOVERY,
        success=SUCCESS,
    )
