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

"""LIBERO Franka exploration additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping

from robots.libero.prompts import evaluate as evaluate_parts
from rpent.prompt import explore
from rpent.prompt.utils import PromptNode

INITIALIZATION = """Start with `view_env_state(step=0)` and inspect `task_language`,
`state.robot0_eef_pos[2]`, and `agentview_high.png`. Read
`{{memory_dir}}/MEMORY.md`, matching leaves under `{{memory_dir}}/`, and handoff
notes under `{{memory_inbox}}/wip/` before acting."""

RUNTIME = "Never inspect BDDL, init files, or other paths under `_internal/`."

RECOVERY = (
    evaluate_parts.RECOVERY
    + "\n\n"
    + """Session {{session_number}}/{{session_max}}. Before `reset`, append a concise
handoff note (observed progress, blocker, and next variable to change) to
`{{memory_inbox}}/wip/notes.md`. An unsolved `finish` is refused while attempts
remain."""
)

SUCCESS = (
    evaluate_parts.SUCCESS_SIGNAL
    + " On native `terminated=true`, write the solved audit to "
    '`{{output_dir}}/{{recipe_tag}}.json` (including top-level `"libero_terminated": true` '
    'and `"task_language"`) and task-family or global memory '
    "proposals under `{{memory_inbox}}/` before calling `finish`. If the episode "
    "ends unsolved while session attempts remain, record the handoff note, "
    "`reset`, and retry."
    + "\n\n"
    + """Proposal fields: suite <suite family from {{suite}}, e.g. libero10>,
regime <task|swap|lan|object>, task_id {{task}},
evidence.cells ["{{recipe_tag}}"], evidence.solved_seeds [{{seed}}],
evidence.failed_seeds [], id task-family_<suite>_<regime>_t{{task}} or
global_<kind>_<short-name>, related: []."""
)


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the LIBERO exploration system prompt."""
    return explore.system_prompt(
        role=evaluate_parts.ROLE,
        runtime=RUNTIME,
        initialization=INITIALIZATION,
        perception=evaluate_parts.perception_section(variables),
        action=evaluate_parts.action_section(variables),
        recovery=RECOVERY,
        success=SUCCESS,
    )
