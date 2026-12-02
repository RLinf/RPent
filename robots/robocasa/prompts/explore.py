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

"""RoboCasa PandaOmron exploration additions to the shared planner workflow."""

from __future__ import annotations

from robots.robocasa.prompts import evaluate as evaluate_parts
from rpent.prompt import explore
from rpent.prompt.utils import PromptNode

INITIALIZATION = """Start with `view_env_state(step=0)` and inspect `task_language`,
`task_progress`, and the three camera views. Use `list_dir` on
`{{memory_dir}}/task-specific/`, `{{memory_dir}}/task-family/`, and
`{{memory_dir}}/global/` (skipping missing directories) plus
`{{memory_inbox}}/wip/` to read relevant priors and handoff notes; never browse
other paths under `{{memory_dir}}/_internal/`."""

RECOVERY = (
    evaluate_parts.RECOVERY
    + "\n\n"
    + """Session {{session_number}}/{{session_max}} (attempt budget:
{{explore_attempts_per_session}}). Before `reset`, write
`{{output_dir}}/attempts/attempt_<N>_failed.json` and append a concise handoff
note to `{{memory_inbox}}/wip/notes.md`. An unsolved `finish` is refused while
attempts remain."""
)

SUCCESS = (
    evaluate_parts.SUCCESS
    + " On native `state.success == true`, save `{{output_dir}}/{{recipe_tag}}.json` "
    "and write task-family or global memory proposals under `{{memory_inbox}}/` "
    "(suite: robocasa, regime: {{split}}, task_id: {{task_name}}, seed: {{seed}})."
)

USER_MODE = (
    "Exploration mode (`{{explore_attempts_per_session}}` attempts): archive "
    "failed attempts before `reset`, and on `state.success == true` save the "
    "audit and inbox proposals before calling `finish`."
)


def system_prompt() -> dict[str, PromptNode]:
    """Build the RoboCasa exploration system prompt."""
    return explore.system_prompt(
        role=evaluate_parts.ROLE,
        initialization=INITIALIZATION,
        perception=evaluate_parts.PERCEPTION,
        action=evaluate_parts.ACTION,
        recovery=RECOVERY,
        success=SUCCESS,
    )
