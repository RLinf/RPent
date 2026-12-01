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

"""RoboTwin session budgets and file contract for exploration."""

from robots.robotwin.prompts import system

READ_ORDER = """Start with view_env_state(step=0) and its head image, then read
relevant published memory and {{memory_inbox}}/wip/ notes before acting."""

RECOVERY = (
    system.BUDGET
    + "\n\n"
    + """Session {{session_number}}/{{session_max}}; attempt budget:
{{explore_attempts_per_session}} (0 = unlimited). Before reset, save
{{output_dir}}/attempts/attempt_<N>_failed.json and append a note to
{{memory_inbox}}/wip/notes.md. An unsolved finish is refused while attempts remain."""
)

SUCCESS = (
    system.SUCCESS_SIGNAL
    + " On native success, save {{output_dir}}/{{recipe_tag}}.json (with task_name, "
    "task_config, seed, eval_success, total attempts, final_state, and ordered "
    "successful_strategy commands after the last reset) and proposals under "
    "{{memory_inbox}}/, then call finish once. If step_lim is exhausted while "
    "attempts remain, archive the attempt, reset, and retry."
    + "\n\n"
    + """Proposal fields: suite robotwin, regime {{task_config}}, task_id {{task_name}},
evidence.cells ["{{recipe_tag}}"], evidence.attempts <count>,
evidence.solved_seeds [{{seed}}], evidence.failed_seeds [],
id task-family_robotwin_{{task_name}} or global_<kind>_<short-name>, related: []."""
)
