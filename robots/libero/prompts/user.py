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

"""User prompt section bodies for a concrete LIBERO run."""

from __future__ import annotations

TASK = """- suite: {{suite}}
- task:  {{task}}
- seed:  {{seed}}"""

BEGIN = (
    "Inspect `view_env_state(step=0)` for `task_language`, consult matching "
    "memory, localize, and solve."
)

GEOMETRY_BEGIN = (
    "Inspect `view_env_state(step=0)` for `task_language`, consult matching "
    "memory, use accepted `geometry` measurements, and fill missing quantities "
    "via `back_project`/`segment`."
)

WAM_TASK = """- suite: {{suite}}
- task:  {{task}}
- seed:  {{seed}}
- memory_dir: {{memory_dir}}"""

WAM_BEGIN = (
    "Call view_env_state at step 0, inspect the task and camera "
    "images, and use wam_act to begin."
)

WAM_GEOMETRY_BEGIN = (
    "Call view_env_state at step 0, inspect the task and camera "
    "images, use accepted `geometry` measurements when localizing, "
    "and use wam_act to begin."
)
