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

"""Minimal RoboCasa evaluation additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt import evaluate as shared_evaluate
from rpent.prompt.utils import PromptNode

ROLE = "Control the RoboCasa mobile manipulator in `{{task_name}}` to satisfy `task_language`."
RUNTIME = "Use only curated references under `{{memory_dir}}`."
INITIALIZATION = """Start with `view_env_state(step=0)` and inspect the camera images.
Read matching memory under `{{memory_dir}}` when present."""
PERCEPTION = "Inspect the agentview and wrist images to locate objects, fixtures, and articulated parts before acting."
ACTION = "Use `rldx_skill` for short policy chunks with a clear instruction, and primitives when needed for measured positioning; re-observe after each call."
RECOVERY = (
    "Track remaining step budget; adjust instruction or positioning if progress stalls."
)
SUCCESS = (
    "Only a fresh native `success=true` confirms success. Stop acting on native "
    "success or step exhaustion, save the audit JSON, and call `finish` once."
)

USER_MODE = "Evaluation mode: solve the task in one episode, save the audit JSON, and call `finish`."


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the RoboCasa evaluation system prompt."""
    del variables
    return shared_evaluate.system_prompt(
        role=ROLE,
        runtime=RUNTIME,
        initialization=INITIALIZATION,
        perception=PERCEPTION,
        action=ACTION,
        recovery=RECOVERY,
        success=SUCCESS,
    )
