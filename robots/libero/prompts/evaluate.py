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

"""Minimal LIBERO evaluation additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt import evaluate as shared_evaluate
from rpent.prompt.utils import PromptNode

ROLE = "Control the LIBERO Franka arm to satisfy `task_language`."
RUNTIME = "Use only curated references under `{{memory_dir}}`."
INITIALIZATION = """Start with `view_env_state(step=0)` and inspect `agentview_high.png`.
Read `{{memory_dir}}/MEMORY.md` and matching memory under `{{memory_dir}}` when present."""
PERCEPTION = "Locate targets in `agentview_high.png` and measure 3D coordinates with `back_project` or `segment`."
GEOMETRY_PERCEPTION = "Use accepted `geometry` measurements for motion and localize missing quantities with `back_project` or `segment`."
ACTION = """Use `pi0_doubled` (or `pi0_pick` / `pi0_act` when available) for contact-rich skills (short chunks; re-observe after each call)
and geometric primitives for measured moves, staging, or corrections."""
WAM_GUIDANCE = "Use `wam_act` for one chunk and inspect the new state and images."
RECOVERY = (
    "Track remaining step budget; re-localize after failed grasps or displaced objects."
)
SUCCESS = (
    "Only a fresh native `success=true` from `view_env_state` confirms success. "
    "Stop acting on native success or step exhaustion, save `{{output_dir}}/{{recipe_tag}}.json`, "
    "and call `finish` once."
)


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the LIBERO evaluation system prompt."""
    variables = variables or {}
    if variables.get("policy_kind") == "wam":
        return shared_evaluate.system_prompt(
            role=f"{ROLE}\n\n{RUNTIME}\n\n{SUCCESS}",
            runtime=None,
            initialization=None,
            perception=None,
            action="",
            recovery=None,
            success=None,
            action_model_guidance=WAM_GUIDANCE,
        )
    perception = GEOMETRY_PERCEPTION if variables.get("geometry") else PERCEPTION
    return shared_evaluate.system_prompt(
        role=ROLE,
        runtime=RUNTIME,
        initialization=INITIALIZATION,
        perception=perception,
        action=ACTION,
        recovery=RECOVERY,
        success=SUCCESS,
    )
