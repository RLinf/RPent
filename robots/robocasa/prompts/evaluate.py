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

"""RoboCasa PandaOmron robot-specific additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from robots.robocasa.memory import memory_from_variables
from rpent.prompt import evaluate as shared_evaluate
from rpent.prompt.utils import PromptNode

ROLE = (
    "Control the mobile-base PandaOmron manipulator in RoboCasa365 kitchen "
    "task `{{task_name}}` to satisfy `task_language`."
)

RUNTIME = (
    "Use only the authorized current-task and global memory files listed in "
    "INITIALIZATION AND MEMORY; do not read root `MEMORY.md`, `_internal/`, or "
    "another task's files."
)

INITIALIZATION_HEADER = """Start with `view_env_state(step=0)` and inspect `task_language`,
`task_progress`, and the three camera views. Consult the authorized current-task
(`_s0.json`, `_s0_recipe.jsonl`, optional `.md`) and global memory files via
`read_text_file` as strategy priors (historical `vla_act` or `use_prompt`
entries denote VLA phases; always call `rldx_skill` or `rldx_arm` with the
complete live `task_language` and re-ground all coordinates in this kitchen)."""

_DEFAULT_MEMORY_FILES = (
    "- {{memory_dir}}/task-specific/{{task_name}}_s0.json\n"
    "- {{memory_dir}}/task-specific/{{task_name}}_s0_recipe.jsonl\n"
    "- {{memory_dir}}/task-specific/{{task_name}}.md\n"
    "- {{memory_dir}}/global/GLOBAL_MEMORY.md"
)

PERCEPTION = """Kitchen coordinates span `0-6 m` in `xy` (countertops `z ≈ 0.9 m`) while arm
reach is `~0.8 m`. Use the three cameras by role:
- `agentview` (calibration-frame RGB): semantic authority for objects and
  fixtures; sample 3-8 interior top-surface `[row, col]` pixels with
  `back_project_batch` and use `summary.median_xyz`, or scan height bands with
  `query_world_map` (e.g. `z_min=0.85, z_max=0.95` for countertops).
- `wrist` (`eye_in_hand`): close-range (`< 20 cm`) geometry refinement.
- `navview` (base-mounted floor camera): check path clearance;
  `query_world_map(camera="navview", z_min=0.0, z_max=0.12)` finds walkable floor.
After every `navigate_to` or `move_base`, the arm frame changes — always
re-localize before issuing arm primitives."""

ACTION = """- Navigation (`navigate_to`, `move_base`): if a target fixture or object is
  beyond `~0.8 m` arm reach, drive the base first with `navigate_to(xy, tol)`
  (`tol` = approach distance + half-depth, typically `~0.6 m` facing the
  target), and use `move_base` (`forward <= 0.4`, `turn <= 0.3`, `steps <= 20`)
  for fine alignment.
- RLDX VLA rules (`rldx_skill` full-body, `rldx_arm` base-clamped): every call
  must pass the complete live `task_language` verbatim — never shorten,
  paraphrase, or substitute a sub-task prompt. Omit `max_chunks` and
  `settle_patience` so runtime protocol defaults apply. While a VLA call shows
  contact, a held object, fixture motion, or rising `task_progress`, continue
  the identical full-task VLA call without inserting manual primitives (manual
  commands reset VLA frame history and set `vla_desync=true`).
- Arm & gripper primitives (`move_to`, `move_delta`, `rotate_pitch`,
  `set_gripper`, `release`, `scripted_grasp`): when carrying a grasped object
  with `move_to`, omit `gripper` so it defaults to `'hold'` (maintaining finger
  width without crushing or dropping; `+1` closes, `-1` opens, `release(steps)`
  drops). Check `task_progress` after each command."""

RECOVERY = """A VLA chunk `'cap'` alone is not failure: after one no-contact VLA call with no
semantic progress, continue the identical full-task call once; only after two
consecutive calls with zero contact and zero progress should you re-localize and
perform a bounded base or arm re-stage (`navigate_to`, `move_base`, or
`move_to`) before starting a fresh VLA sequence (`vla_desync=true`)."""

SUCCESS = (
    "Only native `state.success == true` confirms task completion "
    "(`task_progress` tracks intermediate milestones). Stop acting on "
    "`state.success == true` or budget exhaustion, and call "
    '`finish(status="success", summary=...)` once on native success or '
    '`finish(status="stuck", summary=...)` if unsolved.'
)

USER_MODE = (
    "Call `view_env_state(step=0)`, localize task objects and fixtures, "
    "solve the episode without `reset`, and call `finish`."
)


def _memory_file_list(variables: Mapping[str, object] | None) -> str:
    if (
        variables is not None
        and variables.get("memory_dir")
        and variables.get("task_name")
        and Path(str(variables["memory_dir"])).expanduser().is_dir()
    ):
        selection = memory_from_variables(variables)
        return "\n".join(f"- {selection.root / name}" for name in selection.selected)
    return _DEFAULT_MEMORY_FILES


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the RoboCasa evaluation system prompt."""
    initialization = f"{INITIALIZATION_HEADER}\n\nAvailable memory files:\n{_memory_file_list(variables)}"
    return shared_evaluate.system_prompt(
        role=ROLE,
        runtime=RUNTIME,
        initialization=initialization,
        perception=PERCEPTION,
        action=ACTION,
        recovery=RECOVERY,
        success=SUCCESS,
    )
