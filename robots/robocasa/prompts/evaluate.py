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

from robots.robocasa.memory import memory_from_variables
from rpent.prompt import evaluate as shared_evaluate
from rpent.prompt.utils import PromptNode

ROLE = (
    "Control the mobile-base PandaOmron in RoboCasa365 kitchen task "
    "`{{task_name}}` to satisfy `task_language`."
)

RUNTIME = (
    "Read only the authorized memory files listed below; never inspect root "
    "`MEMORY.md`, `_internal/`, or other tasks."
)

INITIALIZATION_HEADER = """Call `view_env_state(step=0)` (`task_language`, `task_progress`, 3 camera views)
and read the listed memory files via `read_text_file` as strategy priors; re-ground
all coordinates in this kitchen."""

_DEFAULT_MEMORY_FILES = (
    "- {{memory_dir}}/task-specific/{{task_name}}_s0.json\n"
    "- {{memory_dir}}/task-specific/{{task_name}}_s0_recipe.jsonl\n"
    "- {{memory_dir}}/task-specific/{{task_name}}.md\n"
    "- {{memory_dir}}/global/GLOBAL_MEMORY.md"
)

PERCEPTION = """Kitchen `xy` spans `0-6 m` (counters `z ≈ 0.9 m`), arm reach `~0.8 m`:
- `agentview`: semantic authority; sample 3-8 interior pixels via
  `back_project_batch` (`summary.median_xyz`) or scan bands via `query_world_map`
  (`z_min=0.85, z_max=0.95` for counters).
- `wrist`: close-range (`< 20 cm`) refinement.
- `navview`: floor clearance (`query_world_map(camera="navview", z_min=0.0, z_max=0.12)`).
Re-localize after driving the base or changing torso height because the arm frame moves."""

ACTION = """- Base (`navigate_to`, `move_base`, `move_base_relative`): beyond `~0.8 m` reach, drive with
  `navigate_to(xy, tol)` (`tol ≈ 0.6 m`, check heading) and `move_base`
  (`forward <= 0.4`, `turn <= 0.3`, `steps <= 20`) for fine alignment.
  Use `move_base_relative([forward_m, lateral_m, yaw_rad])` for measured
  travel in the starting base frame. The last step brakes.
  In `move_base` and `move_base_relative`, positive lateral moves left (+Y)
  and positive yaw turns counterclockwise.
- `move_torso(delta_m=0.03)` raises the arm mount 3 cm while preserving the
  arm pose relative to it. Check `state.torso_position_m` and `state.torso_limits_m`.
- RLDX VLA (`rldx_skill` full-body, `rldx_arm` base-clamped): pass the complete
  live `task_language` verbatim (never shorten/paraphrase) and omit `max_chunks`
  / `settle_patience`. While contact, hold, fixture motion, or `task_progress`
  continues, repeat the identical VLA call without manual primitives (manual
  calls reset VLA history and set `vla_desync=true`).
- Arm primitives (`move_to`, `move_delta`, `rotate_pitch`, `set_gripper`,
  `release`, `scripted_grasp`): omit `gripper` in `move_to` while carrying so it
  defaults to `'hold'` (`+1` close, `-1` open, `release(steps)` drop).
  For a 5 mm adjustment along world x, use `move_delta([0.005, 0, 0], tol=0.003)`.
  To rotate in place by 0.1 rad about world Z, use
  `move_delta(rotation_vector_world=[0, 0, 0.1], ori_tol=0.02)`.
  Use `move_pose(quaternion_xyzw=q, xyz=p)` for an absolute world TCP pose.
  Read `state.tcp_quaternion_xyzw` for the TCP orientation. Omit xyz to rotate in place."""

RECOVERY = """A VLA `'cap'` alone is not failure: after one no-contact, no-progress call,
repeat the identical VLA call once; only after two consecutive zero-contact,
zero-progress calls re-localize and re-stage (`navigate_to`, `move_base`, or
`move_to`) before starting a fresh VLA sequence."""

SUCCESS_SIGNAL = (
    "Only `state.success == true` confirms success (`task_progress` is partial)."
)
SUCCESS = (
    SUCCESS_SIGNAL + " Stop on `state.success == true` or budget exhaustion, and call "
    '`finish(status="success"|"stuck", summary=...)` once.'
)

USER_MODE = (
    "Inspect `view_env_state(step=0)`, solve without `reset`, and call `finish`."
)


def _memory_file_list(variables: Mapping[str, object] | None) -> str:
    if (
        variables is not None
        and variables.get("memory_dir")
        and variables.get("task_name")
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
