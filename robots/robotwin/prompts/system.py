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

"""RoboTwin robot-specific additions to the shared manipulation workflow."""

ROLE = (
    "Control the dual-arm Aloha-Agilex (`qpos14`: 6 joints + 1 normalized "
    "gripper per arm, `0`=closed, `1`=open) in `{{task_config}}` to satisfy "
    "`task_language`."
)

EVAL_ACCESS = "Read only curated references under {{memory_dir}}."
WAM_ACCESS = "Use only local references under {{memory_dir}}."

READ_ORDER = """Start with `view_env_state(step=0)` (head RGB). Read, when present,
{{memory_dir}}/task-specific/{{reference_tag}}.json (phase plan),
{{memory_dir}}/task-specific/{{reference_tag}}_recipe.jsonl (action types and
phase cadence, never coordinates), and {{memory_dir}}/MEMORY.md plus 1-3
relevant leaves before acting."""

PERCEPTION = """Head view is semantic authority for identity, distractors, targets, and
relations; wrist views refine local contact/grasp/release geometry for that
same candidate. {world_lookup}"""

WORLD_MAP_LOOKUP = """Query `sample_world_xyz` / `query_world_map` at `[row, col]` on
the matching step, view, and resolution (returns world `[x, y, z]` m; may be `NaN`)."""

RGBD_LOOKUP = """Use `[row, col]` from the recorded image at the matching
step and camera to look up world `[x, y, z]` in metres."""

CONTROL = """Prefer the action model for contact-rich grasps, handovers, bimanual
coordination, insertion, hanging, and tool use without speculative primitive
interruptions.

Analytic primitives (`move_to`, `rotate_wrist`, `set_gripper`, `release`) handle
verified free-space staging, transport, retreat, release, or one small shaping
step (re-observe after each):
- `move_to` commands EEF `[x, y, z]` m + `[qw, qx, qy, qz]`; EEF != TCP, so
  offset EEF targets from raw surface points and preserve grip/orientation while holding.
- Guarded low approaches: near tables, rims, buttons, hinges, stacks, or the
  other arm, step `z` by `0.005-0.010 m` (`<= 8` substeps) and re-observe each step.
- `rotate_wrist` holds EEF `xyz` while the EEF-to-TCP offset sweeps an arc;
  rotate in small increments only at safe clearance after verifying the hold.
- Track each arm's held object; verify receiver hold before giver release in
  handovers. Pads, plates, scales, skillets, and stands are flat supports, not containers."""

BUDGET = """Track `remaining_steps = step_lim - take_action_cnt` (`10000` is a safety
ceiling; use recipe phase count as complexity prior). Check requested vs
achieved EEF pose after `move_to`; on planning failure, `z` stall, or two
no-progress analytic moves, retreat to clearance, re-observe, and change one
variable."""

SUCCESS_SIGNAL = "Only fresh `TASK_ENV.eval_success=true` confirms success."
SUCCESS = (
    SUCCESS_SIGNAL
    + " Stop acting on native success or step exhaustion, check status, and call finish once."
)
