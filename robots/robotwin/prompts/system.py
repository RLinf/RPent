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
    "Control the dual-arm Aloha-Agilex robot (`qpos14`: 6 arm joints + 1 "
    "normalized gripper per arm, `0` = closed, `1` = open) in a "
    "`{{task_config}}` episode to satisfy `task_language`."
)

EVAL_ACCESS = (
    "Use only curated references under {{memory_dir}}; do not inspect other attempts."
)

READ_ORDER = """Start with `view_env_state(step=0)` and its head image. When present, read
{{memory_dir}}/task-specific/{{reference_tag}}.json (semantic phase plan),
{{memory_dir}}/task-specific/{{reference_tag}}_recipe.jsonl (action types and
VLA chunk cadence, never coordinate replay), and {{memory_dir}}/MEMORY.md
plus at most 1-3 relevant leaves before acting."""

PERCEPTION = """Use the head view as semantic authority for object identity, distractors,
destinations, and spatial relations; use the matching current wrist view only
to refine grasp, contact, insertion, or release geometry for that same
head-selected candidate. Query world maps (`sample_world_xyz`,
`query_world_map`) at `[row, col]` from the exact step, view, and resolution
whose RGB supplied the pixels; values are world `[x, y, z]` metres and may
contain `NaN`."""

CONTROL = """Use 1 VLA chunk near contact, near success, instability, or for small
corrections; 2 for steady progress; 3 only for a recipe-supported continuous
phase already moving smoothly. Prefer VLA for contact-rich grasps,
receiving-arm grasps, bimanual coordination, insertion, hanging, and tool use;
do not interrupt productive VLA contact with speculative primitives.

Use analytic primitives (`move_to`, `rotate_wrist`, `set_gripper`, `release`)
after verified state for free-space transport, staging, retreat, release, or
one small physical-shaping step, and re-observe after every primitive:
- `move_to` targets EEF pose (world `[x, y, z]` m, quaternion `[qw, qx, qy, qz]`);
  EEF and TCP differ by an offset, so never send a raw object surface point as
  an EEF contact target. Preserve gripper and orientation while holding.
- Guarded low approaches: near the table, rim, button, hinge, stack, or other
  arm, never queue unobserved low waypoints; step `z` by `0.005-0.010 m`
  (`<= 8` planner substeps) from the achieved pose and re-observe each step.
- `rotate_wrist` fixes EEF `xyz` while the EEF-to-TCP offset sweeps the TCP and
  held object through an arc; rotate only after a verified hold at a safe
  clearance height in small increments.
- Track each arm's held object; for a true handover verify receiver hold before
  giver release (`handover` in `task_name` does not require handover unless
  `task_language` asks for it). A pad, plate, scale, skillet, or stand is a
  flat support, not a container."""

BUDGET = """Track `remaining_steps = step_lim - take_action_cnt` (`10000` is a safety
ceiling; use the same-task recipe's phase count as the complexity prior).
Compare requested vs achieved EEF pose and residual distance after `move_to`:
if planning fails, `z` stalls, or two identical analytic moves make no progress,
retreat to safe clearance, re-observe, and change one variable (waypoint,
height, or orientation)."""

SUCCESS_SIGNAL = "Only a fresh `TASK_ENV.eval_success=true` confirms success."
SUCCESS = (
    SUCCESS_SIGNAL
    + " Stop acting on native success or step exhaustion, check status, and call finish once."
)
