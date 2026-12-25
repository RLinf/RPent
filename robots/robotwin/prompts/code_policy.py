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

"""RoboTwin operating knowledge for code policies."""

from robots.robotwin.prompts.system import motion_guidance
from rpent.prompt.utils import PromptNode

PERCEPTION = """Use the head view as semantic authority for identity,
distractors, destinations, language relations, and global progress. Use the
matching current wrist view to refine geometry for that same chosen candidate;
do not let it silently switch to a look-alike. Pair RGB and world maps from the
same step, view, and resolution. World maps are [row,col] -> [x,y,z] metres and
may contain NaN; visible surface points are not automatically object centers.
Relocalize after occlusion, contact, or substantial arm/object motion."""

TASK_FAMILIES = """Apply a playbook only when the current task_language and
observed goal match it:

- Pick/place or spatial relation: bind manipulated object, reference or
  destination, requested relation, and arm separately. Require a verified hold
  before transport. Release only when the object is supported at the correct
  destination/relation; then verify separation, stability, and arm clearance.
- Button or short contact: distinguish the physical control from nearby visual
  markings, make one guarded contact, and immediately check for the intended
  change.
- Articulated object: establish affordance contact, retain contact while moving
  in the mechanism's direction, and verify lid/door/hinge state change before
  releasing. Do not apply long actuation rules to a momentary button press.
- Ranking or stacking: follow the language-specified order. Mark each correct
  relation protected and keep later paths and actions away from it. Ranking
  does not imply vertical stacking or analytic per-object control.
- Bimanual or multi-object: track each hand's content and ownership. Preserve
  useful continuous VLA coordination; for a true handover, verify receiver hold
  before giver release. A task name alone does not prove that handover is
  required.
- Orientation or hold: verify the requested orientation while the object stays
  controlled. Do not release when the language requires holding, lifting,
  shaking, or maintaining a pose.
- Container: distinguish an interior from a rim or nearby support. Release only
  after the object body crosses the opening and is internally supported. Do not
  apply containment rules to a pad, plate, scale, skillet, or stand."""

WAM_WORKFLOW = (
    "Inspect view_env_state at step 0. Call wam_act for one chunk, "
    "then inspect the new state and images before continuing. Omit prompt to use "
    "the native task; supply a grounded subtask only when needed. "
    "Stop acting when the episode ends. Use native eval_success to judge full-task "
    "success, and call finish with the observed outcome."
)

LINGBOT_WORKFLOW = """
`lingbot_act` uses the original instruction and current images in chunks of
50 native actions. Use one chunk near contact, two for stable progress, and
three only for a continuous phase already progressing. Use it for grasp,
handover and contact-rich motion. Script free-space transport, staging,
release and retreat after verifying the previous phase. When progress stalls,
observe and change the staging variable that blocks the next phase.
"""


def system_prompt(
    *, policy_kind: str | None, default_arm: str = "right"
) -> dict[str, PromptNode]:
    """Return RoboTwin's observation and control conventions."""
    return {
        "State and success": """
Follow the task instruction and the named arm. For the latest recorded state
without images, use `s = robo.data_state()`. Read `s["robot"]["arms"][arm]` for
`eef_position_world_m`, `eef_quaternion_xyzw` and `native_gripper_target`.
Match images by `observation_id`. Check `s["episode_status"]` for
`eval_success` and remaining steps (`step_lim - take_action_cnt`).
After actions, check `log.result` and `state["robot_state"]`. Stop motion on
native success or truncation. There is no reset.
""",
        "Frames and motion": f"""
World x runs across the table (left arm at negative x), y away from the
robot, z up. Native poses and `move_to` use metres and [w, x, y, z] quaternions.
Sample the scene's table height. `move_to` targets the wrist link, 0.12 m
behind the TCP along the observed approach axis. `rotate_wrist` sweeps that
same offset, so rotate a held object in small increments at clearance height
and verify the hold.

{motion_guidance(default_arm)}
Motion preserves the gripper command by default.
Gripper state is a command. Confirm that the target moves with the TCP
during a small lift. Check `stop_reason` and `final_dist_m`; a plan can fail
or stop early. Near contact, change z by 5–10 mm with at most 8 substeps per
move. Stop on failure, no progress, drift or native success.
""",
        "Perception": PERCEPTION
        + """
`sample_world_xyz` returns a local window median; `query_world_map` gives
box extent and median. Use interior pixels and refresh with `render` if
needed before sampling.
""",
        "Task checks": TASK_FAMILIES,
        "Action model": {"wam": WAM_WORKFLOW, "vla": LINGBOT_WORKFLOW}.get(policy_kind),
    }
