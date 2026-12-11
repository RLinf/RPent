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

"""LIBERO operating knowledge for code policies."""

from robots.libero.skills.registry import skill_selection_summary
from rpent.prompt.utils import PromptNode

SKILL_SELECTION = (
    "Match the task instruction to an available skill first and call it directly "
    "using the overview observation and pixel coordinates -- every skill measures "
    "3D surface heights, normals, cavities, and grasp geometry internally from the "
    "calibrated RGB-D frame, so prefer invoking the matching skill before writing "
    "manual depth-probe/motion scripts:\n"
    f"{skill_selection_summary()}\n"
    "For multi-step tasks, chain skills directly: inspect the returned latest "
    "step and state after each skill (requesting `agentview_high.png` when you "
    "need fresh pixel coordinates), and pass updated visual `[row, col]` points "
    "to the next skill. A `needs_continuation` status with no error indicates an "
    "intermediate stage completed; if a skill returns an error or stalls, inspect "
    "its returned geometric diagnostics (`phase`, `poses`, `moves`, `eef_xyz`, "
    "`aperture_m`, `recovery`) and the latest observation to decide whether to "
    "re-point the skill or adapt directly with `back_project`, `segment`, "
    "`view_env_state`, or `move_to`/`move_pose` primitives. When "
    "`agentview_som.png` and `som_regions` are present, you may pick numbered "
    "region `[row, col]` centers (or read coordinates from the grid) directly as "
    "`target_point`/`destination_point`, and prefer `segment(point=[row, col])` "
    "when text-prompt segmentation is uncertain."
)

CONTROL = """
Read `task_language` from the observation and `robot0_eef_pos`,
`robot0_eef_quat`, `robot0_gripper_qpos` and `object_names` from its
`state`. The action payload is in `log.result`. Task success is the native
`terminated` flag. Compare motion `final_dist_m` with your requested `tol`.

World z is up, positions are in metres and angles in radians. Robot left
is +y and appears on the right of agentview. Use agentview to select the
target and destination by appearance and relation; only inspect the wrist
camera when falling back to raw primitives after a skill fails. `object_names` supplies no pose.

When falling back to raw primitives (no matching skill), use the current image to select visible surfaces. If segmentation helps,
pass a short name and a visible `fallback_point` to `segment`. After a
failed text search on a frame, use `segment(point=...)` on a clear candidate
or measure it directly. When a crucial surface is hidden, use another view.
When falling back to raw primitives, read table height from the scene. Re-localize after contact. Open with gripper=-1, close and
carry with gripper=1 on every move, including `move_pose`. The sum of the
absolute finger positions is about 0.08 open, 0 closed on air and 0.01–0.05
when holding.

Use waypoints for x/y travel over 0.30 m. Approach and retreat vertically
when the entire gripper and wrist have clearance along the path.
Use `step_clip` of 0.025 in free space and 0.012-0.015 for fine or
contact-sensitive approaches. Change the approach or use `move_pose` when `move_to` stalls
near a cabinet or shelf. Recover in place from fresh observations.
"""

VLA_SKILLS = """
Pre-position 15-20 cm above the object for `pi0_pick` (or start from home
pose). Pass the target description and spatial context cleanly. Use conservative
`lift_thresh` (`0.05-0.08` depending on object height), verify lift and jaw
aperture independently, and firm the hold with bounded `set_gripper` steps
matching object compliance. Script carry and release at safe obstacle clearance,
and use bounded `pi0_doubled` calls for contact-rich phases with explicit
alignment between calls.
"""

NO_AM = """
Use the task and calibrated observation when supplied. Group robot calls in a
cell until progress depends on new visual evidence or a different plan.
After each action, check the error, episode flags and applicable numeric
feedback before continuing. When the
next action is uncertain, report the blocking result and request a current image
only when it helps resolve the decision.
"""

def system_prompt(
    *,
    policy_kind: str | None = "vla",
) -> dict[str, PromptNode]:
    """Return LIBERO conventions and the selected control strategy."""
    return {
        "Choosing skills": SKILL_SELECTION,
        "Observation, perception and motion": CONTROL,
        "Grasp strategy": {
            None: NO_AM,
            "wam": "Use bounded `robo.wam_act` chunks and check native termination.",
            "vla": VLA_SKILLS,
        }[policy_kind],
    }
