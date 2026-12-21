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

"""RoboCasa operating knowledge for code policies."""

from rpent.prompt.utils import PromptNode

LOCALIZATION = """
PRIMARY TOOL — back_project_batch: Pass a list of [row, col] pixels from the
calibration-frame agentview image. Always sample 3-8 pixels firmly on the object's
top surface and use the returned summary.median_xyz as the object's world coordinate.
Avoid thin rims, edges, and table-gaps.

FINDING OBJECTS — query_world_map: Use z_min/z_max to find objects at specific
heights. Typical: z_min=0.85, z_max=0.95 finds countertop objects.
Use camera='navview' with z_min=0.0, z_max=0.12 to find walkable floor.

CAMERA IMAGE ROLES:
- calibration_frame agentview: USE THIS IMAGE for back_project_batch pixel picking.
  The pixel coordinates map directly to the world map.
- nav_view: Base-mounted forward-down camera. Floor pixels (z≈0) are walkable.
- wrist: Eye-in-hand camera. MOVES with gripper. Good for close-range refinement.

TIP: Sample several pixels on the object and median their xy for robustness.
A single pixel may hit a background gap or edge.
"""

NAVIGATION = """
Use navigate_to for long-range base movement. Give the target's world (x, y)
in meters. Set tol to the desired approach distance plus half the object's depth.
If the base starts within tol it stays still. Check heading before reaching.

Use move_base for fine adjustments (small turns, short forward/backward nudges).
Keep each move_base modest: forward ≤ 0.4, turn ≤ 0.3, steps ≤ 20.
For measured travel use move_base_relative([forward_m, lateral_m, yaw_rad])
in the starting base frame. The last step brakes.

Use the navview camera to check if the path ahead is clear. The navview world map
shows floor pixels at z≈0; query_world_map(z_min=0.0, z_max=0.12, camera='navview')
finds walkable floor.
"""

GRIPPER_RULES = """
GRIPPER RULES:
- For CARRYING a grasped object: OMIT the gripper parameter (it defaults to 'hold',
  which maintains the current finger width without crushing the object).
- +1 = actively close the gripper.
- -1 = actively open the gripper.
- 'hold' = maintain current finger width (safe for carrying).
- set_gripper reports completed when all steps ran. Verify the grasp before lifting.
- release(steps) is the safe way to drop an object.
- Carrying with -1 silently drops the object.
"""


def system_prompt(*, action_model: bool = True) -> dict[str, PromptNode]:
    """Return RoboCasa's observation and control conventions."""
    return {
        "State and progress": """
Read `task_language` and `task_progress` from the observation. Native success
is `robocasa_terminated`. The `state` fields `robot0_eef_pos`,
`robot0_eef_quat`, `robot0_base_pos`, `robot0_base_quat` and
`robot0_gripper_qpos` describe the robot. Positions are in world metres, z up,
with [x, y, z, w] quaternions. Pair pixels with the same camera and step;
world maps older than 25 steps are deleted. Re-localize after base motion,
contact or a VLA run. Use wrist refinement for the same agentview target.
""",
        "Localization": LOCALIZATION,
        "Navigation": NAVIGATION
        + """
The arm reaches about 0.8 m from the base. Navigation has no path planner.
On `stuck`, back off and try a clear approach. Positive raw lateral moves
right and positive turn rotates counter-clockwise in the base frame.
""",
        "Gripper": GRIPPER_RULES,
        "Arm": """
Read `ok`, `final_dist` and `eef` from `log.result` after a move. Split
moves longer than 0.30 m. Near contact, approach vertically in 5–10 mm
increments with `move_delta`, `step_clip=0.012` and `tol=0.003`.
To also rotate by 0.1 rad about world X, pass `rotation_vector_world=[0.1, 0, 0]`
and check `orientation_error_rad` against `ori_tol` (default 0.05 rad).
Use `move_pose(quaternion_xyzw=q, xyz=p)` for an absolute world TCP pose.
Read `state.tcp_quaternion_xyzw` for the TCP orientation. Omit xyz to rotate in place.
`move_torso(delta_m=0.03)` raises the mount 3 cm and keeps the arm pose relative
to it. Check `state.torso_position_m` and `state.torso_limits_m`, then re-localize.
On a stall, change the approach or move the base closer. `rotate_pitch` is relative. Confirm
that a grasp moves the target during a small lift before carrying it.
Use task progress to verify articulation and control changes. Preserve
completed relations, verify position after release and recover in place.
""",
        "Action model": """
Pass the live `task_language` as the prompt to `rldx_skill` (arm and base) or
`rldx_arm` (base clamped). Keep chunk and settling defaults. Manual moves
invalidate frame history (`vla_desync`), so continue a capped skill while
contact (`grasp_contact`, `held_apart`) or `task_progress` supports it.
After two unproductive calls, re-observe and change one staging variable.
"""
        if action_model
        else None,
    }
