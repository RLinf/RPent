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

"""ARX5 tool receipts and examples for the stateless Python planner."""

from collections.abc import Mapping

from rpent.prompt.stateless_code import StatelessCodePrompt

_GROUND = """g = robo.ground(query=surface_description, camera="head")
point = g.get("xyz") if g.get("found") is True and not g.get("error") else None"""

_MOVE = """r = robo.move_delta(arm=arm, dxyz=delta_m)
receipt = r.get("tool_result") or {}
completed = (not r.get("error") and not receipt.get("error")
             and receipt.get("ok") is True and receipt.get("status") in ("completed", "completed_within_tolerance", "completed_with_pose_error"))
arrived = completed and receipt.get("goal_reached") is True"""

_GRIPPER = """c = robo.set_gripper(arm=arm, mode="close")
grip = c.get("tool_result") or {}
contact = (not c.get("error") and not grip.get("error")
           and grip.get("ok") is True and grip.get("status") == "stationary_contact")
opening_rad = c.get("state", {}).get("arms", {}).get(arm, {}).get("gripper_position_rad")"""


def code_system_prompt(
    variables: Mapping[str, object] | None = None,
) -> StatelessCodePrompt | None:
    """Describe the dictionaries returned inside an ARX5 Python cell."""
    variables = variables or {}
    if variables.get("planner") != "stateless":
        return None
    only_arm = variables.get("arx_only_arm")
    arm_rule = (
        f'Only command arm="{only_arm}", including its gripper.'
        if only_arm in ("left", "right")
        else "Use only the arms authorized by the task."
    )
    return StatelessCodePrompt(
        runtime_rules=f"""Use only listed robo methods with keyword arguments. {arm_rule}
Positions and deltas refer to the gripper center in table metres. For move_pose,
omit quaternion_xyzw to preserve wrist orientation. Check the path against both
arms and the workspace. Stop on controller faults, uncertain execution, conflicting
feedback or operator cancellation. End the cell to inspect fresh images.""",
        persistence_and_budget="""max_cells covers the task. max_act_calls and timeout_s apply per cell.
An exception after a call does not undo physical motion. Check the latest measured
pose, gripper, images and history before replanning. Never replay an accepted cell.
Call robo.finish(status="success", summary=summary) only when current images and
confirmed measurements demonstrate the requested outcome. If safe progress is
impossible, finish with status="stuck" and explain why.""",
        sections={
            "ARX5 EXAMPLES": f"""Independent examples. Define arm, surface_description and delta_m from the task and current observation before use.
Locate one visible surface. If point is None, re-evaluate the images. A surface point alone does not define a grasp pose.
{_GROUND}

Check a translation. Apply the same receipt check to robo.move_pose(arm=arm, xyz=target_m) and robo.move_path(arm=arm, waypoints=points_m).
{_MOVE}
If replan_required is true, end this cell immediately. Inspect the new images and measured pose in the next turn.
stationary_partial means the arm stopped short. Do not push farther, close the gripper or claim success. Plan a clear retreat or stop.
completed_ik_half_step reached only a midpoint. Replan from that point before grasping.
If goal_reached is false, do not grasp. Inspect the measured pose and replan or stop.
Check that the measured pose permits the next action. Stop on unexpected contact or resistance.

Check a requested gripper closure. Inspect new images and measured feedback for retention before lifting.
{_GRIPPER}""",
        },
        return_contract={
            "ground": "Direct dictionary with found, frame, camera, pixel_xy and observation_id. On success xyz is [x, y, z] in table metres. Missing depth or localization can leave xyz absent.",
            "action": "move_pose, move_delta, move_path and set_gripper normally return state, images metadata and tool_result. Read status inside tool_result. Errors can also appear at the top level. Check both before continuing.",
            "motion": "ok describes command execution. goal_reached describes endpoint accuracy. completed_ik_half_step means partial motion. Measured errors may include tcp_error_mm, j6_error_mm and orientation_error_deg.",
            "gripper": "Check tool_result.ok and status. stationary_contact indicates a stationary partial closure. Neither contact nor a completed command proves object retention.",
            "state": "Read state.arms[arm] for tcp_xyz, quaternion_xyzw, gripper_position_rad, controller_ready and motion_limits. Determine task completion from physical evidence.",
            "terminal": "robo.finish ends the task. Supply status and a factual summary.",
        },
    )
