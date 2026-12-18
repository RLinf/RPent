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

"""RoboCasa student instructions and the mobile composition schema."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy

from components.tools.lento.state_format import move_delta_guidance
from rpent.prompt.stateless_code import (
    LEGACY_HISTORY_INPUT_GUIDANCE,
    STATELESS_RETURN_CONTRACT,
    STRUCTURED_FULL_FEEDBACK_HISTORY,
    StatelessToolPresentation,
    stateless_code_json_api_reference,
)
from rpent.prompt.utils import format_prompt

_TITLES = {
    "finish": "Finish",
    "ground": "BenchGround",
    "move_base": "MoveBase",
    "move_delta": "BenchDelta",
    "move_pose": "BenchMove",
    "move_torso": "MoveTorso",
    "navigate_to": "Navigate",
    "set_gripper": "BenchGripper",
}
PRIMITIVES = (
    "move_pose",
    "move_delta",
    "set_gripper",
    "finish",
    "move_base",
    "navigate_to",
    "move_torso",
    "ground",
)
MOTION_ROLES = {
    "move_pose": "arm",
    "move_delta": "arm",
    "set_gripper": "arm",
    "move_base": "base",
    "navigate_to": "base",
    "move_torso": "torso",
}
PARALLEL_DESCRIPTION = "Two or three distinct parts: arm (move_pose/move_delta/set_gripper), base (move_base/navigate_to), torso (move_torso). No duplicate part. With an arm ACT, base gripper must be hold or zero; arm owns gripper."
_RETURNS = {
    **STATELESS_RETURN_CONTRACT,
    "navigation": "result.execution retains native navigation feedback. navigate_to: ok bool, final_dist/moved meters, base_pos world meters, steps int, optional stuck bool. move_base: position_error_m meters, yaw_error_rad radians; start_world_xyyaw/goal_world_xyyaw/final_world_xyyaw are [world x meters, world y meters, yaw radians]; metric_goal_reached bool, steps int, stop_reason str. Use post-ACT state.robot.base for current pose. move_base world XY describes the mobile-model joint pivot; navigate_to and state.robot.base use the native observation origin. These origins can differ; do not substitute move_base.final_world_xyyaw as navigate_to.xy. Partial movement can occur on failure; no obstacle-aware planner is implied.",
    "move_torso": "result.execution: position_m, target_position_m, start_position_m, displacement_m, position_error_m, reached, control_steps and arm_mount_hold. Limits are checked before motion. The arm follows the moving mount unless an explicit arm ACT is composed.",
    "parallel": "result.children follows input order, with ACT, status, requested_steps, executed_steps, and measured reached/position_error_m/yaw_error_rad for base or reached/final_dist_m/orientation_error_rad for arm movement. set_gripper provides commands_completed and pose_hold_reached; completion requires its control duration and world-TCP hold, never a possession verdict. shared_step_limit is the MINIMUM of all child control budgets; no budget is extended. All goals use group-start state. Torso reports position_m, target_position_m, displacement_m, position_error_m and reached. Without an arm ACT, the arm follows its moving mount; execution.arm_mount_hold reports the tracking error. One observation/map refresh follows the group. Preparation failure means zero motion; partial or unknown steps are never replayed. Gripper belongs to the arm ACT if present, otherwise the base ACT or implicit hold; hold width is captured once. Consumes one ACT unit per child and one Python tool call.",
}


def _api(v: Mapping) -> str:
    tools = v["_stateless_robot_tools"]
    presentations = {
        name: StatelessToolPresentation(
            title=title, omit_description=True, strip_def_descriptions=True
        )
        for name, title in _TITLES.items()
    }
    api = json.loads(
        stateless_code_json_api_reference(
            (tool for tool in tools if tool.name != "parallel"),
            sorted(v["_stateless_data_tools"], key=lambda t: t.name != "data_state"),
            pointing_mode="molmo",
            tool_presentations=presentations,
            return_contract=_RETURNS,
        )
    )
    status = api["methods"]["finish"]["properties"]["status"]
    status["description"] = status.pop("description")
    choices = []
    for name, method in api["methods"].items():
        if name not in MOTION_ROLES:
            continue
        arm = method["properties"].get("arm")
        if arm:
            arm["anyOf"][0] = {"enum": ["right"], "type": "string"}
        child = deepcopy(method)
        tag = {"enum": [name]} if name == "move_pose" else {"const": name}
        child["properties"] = {
            "primitive": {**tag, "title": "Primitive", "type": "string"},
            **child["properties"],
        }
        child["required"].insert(0, "primitive")
        choices.append(child)
    api["composition"] = {
        "parallel": {
            "type": "object",
            "additionalProperties": False,
            "required": ["actions"],
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 3,
                    "items": {"oneOf": choices},
                    "description": PARALLEL_DESCRIPTION,
                }
            },
        }
    }
    return json.dumps(api, ensure_ascii=False)


_CORE_SECTIONS = {
    "Python execution": """Use the registered python(code=...) tool to submit
exactly ONE complete Python cell per decision for a persistent task-local session.
Output only this tool call, without surrounding prose or Markdown fences. The
complete validated tool call is the end-of-code marker; no DONE sentinel is used.
The tool acknowledges accepted=true and cell_id only; it does NOT execute code.
After acknowledgement the host ends model generation, executes the accepted
cell, and supplies execution results and current images in the NEXT decision.
Do not submit a second cell or infer success from acceptance. You may repair a
syntax/validation error before acceptance. Never resubmit an accepted cell.
Within the cell, robo methods still execute synchronously and return real ACT
results for subsequent statements and conditionals. stdout and stderr are audit-only
local logs and are NEVER included in model feedback. Do not use print(...) to
report observations or analysis to the next decision. The host supplies structured
ACT receipts, exceptions and current state instead. Variables, imports and functions persist between
cells and ordinary Python exceptions. No variables survive a task reset or an
interrupted worker. Each robo call executes immediately and returns real results;
do not rediscover tools or use shell/network/hidden simulator services.

robo exposes only the methods in the API reference. Call them with keyword
arguments. The adapter fixes primitive, validates the current V3 schema and
executes the original ACT. Computed dxyz/angles/offsets are allowed. In Molmo
mode with ground enabled, absolute movement requires target.query and optional
offset_xyz; direct xyz is disabled, even if computed from ground. Direct xyz is
available in Astra mode or with grounding disabled, following native V3. Results
are dictionaries: r['result'] is the original ACT receipt; r['state'] is the
updated V3 snapshot. Check status and the actual evidence after each action.
Ordinary failures return dictionaries, not ActFailed exceptions. A completed
motion does not prove holding or task completion; errors can follow partial motion.

data.state() reads the current cached V3 state as an independent dictionary,
with the same structure as an ACT state. It never moves the robot, steps the
simulator, captures images or refreshes maps. Uninitialized state raises an error.
No context or previous_cell is injected. Limits are in this API reference.
After movement use the returned state or call data.state() again. Saved snapshots
do not update themselves. Persistent variables/arrays remain historical;
check observation_id before reusing measurements. data.read(ref) reads authorized
RGB/depth/calibration arrays as NumPy copies. References remain valid within the
cell and expire at its end; loaded arrays can persist but keep their old meaning.
No derived image output is supported. Original configured camera images and their
observation IDs are supplied to the next model decision after a cell ends. End the cell when you need to
inspect images before deciding; use bounded loops for numeric feedback.

V3 motion boundaries own observation and semantic-map refresh. There is no
observe ACT and repeated ground uses the current cached RGB-D. Move the wrist
with move_pose/move_delta for a new view. curobo_pick is disabled. Do not infer
that native servo motion is collision-checked. Use only the advertised API.

Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, finger/contact feedback
and current images; change viewpoint, approach, orientation, waypoint or grasp
strategy instead of blindly repeating a failed motion. Do not claim success
without the native verdict. Host-enforced unknown execution and external stops
still apply; never bypass them.

budget.task_cells_remaining is the authoritative remaining cell count for this
task. max_cells is the TOTAL TASK cell budget. max_act_calls and timeout_s are
PER-CELL execution limits and reset in the next cell. Total actions_executed can
exceed max_act_calls without exhausting the task. When this cell's allowance is
nearly used, end the cell normally and continue in the next decision. Use finish(status="success") when native success is confirmed. Reserve
finish(status="stuck") for an explicitly exhausted task budget or host terminal
state; the host normally stops such tasks automatically. Do not call it early.
Write finite loops and explicit checks within each cell's allowance.
Timeout or worker failure stops and drains the active ACT, discards variables,
and allows a fresh cell only after recovery. Completed physical actions are
never rolled back or automatically replayed. Inspect current state before recovery.
External cancellation stays stopped until the host explicitly resumes. finish
ends the task only when accepted by V3; native episode termination also blocks
later ACTs, even if Python catches an exception. Python is not an OS sandbox.""",
    "Robot and observations": """Control RoboCasa PandaOmron mobile manipulator using the advertised Lento interface. The task and API reference are fixed. Each update provides current state and calibrated RGB images from agentview, wrist, navview. Use measured world XYZ and radians.""",
    "Gripper": """Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a
fresh observation; move a wrist camera with move_pose to inspect another view.
Use only the primitives listed in Capabilities and the API reference.
gripper=0 or 'hold' preserves the actuator target/preload, not zero force.
-1 opens; +1 closes. The native motion primitives remain usable after grasping.""",
    "Grounding": """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
move_pose.target with query, camera and optional offset_xyz. A previous ground
result does not authorize direct xyz; use its descriptive target again.
Orientation-only move_pose and relative move_delta remain available.
Treat Molmo as your spatial pointing eyes. You can request a particular visible
point by describing it precisely, not just an object name: identify the object
by color/shape/markings, its position relative to visible landmarks, the exact
part (handle midpoint, rim corner, exposed edge, interior floor), and nearby
look-alikes to exclude. Name the camera whose current image you are describing.
For example: target={query:"midpoint of the exposed gray handle on the lower
open drawer, below the bowl, not the upper drawer handle",camera:"wrist",
offset_xyz:[0,0,0.05]}. Do not assume only category centers can be selected.
Molmo can locate many such visible points, including useful placement surfaces;
if uncertain, improve the description or viewpoint instead of inventing world
XYZ or hiding an absolute target inside offset_xyz. Offsets are relative world
meter adjustments from the measured surface, selected for gripper clearance.
It may fail or select a different part: inspect its returned
pixel/XYZ and current images. A surface measurement is not a full gripper pose;
choose appropriate offset_xyz, approach and orientation. When identity or
geometry is unclear, move the wrist camera with move_pose and look again.""",
    "Grasping": """Automatic cuRobo pick is disabled in both ACT and Python modes. Follow the
active Grounding rules to select positions and choose gripper offset/orientation.
Approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place.""",
    "Base destinations": """navigate_to requires target={query,camera,offset_xyz} for visible free floor where the BASE should stand. Direct xy is unavailable in this mode.""",
    "Motion primitives": """Robot backend: RoboCasa PandaOmron mobile manipulator. Active cameras: agentview, wrist, navview. Only arm=right is available.
agentview shows scene layout, wrist shows nearby details, and navview faces forward/down.
Nearby fixtures can occlude the floor; only visible floor is a valid base destination.
Arm poses use WORLD-from-native-TCP quaternion_xyzw and WORLD rotation vectors.
move_base takes [forward meters,lateral meters,yaw radians] in the STARTING base frame.
navigate_to selects a WORLD XY base destination using the active Base destinations
rules. A visible floor point does not certify a clear path or robot clearance.
move_torso takes exactly one of position_m or delta_m in prismatic JOINT meters;
positive delta raises the torso. Read robot.torso.available/position_m/limits_m.
Targets outside measured limits are rejected rather than silently clipped.
Standalone torso motion carries the arm with its mount and holds finger width.
move_pose/move_delta hold the base and may control the gripper during arm movement.
Use the actual API schema for defaults, tolerances and budgets. move_pose selects an absolute WORLD position using the active Grounding rules.
Omit quaternion_xyzw to keep orientation; omit position
for orientation-only motion. Use quaternion_xyzw=[x,y,z,w] for absolute orientation.
move_delta accepts WORLD dxyz meters and optional rotation_vector_world=[rx,ry,rz]
in radians, composed onto measured start orientation. Pure rotation can omit dxyz.
Do not use target_pitch/yaw or delta_pitch/yaw: those are LIBERO-only conventions.
Use small steps near contact; lift, traverse via waypoints, then lower. A motion
may partially execute before failure. Images and raw finger contacts determine
what happened; completed is not possession. The coarse map is not object truth.""",
    "Python motion composition": """Use robo.parallel(actions=[...]) for two or three distinct parts:
arm (move_pose/move_delta/set_gripper), base (move_base/navigate_to), torso (move_torso).
Each child is an original ACT dictionary; at most one child per part. With an arm
ACT, that child owns the gripper and base gripper must be hold/zero. Otherwise base
owns the gripper if present, or finger width is held. Explicit arm goals remain fixed
in WORLD while base/torso move; set_gripper holds the starting WORLD TCP. Without an
arm ACT, the arm follows its mount. Read each child's achieved pose and error.
The group uses the SMALLEST child step budget, charges one ACT unit PER CHILD,
and refreshes observations/maps once. Parallel navigation uses calibrated velocity
tracking; standalone navigate_to uses turn-and-drive. Neither adds obstacle-aware
or whole-body collision planning. Calls remain synchronous; do not call robo/data
concurrently from Python threads. Parallel is optional when task ordering and clearance
permit. Re-read robot.base, robot.torso and the measured TCP after movement.""",
    "Execution feedback": """Judge possession from images, finger positions and raw contact feedback yourself.
Pad readings cover finger pads, not every robot contact; their absence alone
does not prove an empty hand.
Do not release because a backend certificate is absent. Observe real progress.
An observation may be historical; use its explicit observation_id. Labels and
object associations are estimates. Native task_success is the final verdict.""",
    "History": STRUCTURED_FULL_FEEDBACK_HISTORY + "\n" + LEGACY_HISTORY_INPUT_GUIDANCE,
}

_ENVIRONMENT_GUIDE = """# RoboCasa operating guide

PandaOmron combines one right Panda arm, a mobile base and a vertical torso.
Kitchen tasks can involve countertop objects, containers, articulated fixtures
and contact controls. Use current task language and observed geometry; do not
assume a remembered fixture coordinate, countertop height or task recipe fits
the current scene.

Use agentview for overall layout and the target fixture, wrist for local
approach/contact details, and navview for forward/downward visibility. Close
fixtures may occlude the floor in navview. A countertop or handle is not a base
destination. All camera measurements belong to their explicit observation ID.
When depth or identity is uncertain, change viewpoint and inspect the new images
rather than inventing a target from a category name.

Distinguish insufficient arm reach from a local contact error. Base relocation
can bring a fixture within reach; torso motion changes the arm mount height.
Re-localize and re-read state after moving either. Arm targets are WORLD TCP
poses, base move_base increments are in the STARTING base frame, and torso
position is a prismatic joint coordinate in meters, not world height.
The measured native base pose used by navigate_to differs from the mobile
joint pivot reported by move_base: use each receipt with its own stated frame.

Select visible free-floor waypoints for navigation. The native controller does
not provide obstacle-aware path planning. A depth point on the floor does not
prove clearance for the base, arm, held object or the path between waypoints.
Inspect progress, reported residuals and stuck feedback. Allow space for turns
and carried geometry; improve the waypoint or viewpoint when progress stalls.

Base, arm and torso can be composed when their intended goals and clearance are
compatible. An explicit arm ACT maintains a WORLD TCP goal while base/torso
move. Without it, the arm follows its mount. Thus raising the torso alone is
not the same as holding the fingers at a fixed contact point. Treat the shared
step budget and each child's arrival feedback separately from task success.
Parallel motion is optional; use it for a task reason, not as a required pattern.

Near a button, rim, cabinet or drawer, approach with a deliberate orientation
and use bounded corrections from the pose actually reached. Check visible
fixture response and native feedback. After missed contact, reassess the point
and approach rather than repeatedly pushing the same unverified direction.
For an articulated handle, follow its observed motion while preserving contact.

Judge possession using images, finger state and available contact evidence.
Preserve grip during base/torso/arm transport. A successful motion does not
certify a grasp, stable placement, collision-free path or completed task.
When numeric feedback is enough, Python may continue a bounded local loop;
when the next decision needs visual interpretation, end the cell for new images.
Stop further actions on native task_success or an environment terminal state."""


def render_lento_system(v: Mapping) -> str:
    """Render the banner-delimited student prompt before transport adaptation."""
    success_criteria = v.get("success_criteria") or ""
    core_sections = dict(_CORE_SECTIONS)
    if success_criteria:
        core_sections["Execution feedback"] = (
            core_sections["Execution feedback"]
            + "\nRead the success requirements before acting. After each cell, inspect\n"
            + "state.task_feedback and state.task_progress for satisfied, unmet and unknown\n"
            + "conditions. Preserve satisfied conditions while addressing unmet requirements.\n"
            + "Unknown does not mean false; a partial condition is not whole-task success.\n"
            + "When move_base returns stop_reason='base_blocked_or_stalled', inspect\n"
            + "actual_delta_in_start_frame to see which direction hit an obstacle and detour\n"
            + "around it rather than repeating the blocked delta. When move_pose/move_delta\n"
            + "fails or stalls, inspect target_dist_from_arm_mount_m (arm reach ~0.78 m) and\n"
            + "target_in_base_frame_xyz ([forward, lateral, height] in current base frame) to\n"
            + "reposition the base or torso cleanly."
        )
    sections = {
        **core_sections,
        "Semantic map": """Semantic map enabled: coarse segmented regions, category guesses and surface
bounds are estimates, not verified object identities or complete geometry.
IDs can change after motion; overlapping regions can duplicate one object.
observed means seen this capture, historical means not refreshed. Relations are
estimated near/above only, not containment, possession or task success. Compare
with current images and ground measurements.

The model-visible semantic_map is a compact JSON table: zip columns with each objects row; zip view_columns with each views row and relation_columns with each relations row. source is an index into sources (null means unknown), preserving observation IDs. center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses or full object extents. verified flags are [identity,label], not implied by category. historical rows and non-fresh views remain historical; near/above estimates do not prove containment or success. Python data.state() and ACT execution keep the original detailed state contract; this table is only the model-input presentation."""
        if v.get("semantic_map_enabled", True)
        else """Semantic map disabled: no object-map memory or map relations are available. Use current images, measured robot state and action feedback; do not assume missing map information has been verified.""",
        "Capabilities": "Enabled ACT primitives: " + ", ".join(sorted(PRIMITIVES)),
        "Access boundaries": """Do not use shell, filesystem, hidden simulator object state or expert scripts.""",
        "Task": "{{task}}",
        **(
            {"Success requirements": "{{success_criteria}}"}
            if success_criteria
            else {}
        ),
        "API reference": "{{api}}",
        "Execution limits": "{{limits}}",
        "Coordinate frame": move_delta_guidance(),
        "Environment guide": _ENVIRONMENT_GUIDE,
    }
    variables = {
        "task": v.get("task_language") or v["task_name"],
        "api": _api(v),
        "limits": json.dumps(v["_stateless_limits"], separators=(",", ":")),
    }
    if success_criteria:
        variables["success_criteria"] = str(success_criteria)
    return format_prompt(sections, variables=variables)
