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

"""RoboLab DROID system prompts, API presentations, and PromptBundle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from robots.robolab.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    STATELESS_RETURN_CONTRACT,
    StatelessCodePrompt,
    StatelessToolPresentation,
    render_stateless_code_prompt,
    stateless_code_json_api_reference,
)
from rpent.robots.prompt_bundle import PromptBundle

PRIMITIVES = ("move_pose", "move_delta", "set_gripper", "ground", "finish")
_OPERATIONS_GUIDE = """# RoboLab operation guide

The single Franka arm carries a Robotiq linkage gripper. Public motion uses a
fixed nominal TCP near the grasp region. Its local +Z is the approach direction
and local Y spans the fingers. The reset orientation `[0, 1, 0, 0]` already
points straight down (local `+Z` = world `-Z`). For top-down grasping, keep the
measured downward orientation or rotate only about world Z
(`rotation_vector_world=[0, 0, yaw]`); do not apply a `pitch=pi/2` Euler
rotation, which tilts local `+Z` sideways. Consult the measured orientation
rather than assuming the camera axes are world axes. The adapter owns the
mounting offset.

Use the shoulder view (`agentview`) for scene context and `wrist` for visible
local detail. Both are current 512x288 RGB images. Authorized depth and camera
calibration are available through data references; their source observation IDs
matter. Grounding measures a visible surface, not a ready-made grasp pose.

Approach with clearance using a precise Molmo query and a small meaningful
world offset; choose an orientation from visible geometry. Refine contacts with
move_delta, close with set_gripper or a movement's gripper parameter, then lift
while retaining the target. Check subsequent images for object motion. A closed
command or successful TCP motion does not verify a grasp. No contact sensor is
exposed by this adapter.

Use actual position/orientation residuals and dispatched steps to distinguish
an unreachable request from a partial move. Bounded corrections can run in the
same Python cell when structured feedback is sufficient. Return to the Planner
for a new visual choice. IK rejection is ordinary action feedback; on
`ik_joint_limit`, inspect `execution.ik.violated_joints` to see which joint hit
its lower or upper limit and unwind it or return to `[0, 1, 0, 0]` instead of
repeating the blocked orientation. An unknown execution state or native
terminal state is a host stop and cannot be bypassed.

Do not access simulator object truth or native joint commands from generated
code. Use only the advertised ACT methods. The environment's native task verdict
is authoritative; finish cannot declare an unfinished task successful.
"""

# Unlike the shared default, name no fixed cell count (EXECUTION LIMITS carries
# max_cells) and point at measured Robotiq joint angles, not finger contact.
_PERSISTENCE_AND_BUDGET = """Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, measured gripper angle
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
later ACTs, even if Python catches an exception. Python is not an OS sandbox."""

_RUNTIME_RULES = """robo exposes only the methods in the API reference. Call them with keyword
arguments. The adapter fixes primitive, validates the current Lento schema and
executes the original ACT. Computed dxyz/angles/offsets are allowed. In Molmo
mode, absolute movement requires target.query and optional offset_xyz; direct
xyz is disabled, even if computed from ground. RoboLab only supports Molmo mode. Results
are dictionaries: r['result'] is the original ACT receipt; r['state'] is the
updated Lento snapshot. Check status and the actual evidence after each action.
Ordinary failures return dictionaries, not ActFailed exceptions. A completed
motion does not prove holding or task completion; errors can follow partial motion.

data.state() reads the current cached Lento state as an independent dictionary,
with the same structure as an ACT state. It never moves the robot, steps the
simulator, captures images or refreshes maps. Uninitialized state raises an error.
No context or previous_cell is injected. Limits are in the Execution limits section.
After movement use the returned state or call data.state() again. Saved snapshots
do not update themselves. Persistent variables/arrays remain historical;
check observation_id before reusing measurements. data.read(ref) reads authorized
RGB/depth/calibration arrays as NumPy copies. References remain valid within the
cell and expire at its end; loaded arrays can persist but keep their old meaning.
No derived image output is supported. Original configured camera images and their
observation IDs are supplied to the next model decision after a cell ends. End the cell when you need to
inspect images before deciding; use bounded loops for numeric feedback.

Lento motion boundaries own observation and semantic-map refresh. There is no
observe ACT and repeated ground uses the current cached RGB-D. Move the wrist
with move_pose/move_delta for a new view. curobo_pick is disabled. Do not infer
that native servo motion is collision-checked. Use only the advertised API. Combine successive ACTs in one cell when the
next operation can be decided from structured results. End the cell when a new
visual decision is needed; do not force one ACT per cell. Prefer direct robo calls
and short bounded feedback loops over speculative geometry helpers."""

MOLMO_GROUNDING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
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
geometry is unclear, move the wrist camera with move_pose and look again.
"""

FEEDBACK = """Ordinary localization_failed/execution_failed receipts are returned to Python.
Inspect result.execution.steps_used, final_dist_m (meters),
final_orientation_error_rad (radians) and stop_reason when present. Native IK
rejections such as ik_joint_limit have zero dispatch if no step was accepted;
inspect result.execution.ik.violated_joints for the joint name and bound that
blocked the move, then unwind that joint or return toward [0, 1, 0, 0]. A
failure after movement can leave a partial result. Inspect the actual receipt.
Change a waypoint, relative correction, orientation or viewpoint rather than
blindly repeating an unsuccessful goal. No automatic retry or physical rollback.
An observation may be historical; check observation_id. Native task_success=True
is the final success verdict; None means not determined, not successful.
finish(status="success") returns task_not_complete unless native success is true.
Unknown physical execution blocks further ACTs. Gripper closure or motion
completion alone does not prove possession; use current visual evidence.
"""

MANUAL_PICK = """Automatic cuRobo pick is disabled in both ACT and Python modes. Follow the
active Grounding rules to select positions and choose gripper offset/orientation.
Approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place.
General grasp & anti-slip physics for Robotiq 2F-85:
- Center of mass: grasp near the heavy end / center of mass of asymmetric objects
  (e.g. tool neck/shaft directly touching the heavy metal head rather than the
  far rubber butt end, upper motor body above a trigger, or straight
  rim/neck/mid-shaft perpendicular to the jaws)—avoid far light ends that create
  heavy torque. For upright/tilted handles standing inside a container, grasp as
  low along the straight shaft as reachable rather than only the tapered tip.
- Obstacle clearance & wide containers: the open jaws span 8.5 cm; rotate wrist
  yaw around Z so both fingers straddle ONLY the target object without pinching
  adjacent plates, bin walls, or neighboring objects. For bowls, plates, mugs,
  or wide containers wider than 8.5 cm, NEVER grasp across the wide center
  interior—always pinch a single rim wall edge or side handle.
- TCP height & contact descent: RoboLab's TCP is at the pad center (~2.5 cm
  above open fingertips), and closing extends fingertips downward another
  ~1.2 cm. Keep target z >= 0.03 m above the table: on flat/low objects or
  holes on a table/plate, use offset_xyz[2] in [0.0, +0.010]; on elevated
  round/thick handles or bottles (z >= 0.06 m), use -0.010 to -0.020 to
  straddle the cross-section. If an open-gripper descent stops with
  no_progress right over the target (small XY error), do NOT repeat the same
  descent—either close the gripper there if the wrist view shows fingers
  straddling the object, or raise offset_xyz[2] by +0.015 to +0.020 m.
- High clearance lift: hanging objects or tools extend 15–20 cm below the TCP.
  Before moving horizontally over bin walls or obstacles (when not under a shelf
  ceiling), lift high (dz = +0.25 to +0.30 m, target z >= 0.35 m) so hanging
  parts never snag on bin walls during carry.
- Thin-wall grasp check: thin rims or flat handles (~2–3 mm) can close the
  gripper to ~0.78 rad while still firmly held; verify possession from the
  post-lift wrist camera image rather than assuming a drop from joint angle alone.
"""

GRIPPER = """Public gripper=-1 opens, +1 closes, 0 preserves the existing actuator target.
The native Robotiq actuator is strictly binary: only gripper > 0 closes, and any
gripper < 0 (including negative fractions such as -0.25 or -0.65) commands full
open—never send negative fractions expecting a partial close.
set_gripper defaults to steps=25 and settles once the Robotiq linkage stops
moving so grasping completes before lifting. Use gripper=0 during motion to keep
a grasp command. Movement can also include an explicit opening or closing
command, even when the TCP starts at its goal.
The Robotiq gripper uses measured joint angles in radians, not linear finger
positions. gripper_qpos_m=[] and contact.available=False mean unavailable data,
not an open/empty hand or proof of no contact. Do not infer possession from them.
Wide objects (~8.5 cm such as tuna cans, bagels, pumpkins, mugs or boxes) or
fingertip table friction can hold gripper_joint_positions_rad[0] near 0.0 rad
even while firmly clamped. Do not check gripper_joint_positions_rad to gate
lifting; after set_gripper(gripper=1) returns completed, lift immediately while
holding:
    g = robo.set_gripper(gripper=1)
    if g["result"]["status"] == "completed":
        robo.move_delta(dxyz=[0, 0, 0.25], gripper=0)
Then verify possession from the post-lift wrist image.
"""

MOTION = """Robot backend: RoboLab DROID Franka. Active cameras: agentview, wrist. Only arm=right.
Both current images are 512x288.
Public position and quaternion refer to the fixed nominal grasp TCP. The adapter
already converts between TCP and the native Robotiq mounting link: do not add a
hand-length correction. The nominal TCP is not a promise that finger pads stay
at that point through all gripper openings.
TCP local +Z is the approach axis: [0, 1, 0, 0] already points straight down
(world -Z). For top-down grasps keep that downward orientation or rotate about
world Z; do not apply a pitch=pi/2 Euler rotation.
move_pose uses a Molmo target query/camera and optional WORLD offset_xyz in meters.
Omit quaternion_xyzw to keep measured starting orientation; omit target for
orientation-only motion. quaternion_xyzw=[x,y,z,w] is WORLD-from-TCP orientation.
move_delta uses WORLD dxyz meters and rotation_vector_world radians, composed
onto the measured starting orientation. Pure rotation may omit dxyz. Follow the
API schema, not legacy pitch/yaw conventions. Native differential IK converts
TCP targets to joint targets; feedback reports actual measured tracking.
This is not collision-free path planning. Use clearance and suitable waypoints.
"""

_MAP_ON = """Semantic map enabled: coarse segmented regions, category guesses and surface
bounds are estimates, not verified object identities or complete geometry.
IDs can change after motion; overlapping regions can duplicate one object.
observed means seen this capture, historical means not refreshed. Relations are
estimated near/above only, not containment, possession or task success. Compare
with current images and ground measurements.

The model-visible semantic_map is a compact JSON table: zip columns with each objects row; zip view_columns with each views row and relation_columns with each relations row. source is an index into sources (null means unknown), preserving observation IDs. center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses or full object extents. verified flags are [identity,label], not implied by category. historical rows and non-fresh views remain historical; near/above estimates do not prove containment or success. Python data.state() and ACT execution keep the original detailed state contract; this table is only the model-input presentation."""

_MAP_OFF = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback; do not assume "
    "missing map information has been verified."
)


_RETURNS = {
    **STATELESS_RETURN_CONTRACT,
    "result": "Original Lento ACT dictionary. status is completed, argument_error, localization_failed, execution_failed, interrupted, infrastructure_error or task_not_complete; inspect actual fields.",
    "motion": "result.execution.final_dist_m is meters; final_orientation_error_rad is radians. steps_used is the number of actual control steps; motion_attempted=False with steps_used=0 means no motion was dispatched. stop_reason distinguishes reached, budget_exhausted, no_progress, episode_ended and native IK rejections such as ik_joint_limit; ik contains diagnostics (including violated_joints with joint name, current/candidate angles, limit_rad and bound on ik_joint_limit) when present. Ordinary failures return dictionaries: code can branch or return control to the Planner. completed is not proof of possession or task success. Partial motion is not rolled back.",
}

_PRESENTATIONS = {
    "move_pose": StatelessToolPresentation(
        title="RoboLabMove",
        def_renames={"RoboLabSurface": "Surface"},
        def_defaults={"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}},
        strip_def_descriptions=True,
    ),
    "move_delta": StatelessToolPresentation(title="RoboLabDelta"),
    "set_gripper": StatelessToolPresentation(title="RoboLabGripper"),
    "ground": StatelessToolPresentation(title="RoboLabGround", omit_description=True),
    "finish": StatelessToolPresentation(title="Finish", omit_description=True),
}


def _build_sections(v: Mapping[str, object]) -> dict[str, str]:
    from components.tools.lento.state_format import move_delta_guidance

    return {
        "Robot and observations": "Control RoboLab DROID Franka using the advertised Lento interface. The task and API reference are fixed. Each update provides current state and calibrated RGB images from agentview, wrist. Use measured world XYZ and radians.",
        "Gripper": GRIPPER,
        "Grounding": MOLMO_GROUNDING,
        "Grasping": MANUAL_PICK,
        "Motion primitives": MOTION,
        "Execution feedback": FEEDBACK,
        "Semantic map": _MAP_ON if v.get("semantic_map_enabled", True) else _MAP_OFF,
        "Capabilities": "Enabled ACT primitives: " + ", ".join(sorted(PRIMITIVES)),
        "Access boundaries": "Do not use shell, filesystem, hidden simulator object state or expert scripts.",
        "Coordinate frame": move_delta_guidance("agentview", python=True),
        "Environment guide": _OPERATIONS_GUIDE,
    }


@dataclass(frozen=True)
class RoboLabPromptBundle(PromptBundle):
    """PromptBundle preserving RoboLab stateless layout and JSON API contract."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        v = variables or {}
        if v.get("code_api") != "lento":
            return super().stateless_full_feedback_layout(variables)
        if v.get("policy_mode") == "code" and v.get("planner") == "stateless":
            return FULL_FEEDBACK_LAYOUT
        return None

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        v = variables or {}
        if v.get("code_api") == "lento" and variant == "user":
            return str(v.get("task_language") or v["task"])
        if (
            v.get("code_api") != "lento"
            or variant != "system"
            or self.stateless_full_feedback_layout(v) is None
        ):
            return super().render(variant, variables=variables)
        task = v.get("task_language") or v["task"]
        prompt = StatelessCodePrompt(
            sections=_build_sections(v),
            runtime_rules=_RUNTIME_RULES,
            persistence_and_budget=_PERSISTENCE_AND_BUDGET,
            history_after="Execution feedback",
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
            task=task,
        )
        api_ref = stateless_code_json_api_reference(
            v["_stateless_robot_tools"],
            v["_stateless_data_tools"],
            return_contract=_RETURNS,
            data_prefix=str(v.get("_stateless_data_prefix") or "data_"),
            pointing_mode="molmo",
            include_explanation=False,
            tool_presentations=_PRESENTATIONS,
        )
        return render_stateless_code_prompt(
            prompt,
            variables={
                "code_policy_api": api_ref,
                "_stateless_limits": v["_stateless_limits"],
            },
        )


def build_robolab_prompt_bundle() -> RoboLabPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.robolab``."""
    return RoboLabPromptBundle(
        system=system_prompt,
        user=user_prompt,
        code_system=code_system_prompt,
    )
