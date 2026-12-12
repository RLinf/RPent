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

"""RoboDojo X5 system prompts, API presentations, and PromptBundle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from components.tools.lento.parallel import inject_parallel_composition_schema
from robots.robodojo.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    StatelessCodePrompt,
    StatelessToolPresentation,
    render_stateless_code_prompt,
    stateless_code_json_api_reference,
)
from rpent.robots.prompt_bundle import PromptBundle

ROBOT_DESCRIPTION = "RoboDojo ARX X5 dual six-joint arms"
CAMERA_LIST_STR = "head, left_wrist, right_wrist"
LENTO_PRIMITIVE_NAMES = ("move_pose", "move_delta", "set_gripper", "ground", "finish")

_OPERATIONS_GUIDE = """# RoboDojo X5 execution guide for Lento

Use this guide for every task. Interpret the current task and observations;
do not assume a fixed object, layout, trajectory or manipulation recipe.
The system's grounding mode and API reference define the available arguments.

## Arms and reference frames

Each fixed-base X5 arm has six arm joints and a two-finger gripper. `left` and
`right` name the robot's arms, not their apparent positions in an image.
Track each hand's contents, role and protected relations. In Python, inspect
`data.state()['robot']['arms'][arm]`; top-level robot pose fields alias the
configured default arm, not the last arm commanded.

Public positions are world metres; `quaternion_xyzw=[x,y,z,w]` is an absolute
world-from-TCP unit quaternion. The nominal TCP is centered between the fingers;
its +Z axis points toward the fingertips and the jaws open along its Y axis.
For an approach 0.10 m above a grounded point, use world offset_xyz=[0,0,0.10].
The adapter handles the wrist-to-TCP offset for either arm at every orientation.
Reassess object-to-hand offsets after a new grasp, slip or handover.
A reachable position may be unreachable with a particular orientation.

`move_delta` uses world-frame `dxyz` and `rotation_vector_world` in radians.
The rotation vector is axis times angle, not Euler angles; it left-multiplies
the measured starting orientation. With zero translation, the target TCP position stays fixed.
Allow clearance for the rotating fingers and any held object along the path.

## Images and functional geometry

Use the head view for identity, destinations and scene relations, and both
wrist views for local alignment. Track the same object across views; image-left
does not imply robot-left or any world axis. Select visible functional parts:
a handle, support surface, exposed edge or opening rather than just a category.
Distinguish solid rims from openings and object bodies from working ends.

When ground is enabled with Molmo, use a precise visible description
and camera; absolute position targets require `target.query` instead of numeric
`xyz`. Inspect the returned point and choose a suitable world `offset_xyz` and
orientation. Follow the active
Grounding section and API reference for this run.
Invalid or ambiguous depth is not a usable location. Do not turn a failed localization into guessed
coordinates. Re-localize after motion or occlusion; historical coordinates and
deformable-object offsets may no longer apply. Semantic regions, if supplied,
are visible-surface estimates, not verified identities or complete geometry.

Motion boundaries refresh observations. Python `data.state()` and, when enabled,
`ground` use cached observations; repeated reads do not refresh cameras or advance
physics. Move a wrist camera deliberately when another view is needed.
In Python, new images are supplied to the model after the cell ends; stop the
cell at a visual decision gate. Loaded arrays and saved state remain historical.

## Motion, sampling and feedback

`move_pose` chooses an absolute pose; omit orientation to preserve its measured
value. `move_delta` applies a relative correction from the measured start.
Unspecified controller targets, including the other arm, are retained.
Use `gripper=0` while carrying unless a change serves the current phase.

The native planner samples at most 25 path waypoints, bounded by `max_steps`.
Leave the default for ordinary transport or larger rotations. Consider a cap
of 10 for short clear-space moves, 5 for very small corrections, and 1 only
for a tiny correction or holding a target. These are choices to validate by
feedback, not guarantees of arrival. One waypoint sends only the final target;
it provides less execution time and can discard a planned detour. Use explicit
intermediate poses to preserve needed clearance. More than 25 requested steps
does not add native waypoints in this adapter. Counts are control submissions,
not internal physics solver steps.

Native planning checks self-collision and a simplified fixed table, not all
observed objects or the opposite arm. Account for the arm, fingers, held
object and tool end when choosing a route. A coarse map is not a collision
certificate. Prefer lift, clear traversal and controlled lowering when suitable.

Inspect `status`, achieved pose, distance/orientation errors and executed
controls when provided. A planning failure can execute zero controls; an
execution failure can follow partial motion. Completed motion is not proof of
holding or task completion. Re-plan from measured state, not the old target.
After ineffective repetitions, change localization, orientation, approach or
waypoint. Unknown execution is a host stop: do not retry or bypass it.

## Gripping, carrying, placing and handover

Public `set_gripper` accepts numeric values: `gripper=-1` opens, `+1` closes,
and `0` retains the controller target throughout all control steps.
Use `gripper=0` on `move_pose` and `move_delta` to preserve the gripper target
during movement. Intermediate commands are normalized targets. Gripper changes interpolate from the previous
commanded target over `steps` control submissions while preserving other targets.

Choose and inspect a clear approach, align the fingers, then close. Judge a hold
from the intended object moving with the hand and retaining its relationship
to the fingers. A measured finger opening or successful closure alone is
insufficient. Use a small lift and inspect head/wrist images when appropriate;
do not proceed with transport on an unverified assumption. There is no exposed
contact-sensor or automatic holding verdict. An uncertain hold calls for
better evidence, not automatic release or repeated tightening.

Before release, check destination identity, alignment, clearance and support.
After opening, verify separation and that the object remains supported as the
hand withdraws. For containment, distinguish entry and seating from resting on
a rim. For handover, verify receiver hold before opening the giver, then verify
retained hold. Keep the gripper closed when the task requires continued holding.

## Task phases, contact and completion

Plan around observable gates: grasp/hold, transport, support or insertion,
release where required, and withdrawal or final posture. For multi-object work,
track required counts, order and orientation while protecting completed work.
For pushing, articulation or tool use, inspect the object's or working end's
actual change and preserve useful contact. Do not substitute lifting for a
required push. For pouring or deformation, inspect the contents or shape;
wrist rotation alone does not establish the intended result.

Occlusion leaves a condition unconfirmed. Check another view before making a
correction that could undo progress. Only start a dependent phase when its
prerequisites are supported. In Python, numeric checks may continue within a
cell, but end it when the next choice needs fresh visual judgment.

If the task requires returning the arms, use their observed initial positions
and orientations. First complete placement or release as required, then choose
a clear withdrawal and return path. World zero, short withdrawal and environment
reset are not returns to the initial pose. Do not impose a return on every task.
Once native `task_success` is true, stop physical actions without extra cleanup.
An ACT success and visually plausible arrangement alone are not that verdict.

Use reported host budgets; do not invent missing remaining-step fields. Cell
and ACT-call budgets differ from native control counts. Shortening a large move
to one waypoint is not a valid substitute for a necessary path. Continue useful
recovery within the allowed budget without replaying unchanged failed actions.

## Python dual-arm composition

Only in Python mode, `robo.parallel(actions=[left_ACT,right_ACT])` prepares both
children from one starting state and combines them into one control stream.
Use one explicit action per arm, choosing motion or gripper control. The shorter
path holds its final target. This is neither a simultaneous-arrival guarantee
nor a joint collision plan. Do not use it for crossing routes or an unverified
receiver-grasp/giver-release dependency. Use it when independent useful motions
have clear space and no intervening observation gate. Do not move an idle arm
just to use parallel. Separate Python calls execute sequentially.
"""

# Unlike the shared default, take the cell-count sentence from the original
# RoboDojo prompt (EXECUTION LIMITS carries max_cells) and point at measured
# finger positions, since contact sensors are unavailable.
_PERSISTENCE_AND_BUDGET = """Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, measured finger positions
and current images; change viewpoint, approach, orientation, waypoint or grasp
strategy instead of blindly repeating a failed motion. Do not claim success
without the native verdict. Host-enforced unknown execution and external stops
still apply; never bypass them.

budget.task_cells_remaining is the authoritative remaining cell count for this
task. max_cells is the TOTAL TASK cell budget. max_act_calls and timeout_s are
PER-CELL execution limits and reset in the next cell. Total actions_executed can
exceed max_act_calls without exhausting the task. When this cell's allowance is
nearly used, end the cell normally and continue in the next decision. The cumulative ACT count is not the remaining task budget.
Use finish(status="success") when native success is confirmed. Reserve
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
mode with ground enabled, absolute movement requires target.query and optional
offset_xyz; direct xyz is disabled, even if computed from ground. Results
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
observe ACT and repeated ground uses the current cached RGB-D. Move a wrist camera
with move_pose/move_delta for a new view. Automatic grasping is unavailable. Do not infer
that native servo motion is collision-checked. Use only the advertised methods and composition helpers."""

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
open drawer, below the bowl, not the upper drawer handle",camera:"{{wrist_camera}}",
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

MANUAL_PICK = """Automatic grasping is unavailable. Follow the active Grounding rules to select
positions and choose gripper offset/orientation. Approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place.
"""

GRIPPER = """Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a
fresh observation; move a wrist camera with move_pose to inspect another view.
Use only the primitives listed in Capabilities and the API reference.
For set_gripper, move_pose and move_delta, use gripper=0 to preserve the
actuator target/preload throughout all control steps.
-1 opens; +1 closes. The native motion primitives remain usable after grasping.
"""

MOTION = """Robot backend: RoboDojo ARX X5 dual six-joint arms. Active cameras: head, left_wrist, right_wrist.
Default arm: {{default_arm}}. Allowed arms: left, right.
Select arm=left or right for motion and gripper; omitted arm uses the configured default. Unspecified controller targets are retained, including the other arm. XYZ and quaternion_xyzw describe the nominal TCP between the two fingers in WORLD coordinates. TCP +Z points toward the fingertips and the jaws open along +/-Y. Grounded move_pose puts the TCP at the visible point plus offset_xyz in world metres. Choose clearance or grasp depth; the adapter already accounts for the wrist-to-TCP offset. Native cuRobo plans joint trajectories with self and fixed-table collision checks only: observed objects and the other arm are NOT collision checked. Public -1=open,+1=close,0=keep maps to native 1=open,0=closed. Use gripper=0 to keep the current gripper target during movement. Motion follows RPent native waypoint sampling (up to 25 controls, bounded by max_steps); it does not guarantee the continuous planned detour. No automatic pick, possession inference, VLA or navigation is exposed. Compose approach, close, lift and visual checks using the basic ACTs.
move_pose selects an absolute WORLD position using the active Grounding rules.
Omit quaternion_xyzw to keep orientation; omit position
for orientation-only motion. Use quaternion_xyzw=[x,y,z,w] for absolute orientation.
move_delta accepts WORLD dxyz meters and optional rotation_vector_world=[rx,ry,rz]
in radians, composed onto measured start orientation. Pure rotation can omit dxyz and keeps the target TCP position fixed.
Do not use target_pitch/yaw or delta_pitch/yaw: those are LIBERO-only conventions.
Use small steps near contact; lift, traverse via waypoints, then lower. A motion
may partially execute before failure. Images and measured finger positions determine
what happened; completed is not possession. The coarse map is not object truth.
"""

CODE_MOTION = """
RoboDojo X5: every motion/gripper call selects arm=left/right or uses the configured
DEFAULT arm. A previous call does not change that default. Use WORLD-from-nominal-TCP
quaternion_xyzw or rotation_vector_world, not LIBERO pitch/yaw parameters.
Read data.state()['robot']['arms'][arm] for that arm, not the default-arm alias.
Use robo.parallel(actions=[left_ACT, right_ACT]) or robo.parallel([left_ACT, right_ACT])
for independent dual-arm motions. Children use original ACT dictionaries with
primitive and explicit arm: move_pose, move_delta or set_gripper only. Submit
exactly one per arm. All targets use the same starting observation/state; both
paths must prepare before any movement. Both arms advance in one native control
stream; an earlier finishing arm holds its final target. No simultaneous-arrival,
inter-arm collision avoidance or shared-object constraint is guaranteed. Avoid
crossing trajectories or jointly manipulating one object with this first version.
A parallel group consumes two ACT budget units. The original single-arm calls
remain synchronous. Never use Python threads to call robo/data concurrently.
Current cameras are head, left_wrist and right_wrist. When enabled, ground defaults to head.
Use explicit camera names for wrist localization. Separate calls remain sequential;
the uncommanded arm retains its targets in a single-arm call. Movement's gripper parameter controls
that arm during its path; a completed movement does not prove a completed grasp.

Read the measured nominal TCP of the selected arm for position and orientation feedback. Raw contact sensors are unavailable; judge possession from images and measured fingers."""

STRATEGY = """Before the first motion, read the complete inline RoboDojo execution guide,
the task instruction, current robot state and all available camera images.
Note both arms' initial positions and orientations. Bind target identities,
destinations and arm roles from this scene. Plan observable phase goals and
their prerequisites, preserving already achieved relations and any required
final robot posture. Apply only checks relevant to the actual instruction.

After each action, inspect its receipt and measured state. In Python, end the
cell when a decision requires seeing new images; do not chain a dependent
transport, release or handover based only on a completed motion receipt.
Change the approach after ineffective repeated actions; fresh evidence takes
precedence over earlier assumptions. Recover in place within the host budgets.
Stop physical actions immediately when native task_success is true.
The guide is included here in full; no file-reading tool or external recipe
is required. The API reference remains authoritative for callable arguments.
"""

FEEDBACK = """RoboDojo contact sensors are unavailable through this interface.
Judge possession from current head/wrist images and measured finger positions;
closure alone does not prove a hold. No contact reading is not evidence of no
contact. Do not release merely because a holding certificate is absent.
Measurements may be historical: check observation_id. Labels, associations
and surface geometry are estimates. Native task_success is the final verdict.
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


_PRESENTATIONS = {
    "move_pose": StatelessToolPresentation(
        title="BenchMove",
        omit_description=True,
        def_renames={"DojoSurface": "Surface"},
        def_defaults={"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}},
        def_property_descriptions={"Surface": {"query": None}},
        strip_def_descriptions=True,
    ),
    "move_delta": StatelessToolPresentation(title="BenchDelta", omit_description=True),
    "set_gripper": StatelessToolPresentation(
        title="BenchGripper", omit_description=True
    ),
    "ground": StatelessToolPresentation(title="BenchGround", omit_description=True),
    "finish": StatelessToolPresentation(title="Finish", omit_description=True),
}


def _build_sections(
    variables: Mapping[str, object] | None = None,
) -> tuple[dict[str, str], str | None]:
    v = variables or {}
    arm = str(v.get("default_arm", "right"))
    if arm not in {"left", "right"}:
        raise ValueError(f"unsupported default_arm: {arm!r}")
    wrist = "left_wrist" if arm == "left" else "right_wrist"
    task = v.get("task_language")
    if not isinstance(task, str) or not task.strip():
        raw = v.get("task")
        task = raw.strip() if isinstance(raw, str) and raw.strip() else None
    else:
        task = task.strip()
    sections = {
        "RoboDojo task strategy": STRATEGY,
        "RoboDojo execution guide": _OPERATIONS_GUIDE,
        "Robot and observations": (
            f"Control {ROBOT_DESCRIPTION} using the advertised Lento interface. "
            "The task and API reference are fixed. Each update provides current state "
            f"and calibrated RGB images from {CAMERA_LIST_STR}. Use measured world XYZ and radians."
        ),
        "Gripper": GRIPPER,
        "Grounding": MOLMO_GROUNDING.replace("{{wrist_camera}}", wrist),
        "Grasping": MANUAL_PICK,
        "Motion primitives": MOTION.replace("{{default_arm}}", arm),
        "Python motion composition": CODE_MOTION,
        "Execution feedback": FEEDBACK,
        "Semantic map": _MAP_ON
        if bool(v.get("semantic_map_enabled", True))
        else _MAP_OFF,
        "Capabilities": "Enabled ACT primitives: "
        + ", ".join(sorted(LENTO_PRIMITIVE_NAMES)),
        "Access boundaries": "Do not use shell, filesystem, hidden simulator object state or expert scripts.",
    }
    return sections, task


@dataclass(frozen=True)
class RoboDojoPromptBundle(PromptBundle):
    """PromptBundle preserving RoboDojo stateless layout and JSON API contract."""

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
        if (
            v.get("code_api") != "lento"
            or variant != "system"
            or self.stateless_full_feedback_layout(v) is None
        ):
            return super().render(variant, variables=variables)
        sections, task = _build_sections(v)
        prompt = StatelessCodePrompt(
            sections=sections,
            runtime_rules=_RUNTIME_RULES,
            persistence_and_budget=_PERSISTENCE_AND_BUDGET,
            history_after="Execution feedback",
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
            task=task,
        )
        api_ref = stateless_code_json_api_reference(
            (tool for tool in v["_stateless_robot_tools"] if tool.name != "parallel"),
            v["_stateless_data_tools"],
            data_prefix=str(v.get("_stateless_data_prefix") or "data_"),
            pointing_mode="molmo",
            tool_presentations=_PRESENTATIONS,
        )
        return render_stateless_code_prompt(
            prompt,
            variables={
                "code_policy_api": inject_parallel_composition_schema(api_ref),
                "_stateless_limits": v["_stateless_limits"],
            },
        )


def build_robodojo_prompt_bundle() -> RoboDojoPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.robodojo``."""
    return RoboDojoPromptBundle(
        system=system_prompt,
        user=user_prompt,
        code_system=code_system_prompt,
    )
