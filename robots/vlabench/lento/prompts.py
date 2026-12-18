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

"""VLABench system prompts, API contract presentations, and PromptBundle."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from components.tools.lento.state_format import move_delta_guidance
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    STATELESS_RETURN_CONTRACT,
    STRUCTURED_FULL_FEEDBACK_HISTORY,
    STRUCTURED_HISTORY_FIRST_GUIDANCE,
    STRUCTURED_SUBMISSION_PROTOCOL,
    StatelessToolPresentation,
    stateless_code_json_api_reference,
)
from rpent.prompt.utils import PromptNode
from rpent.robots.prompt_bundle import PromptBundle

PRIMITIVES = ("move_pose", "move_delta", "set_gripper", "ground", "finish")
NO_GROUND_PRIMITIVES = ("move_pose", "move_delta", "set_gripper", "finish")

_RUNTIME_RULES = """Compose useful ACTs within a cell:
One Python cell may contain multiple ACT calls; one cell per decision does NOT
mean one ACT per decision. Prefer combining two or more useful ACT calls when
their ordering is clear and returned structured feedback suffices to decide
continuation. For example, successful localization may be followed by an approach
using the same semantic target under the active Grounding rules. Check each result
before continuing, and use the latest returned state for numeric corrections.
End the cell whenever the next decision needs fresh visual interpretation.
Do not add dummy motions merely to increase the call count; single-ACT cells remain
appropriate. These calls are sequential and synchronous, not concurrent robot
commands. Do not call robo methods from parallel Python threads or async tasks.
Movement can already include gripper control in the same ACT. All ordinary motion,
grounding, budget and stop rules still apply to each call in a composed cell.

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
with move_pose/move_delta for a new view. Do not infer
that native servo motion is collision-checked. Use only the advertised API."""

_PERSISTENCE_AND_BUDGET = """Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, measured finger width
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

_ROBOT_GUIDANCE = """Control one fixed-base VLABench Franka arm, exposed as arm='right'.
Current calibrated RGB-D cameras are agentview, left, right and wrist; left and
right are camera names, not additional robot arms. Positions are WORLD meters.
Use only the enabled ACT primitives and their generated API reference.
"""

_MOLMO_GROUNDING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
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

_NO_GROUNDING = (
    "Grounding is disabled. Use move_pose.xyz for absolute WORLD positions "
    "and move_delta for relative corrections. Do not call ground or supply "
    "move_pose.target; neither is available."
)

_MOTION_GUIDANCE = """move_pose uses an absolute WORLD EEF target under the active Grounding rules.
quaternion_xyzw=[x,y,z,w] is world-from-EEF orientation; for standard top-down
grasps omit quaternion_xyzw (keep null) to preserve the current orientation
instead of hardcoding [1,0,0,0] or [0,1,0,0]. Omit position for orientation-only
movement. move_delta uses WORLD dxyz meters and rotation_vector_world radians
composed onto the measured starting orientation. Because parallel jaws are
180-degree symmetric around TCP +Z, yaw alignment only ever needs
rotation_vector_world Z in (-pi/2, +pi/2] ([-1.57, +1.57] rad); never command
+/-180-degree wrist spins. Pure rotation can omit dxyz.
Legacy pitch/yaw fields are unavailable.
Native Franka IK applies gravity-compensated joint position control with bounded
substep/damped fallback near kinematic limits. It is not an obstacle-aware
trajectory planner. Use visible clearance and intermediate waypoints. Inspect
actual achieved pose, final_dist_m, orientation_error_rad and any execution
diagnostics or arm_contacts. A bounded motion can partially execute without
reaching its goal. Recalculate remaining error from the latest measured pose;
do not blindly repeat the same delta or oscillate rotation on ik_failed.
"""

_GRIPPER_GUIDANCE = """set_gripper(gripper=-1) opens; +1 closes; 0 retains the current commanded target.
move_pose/move_delta also accept gripper='hold', or an explicit numeric grip command
executed with the arm motion. Hold preserves the last explicit gripper target
(including closure preload after set_gripper(+1)), falling back to initial measured
finger width before any explicit gripper command. The robot state exposes two
measured finger joint positions in meters (and gripper_target_m when commanded)
plus anonymized finger-pad contact readings when available. Pad readings cover
finger pads, not every robot contact, use opaque per-episode tokens rather than
object names, and never prove stable holding. Issuing a close command, narrow
fingers or reaching an arm goal does not prove possession. Use current images,
finger positions, raw pad contacts and subsequent object motion to assess
grasping. Approach, close and lift using the advertised ACTs.
"""

_FEEDBACK_GUIDANCE = """Use current images, measured state and actual execution receipts.
Planning success, commands executed, goal reached, possession and task success are
separate facts. Missing contact readings mean unavailable, not verified no contact.
Labels and object associations are estimates. Only native task_success confirms
completion. Historical measurements retain their original observation_id.
Inspect partial progress before recovery; do not replay a motion after unknown RPC
execution. Respect cancellation, terminal states and host recovery boundaries.
"""

_EPISODE_BUDGET_GUIDANCE = """Read state.episode_status: step counts native env.step calls,
step_limit is this episode's effective limit, and remaining_steps is captured with
the observation. The default custom run limit is 10000 steps; use the actual state
value because launches may override it. Official task limits remain provenance.
Each motion may consume several environment steps. Grounding and cached data reads
consume none. Environment steps, task cells and per-cell ACT/time limits are distinct.
Choose max_steps or gripper steps to leave room for later phases. Inspect steps_used
and stop_reason in result.execution after motion. A missing episode_status means
unknown budget. On exhaustion, preserve partial execution; native success on the
final allowed step still counts as success.
"""

_SEMANTIC_MAP_ENABLED = (
    """Semantic map enabled: coarse segmented regions, category guesses and surface
bounds are estimates, not verified object identities or complete geometry.
IDs can change after motion; overlapping regions can duplicate one object.
observed means seen this capture, historical means not refreshed. Relations are
estimated near/above only, not containment, possession or task success. Compare
with current images and ground measurements.
\n"""
    "The model-visible semantic_map is a compact JSON table: zip columns with each objects row; "
    "zip view_columns with each views row and relation_columns with each relations row. "
    "source is an index into sources (null means unknown), preserving observation IDs. "
    "center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses "
    "or full object extents. verified flags are [identity,label], not implied by category. "
    "historical rows and non-fresh views remain historical; near/above estimates do not prove "
    "containment or success. Python data.state() and ACT execution keep the original detailed "
    "state contract; this table is only the model-input presentation."
)

_SEMANTIC_MAP_DISABLED = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback."
)

_OPERATING_GUIDE = """# VLABench operating guide

Use the actual task instruction and visible scene to decide which object or part
matters. Similar-looking objects can differ by markings, arrangement or intended
use. Do not assume a category center is the required contact point or reuse a
memorized world coordinate, table height or task recipe.

Use agentview and the side cameras for scene layout and approach clearance; use
wrist for local detail when it has a useful view. The wrist camera moves with the
arm. Choose an unoccluded visible surface in the current named camera, and check
its observation ID and depth validity. Change viewpoint when the target part is
hidden or ambiguous. Repeated grounding of the same cached frame is not a new view.
Follow the active Grounding section for query versus pixel/XYZ parameters.

A depth point locates a surface, not a complete gripper pose. Decide the finger
orientation, contact part and approach clearance separately. offset_xyz is a
WORLD-meter displacement from the localized point, not a camera-axis displacement.
Use it for a physically motivated clearance, not to smuggle in an unrelated
absolute coordinate. Align the fingers with the intended grasp or contact surface.
For transparent glassware or thin tubes, depth rays pass straight through clear
glass or plastic surfaces (such as transparent tube tops/rims) and also through
dark hollow container openings, returning the background table surface 15-35 cm
behind the object (e.g., near table height z~0.76 m). Never ground a transparent
cap/rim or an empty dark hole interior directly: for transparent tubes or bottles,
ground the OPAQUE colored liquid or solid opaque body/label along the vertical
axis and apply a positive world-Z offset_xyz (e.g., [0, 0, 0.10] to [0, 0, 0.15])
to center the open fingers around the protruding upper neck; for a hollow vase or
narrow container mouth, ground the SOLID top rim and cross-check XY across views.

For pick-and-place, consider an approach above or beside the object, a short final
approach, closure, and a modest lift before transport. These are optional patterns,
not a fixed task program. Inspect whether the object follows the fingers; closure
alone does not certify grasping. Maintain the intended grip during transport and
verify visible placement after release. Finger-pad contacts are anonymized raw
readings and never certify holding; inspect them with finger width and current images.
Check symmetry of the two measured finger widths after closing: if one finger closes
near zero while the other remains wide, or if downward approach stalled well above
the target, one finger is likely hitting an adjacent rim, holder or divider rather
than centering the object—retract upward and re-align XY/yaw across side and wrist
views instead of repeating the same descent.

In the default top-down pose (seen in agentview), the two open fingers span
left-to-right (world +/-X). For thin upright objects (cards, tiles, standing books)
arranged in a left-to-right row whose flat face faces the camera (thin thickness
along world +/-Y), FIRST rotate gripper yaw by +/-90 degrees
(rotation_vector_world=[0, 0, 1.57]) above the object so the open fingers span
front-to-back (world +/-Y) across the thin thickness before descending—this avoids
bumping neighbors, knocking upright items flat, or wedging a wide face inside the
jaws. Lift vertically clear of any rack, shelf or holder before translating
laterally. When inserting a tall slender object held near its top end into a narrow
upright container, lift high above the rim (offset_xyz Z >= 0.22-0.28 m) so the
hanging lower tip clears the rim vertically, center the lower tip directly over the
opening across top and side views without arbitrary lateral offsets, then descend
slowly straight down before releasing. When choosing among visually similar items
distinguished by small markings, symbols, suits or text, inspect both the
high-resolution agentview and close-up wrist views before grasping. If the scene
includes a prominent destination mat, coaster, tray or container alongside the
objects, a pick/select instruction may require moving the selected item onto that
destination surface rather than setting it back on the bare table. Never repeat the
same failed move_pose/move_delta pair more than twice: if progress stalls or a
grounding measurement lands on the background table, switch to an opaque landmark,
adjust gripper yaw, or reconsider whether a different item is required.

For pressing, pulling or articulated contact, first identify the actual moving
part and its observed direction of travel. Approach deliberately and use bounded
corrections near contact. If nothing changes, reassess alignment, orientation and
reach instead of repeatedly pushing the same unverified point. An IK rejection
or obstacle contact (`arm_contacts`) is not an instruction to increase motion
duration indefinitely or oscillate yaw in place: retract clear of the obstacle
or kinematic boundary (e.g., pull back or lift) before re-approaching.

Use returned pose and errors to correct remaining motion. A command ending outside
tolerance may still have moved the arm; a relative command repeats from its new
pose. Persistent lack of progress calls for a changed waypoint, orientation or
viewpoint. Native IK does not certify collision-free paths or held-object clearance.

Python can combine compatible actions and use bounded loops when numeric feedback
is sufficient. End the cell when selecting the next action requires interpreting
new images, such as deciding which object moved or whether contact was established.
There is no required ACT count per cell. Stop on native task success or an explicit
host/environment stop; a failed local attempt alone does not end the task.
"""

_ACCESS_BOUNDARIES = (
    "Do not use shell, filesystem, hidden simulator object state or expert scripts. "
    "Never infer future expert targets from a demonstration."
)

_EPISODE_STATUS_RETURNS = (
    "state.episode_status is the post-ACT budget. Motion result.execution also "
    "provides episode_status, requested_steps, steps_used and stop_reason. "
    "Inspect final_dist_m and orientation_error_rad for tracking error. "
    "stop_reason is reached, max_steps, ik_failed, stalled, completed, native_success, "
    "budget_exhausted, environment_terminal or cancelled. interrupted=true "
    "means the server stopped this motion between native control steps; "
    "steps_used records the controls already executed. Never replay the whole "
    "motion after an uncertain RPC result. A partially executed gripper "
    "call has commands_completed=false. Native task_success takes priority "
    "over reaching the step limit."
)


def _tool_presentations(mode: str) -> dict[str, StatelessToolPresentation]:
    q_desc = "Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target."
    rv_desc = (
        "Relative world-axis rotation vector, radians; left multiplied "
        "onto execution-start native TCP orientation."
    )
    extra: dict[str, object] = {}
    if mode == "molmo":
        extra = {
            "def_renames": {"VLABenchMolmoTarget": "Surface"},
            "def_defaults": {"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}},
            "def_property_descriptions": {"Surface": {"query": None}},
            "strip_def_descriptions": True,
        }
    p = StatelessToolPresentation
    out = {
        "move_pose": p(
            title="BenchMove",
            clear_unspecified_property_descriptions=True,
            property_descriptions={"quaternion_xyzw": q_desc},
            **extra,  # type: ignore[arg-type]
        ),
        "move_delta": p(
            title="BenchDelta",
            clear_unspecified_property_descriptions=True,
            property_descriptions={"rotation_vector_world": rv_desc},
        ),
        "set_gripper": p(
            title="BenchGripper", clear_unspecified_property_descriptions=True
        ),
        "finish": p(
            title="Finish",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
        ),
    }
    if mode == "molmo":
        out["ground"] = p(
            title="BenchGround",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
        )
    return out


def _build_sections(
    v: Mapping[str, object] | None = None,
) -> tuple[dict[str, str], str | None, str]:
    vars_ = v or {}
    mode = str(vars_.get("pointing_mode", "molmo"))
    if mode not in {"molmo", "none"}:
        raise ValueError(f"unsupported pointing_mode: {mode!r}")
    raw = vars_.get("task_language")
    if not isinstance(raw, str) or not raw.strip():
        raw = vars_.get("task")
    task = raw.strip() if isinstance(raw, str) and raw.strip() else None
    enabled = NO_GROUND_PRIMITIVES if mode == "none" else PRIMITIVES
    sections = {
        "Robot and observations": _ROBOT_GUIDANCE,
        "Grounding": _MOLMO_GROUNDING if mode == "molmo" else _NO_GROUNDING,
        "Motion primitives": _MOTION_GUIDANCE,
        "Coordinate frame": move_delta_guidance("agentview"),
        "Gripper and grasping": _GRIPPER_GUIDANCE,
        "Execution feedback": _FEEDBACK_GUIDANCE,
        "Environment budget": _EPISODE_BUDGET_GUIDANCE,
        "History": STRUCTURED_FULL_FEEDBACK_HISTORY,
        "Semantic map": (
            _SEMANTIC_MAP_ENABLED
            if bool(vars_.get("semantic_map_enabled", True))
            else _SEMANTIC_MAP_DISABLED
        ),
        "Capabilities": "Enabled ACT primitives: " + ", ".join(sorted(enabled)),
        "Operating guide": _OPERATING_GUIDE,
        "Access boundaries": _ACCESS_BOUNDARIES,
    }
    return sections, task, mode


def _fallback_system(v: Mapping[str, object] | None = None) -> dict[str, PromptNode]:
    sections, task, _ = _build_sections(v)
    out: dict[str, PromptNode] = {
        k: val for k, val in sections.items() if k != "History"
    }
    if task is not None:
        out["TASK"] = task
    return out


def _user_prompt(v: Mapping[str, object] | None = None) -> PromptNode:
    del v
    body = "- task_name: {{task_name}}\n- track: {{track}}\n- episode_index: {{episode_index}}\n- seed: {{seed}}"
    return {"CELL": body}


@dataclass(frozen=True)
class VLABenchPromptBundle(PromptBundle):
    """PromptBundle preserving VLABench stateless layout and JSON API contract."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        v = variables or {}
        return (
            FULL_FEEDBACK_LAYOUT
            if v.get("policy_mode") == "code" and v.get("planner") == "stateless"
            else None
        )

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        v = variables or {}
        if variant != "system" or self.stateless_full_feedback_layout(v) is None:
            return super().render(variant, variables=variables)
        sections, task, mode = _build_sections(v)
        prog = "\n\n".join(
            (STRUCTURED_SUBMISSION_PROTOCOL, _RUNTIME_RULES, _PERSISTENCE_AND_BUDGET)
        )
        body = "\n\n".join(f"{k.upper()}\n{val}" for k, val in sections.items())
        text = f"{prog}\n\n{STRUCTURED_HISTORY_FIRST_GUIDANCE}\n{body}"
        if task:
            text += f"\nTASK: {task}"
        rt, dt = v.get("_stateless_robot_tools"), v.get("_stateless_data_tools")
        if isinstance(rt, Iterable) and not isinstance(rt, (str, bytes)):
            dtools = (
                dt
                if isinstance(dt, Iterable) and not isinstance(dt, (str, bytes))
                else ()
            )
            ret = {
                **STATELESS_RETURN_CONTRACT,
                "episode_status": _EPISODE_STATUS_RETURNS,
            }
            api_ref = stateless_code_json_api_reference(
                rt,
                dtools,
                data_prefix=str(v.get("_stateless_data_prefix") or "data_"),
                pointing_mode=mode,
                include_explanation=False,
                tool_presentations=_tool_presentations(mode),
                return_contract=ret,
            )
        else:
            api_ref = str(v.get("code_policy_api") or "")
        if api_ref:
            text += f"\nAPI REFERENCE: {api_ref}"
        raw_lim = v.get("_stateless_limits")
        lim = (
            json.dumps(dict(raw_lim), ensure_ascii=False, separators=(",", ":"))
            if isinstance(raw_lim, Mapping)
            else str(v.get("execution_limits") or "")
        )
        return f"{text}\nEXECUTION LIMITS: {lim}" if lim else text


def build_vlabench_prompt_bundle() -> VLABenchPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.vlabench``."""
    return VLABenchPromptBundle(
        system=_fallback_system, user=_user_prompt, code_system=_fallback_system
    )
