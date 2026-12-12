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

"""RoboColiseum G2 system prompts, API presentations, and PromptBundle."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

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

ROBOT_DESCRIPTION = "Genie Sim G2 OmniPicker, two seven-joint arms"
CAMERA_LIST_STR = "head, left_wrist, right_wrist"
LENTO_PRIMITIVE_NAMES: tuple[str, ...] = (
    "move_pose",
    "move_delta",
    "set_gripper",
    "move_torso",
    "parallel",
    "ground",
    "finish",
)

_OPERATIONS_GUIDE = """# RoboColiseum operating guide

Use the full task instruction to identify targets, destinations and required relations; the task name alone is not a recipe.

## Frame & Waist
- World `+Z` is up, while base pose, scene yaw and waist yaw vary: compute horizontal `move_pose.target.offset_xyz` and `move_delta.dxyz` from `axes = robot["base"]["axes_world"]` (`+forward` away, `-forward` toward robot, `+left` left, `-left` right, `+up` up).
- `head` faces roughly along `axes["forward"]` with robot-left to image-left; `left_wrist` and `right_wrist` rotate with their grippers.
- `move_torso` rotates waist yaw within `[-3.05, 3.05]` rad (+left, -right) while keeping arm/gripper holds. Use it only when a target is off-side, out of reach, or the instruction asks to turn; re-localize after turning, and use the initial measured `waist_yaw_rad` (not `0`) to face back.

## Arms & Orientation
- Follow an instructed arm; otherwise pick the same-side arm (`left` for `+axes["left"]`, `right` for right) and read each arm's own `robot["arms"][arm]` entry.
- Prefer sequential single-arm moves on shared tabletops; reserve `parallel` for explicitly dual-arm steps with clear separation, and never move an idle arm just to use `parallel`.
- Poses are WORLD native-TCP `quaternion_xyzw` at the gripper center (~0.15 m ahead of the wrist along tool `+Z`): tool `+Z` points toward the grasp (identity points up) and tool `X` spans the jaw opening.
- Start from `robot["base"]["reference_grasp_orientations_xyzw"]`: prefer `forward_tilt_30_deg` for tabletop grasps (steeper approach keeps small targets centered), use `forward_tilt_45_deg` or `forward_horizontal` for deeper/side approaches, and compose world-Z yaw rather than guessing from identity.
- Align tool `X` across a narrow graspable cross-section (or across the rim of hollow/wide containers). When releasing beside close neighbors, leave clearance or rotate jaw opening perpendicular to the neighbor axis so opening fingers do not knock adjacent objects.

## Motion & Recovery
- Stage directly above a target with `move_pose`, then descend or lift along `axes["up"]` with `move_delta` (use a wrist camera if an arm occludes `head`).
- Inspect `execution.stop_reason`, `execution.final_dist_m` and `execution.ik` after every move: on `ik_failed` zero steps ran—follow `execution.ik.hint` or `suggested_quaternion_xyzw` and check `tool_z_points_upward` / `endpoint_reachable`. On `stalled`, check `final_dist_m` and current images before retrying.

## Gripper & Verification
- `-1` opens, `+1` closes, `0` holds; no finger-contact sensors exist, so verify possession from images, `execution.gripper` and lift response.
- Preserve grip during transport, set objects stably on the support surface before opening, and withdraw clear. Near completion, fix only unmet relations without undoing completed work.
- End a Python cell when fresh images are needed; call `finish(status="success")` only after native `task_success` is true.
"""

_RUNTIME_RULES = """robo exposes only the methods in the API reference. Call them with keyword
arguments. The adapter fixes primitive, validates the active schema and
executes the original ACT. Computed dxyz/angles/offsets are allowed. In Molmo
mode with ground enabled, absolute movement requires target.query and optional
offset_xyz; direct xyz is disabled, even if computed from ground. Results
are dictionaries: r['result'] is the original ACT receipt; r['state'] is the
updated snapshot. Check status and the actual evidence after each action.
Ordinary failures return dictionaries, not ActFailed exceptions. A completed
motion does not prove holding or task completion; errors can follow partial motion.

data.state() reads the current cached state as an independent dictionary,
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

Motion boundaries own observation and semantic-map refresh. There is no
observe ACT and repeated ground uses the current cached RGB-D. Move the wrist
with move_pose/move_delta for a new view. Automatic pick is disabled. Do not infer
that native joint-target motion is collision-checked. Use only the advertised API."""

_PERSISTENCE_AND_BUDGET = """Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, gripper/execution receipts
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
ends the task only when accepted; native episode termination also blocks
later ACTs, even if Python catches an exception. Python is not an OS sandbox."""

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

_FEEDBACK = """Judge possession from images, gripper readings and lift response yourself.
No finger-contact sensors are exposed on G2 (`contact.available` is false);
unavailable contacts do not prove an empty hand.
Do not release because a contact certificate is absent. Observe real progress.
Inspect `execution.stop_reason`, `execution.final_dist_m`, `execution.stalled`
and `execution.ik` after every motion. An observation may be historical; use
its explicit observation_id. Labels and object associations are estimates.
Native task_success is the final verdict.
"""

_MANUAL_PICK = """Automatic pick and place are disabled in both ACT and Python modes. Follow the
active Grounding rules to select positions and choose gripper offset/orientation.
Approach with move_pose, refine with move_delta, close with set_gripper, and
lift while holding.
"""

_GRIPPER = """Use set_gripper(gripper=-1, steps=30) to open or release and gripper=+1 to close.
Executed motions with steps_used>0 return a fresh observation; a zero-step
rejection keeps the current observation—check steps_used and observation_id and
change the approach before retrying. Move a wrist camera with move_pose to
inspect another view. Use only the primitives listed in Capabilities and the API
reference. For set_gripper, move_pose and move_delta, use gripper=0 to preserve
the current gripper target throughout all control steps. -1 opens; +1 closes.
The native motion primitives remain usable after grasping.
"""

_MOTION_TEMPLATE = """Robot backend: {robot}. Active cameras: {cameras}.
Default arm: {default_arm}. Allowed arms: left, right.
Select arm=left or right on movement and gripper calls; omitted arm uses the
configured default. Uncommanded arm is held. Native motion uses G2 IK and joint
target execution with symmetric OmniPicker grippers. Public -1=open,+1=close,
0=keep maps to native angular gripper targets; use gripper=0 to keep the current
gripper target during movement. Quaternions are native TCP xyzw in WORLD
coordinates at the gripper center. move_torso(yaw_rad=... or delta_yaw_rad=...)
rotates the G2 waist yaw joint (radians within [-3.05, 3.05], positive left,
negative right), turning the upper body, both arms, head camera and robot.base
axes/reference grasp orientations together while retaining arm and gripper hold
targets. Read robot.base and robot.torso for the current facing frame and waist
angle. Navigation is not exposed.
move_pose selects an absolute WORLD position using the active Grounding rules.
Omit quaternion_xyzw to keep orientation; omit position for orientation-only
motion. Use quaternion_xyzw=[x,y,z,w] for absolute orientation.
move_delta accepts WORLD dxyz meters and optional rotation_vector_world=[rx,ry,rz]
in radians, composed onto measured start orientation. Pure rotation can omit dxyz.
Do not use target_pitch/yaw or delta_pitch/yaw: those are LIBERO-only conventions.
Use small steps near contact; lift, traverse via waypoints, then lower. A motion
may partially execute before failure or stall. Images and gripper receipts
determine what happened; completed is not possession. The coarse map is not
object truth.
"""

_CODE_MOTION = """RoboColiseum G2: every motion/gripper call selects arm=left/right or uses the
configured DEFAULT arm. A previous call does not change that default. Use
WORLD-from-native-TCP quaternion_xyzw or rotation_vector_world, not LIBERO
pitch/yaw parameters. Read data.state()['robot']['arms'][arm] for that arm, not
the default-arm alias, and read data.state()['robot']['base'] for scene-aligned
base axes and reference grasp orientations.
Prefer sequential single-arm calls on shared tabletops; robo.parallel(actions=[left_ACT, right_ACT])
is available when the instruction explicitly
coordinates both arms or requires simultaneous dual-arm support with clear separation. Children use original ACT dictionaries with
primitive and explicit arm: move_pose, move_delta or set_gripper only. Submit
exactly one per arm. All targets use the same starting observation/state; both
paths must prepare before any movement. Both arms advance in one native control
stream; an earlier finishing arm holds its final target. No simultaneous-arrival,
inter-arm collision avoidance or shared-object constraint is guaranteed. Avoid
crossing trajectories or jointly manipulating one object with this first version.
A parallel group executes two child ACTs in one robo.parallel call. The original single-arm calls
remain synchronous. Never use Python threads to call robo/data concurrently.
Current cameras are head, left_wrist and right_wrist. When enabled, ground
defaults to head. Use explicit camera names for wrist localization. Separate
calls remain sequential; the uncommanded arm retains its targets in a single-arm
call. Movement's gripper parameter controls that arm during its path; a
completed movement does not prove a completed grasp.

For numeric corrections use the latest returned pose and bounded retries; do not blindly repeat the original relative delta. End the cell when fresh images are needed to judge identity or contact.
"""

_G2_COORDINATE_FRAME = (
    "Use head as the primary visual reference. Both move_pose.target.offset_xyz and "
    "move_delta.dxyz are displacements in WORLD meters, and G2 world axes vary with "
    "scene yaw and waist yaw (do not assume world +X is right or +Y is forward). "
    "Always read `axes = data.state()['robot']['base']['axes_world']`: away/forward "
    "is `+axes['forward']`, toward/back is `-axes['forward']`, left is `+axes['left']`, "
    "right is `-axes['left']`, and up is `+axes['up']`. When placing beside a landmark "
    "or arranging objects in a left-to-right row, offset along `axes['left']` while "
    "keeping the `axes['forward']` coordinate aligned."
)

_RETURNS_OVERRIDES: dict[str, str] = {
    "motion": (
        "result.execution contains stop_reason, final_dist_m (meters), "
        "orientation_error_rad (radians), reached, steps_used, and gripper receipt "
        "({target_rad, measured_rad, abs_error_rad, at_target, stable}) for executed "
        "moves. On stop_reason='ik_failed', zero steps were dispatched and "
        "result.execution.ik reports endpoint_reachable (bool), tool_z_points_upward "
        "(when tool +Z points upward), and optional hint / suggested_quaternion_xyzw "
        "when wrist reach or waist yaw can recover the target. On stop_reason='stalled' "
        "(stalled=True), TCP progress stalled against contact or obstruction. "
        "completed is not proof of possession or task success."
    ),
    "move_torso": (
        "result.execution contains stop_reason, target_yaw_rad, measured_yaw_rad, "
        "abs_error_rad, reached, steps_used, and stalled when obstructed. Rotating the "
        "waist turns the upper body, both arms, head camera, and robot.base "
        "axes/reference orientations together while retaining arm and gripper hold targets."
    ),
    "parallel": (
        "A group receipt under result: top-level status and stop_reason plus children "
        "in input order. On preparation failure (zero group motion), read "
        "result.stop_reason and each child's status and planning (another arm may be "
        "not_executed). After motion, each child exposes top-level stop_reason, "
        "steps_used, reached, final_dist_m, orientation_error_rad, gripper (when "
        "present) and measured robot. Partial or unknown execution is not rolled back. "
        "state is shared: refreshed after motion, unchanged on preparation rejection; "
        "there are no intermediate per-arm observations."
    ),
}


def _molmo_grounding(wrist_camera: str) -> str:
    return f"""In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
move_pose.target with query, camera and optional offset_xyz. A previous ground
result does not authorize direct xyz; use its descriptive target again.
Orientation-only move_pose and relative move_delta remain available.
Treat Molmo as your spatial pointing eyes. You can request a particular visible
point by describing it precisely, not just an object name: identify the object
by color/shape/markings, its position relative to visible landmarks, the exact
part (handle midpoint, rim corner, exposed edge, interior floor), and nearby
look-alikes to exclude. Name the camera whose current image you are describing.
For example: target={{query:"midpoint of the exposed gray handle on the lower
open drawer, below the bowl, not the upper drawer handle",camera:"{wrist_camera}",
offset_xyz:[0,0,0.05]}}. Do not assume only category centers can be selected.
Molmo can locate many such visible points, including useful placement surfaces;
if uncertain, improve the description or viewpoint instead of inventing world
XYZ or hiding an absolute target inside offset_xyz. Offsets are relative world-meter adjustments from the measured surface
(expressed along robot.base.axes_world for gripper clearance or relative
placement beside a landmark).
It may fail or select a different part: inspect its returned
pixel/XYZ and current images. A surface measurement is not a full gripper pose;
choose appropriate offset_xyz, approach and orientation. When identity or
geometry is unclear, move the wrist camera with move_pose and look again.
"""


def robocoliseum_tool_presentations() -> dict[str, StatelessToolPresentation]:
    """Stateless-only JSON Schema presentation overrides for RoboColiseum tools."""
    return {
        "move_pose": StatelessToolPresentation(
            title="ColiseumMove",
            def_renames={"ColiseumSurface": "Surface"},
            def_defaults={"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}},
            def_property_descriptions={"Surface": {"query": None}},
            strip_def_descriptions=True,
        ),
        "move_delta": StatelessToolPresentation(title="ColiseumDelta"),
        "set_gripper": StatelessToolPresentation(title="ColiseumGripper"),
        "move_torso": StatelessToolPresentation(title="ColiseumTorso"),
        "parallel": StatelessToolPresentation(
            title="ParallelRequest",
            def_renames={
                "ColiseumSurface": "Surface",
                "ParallelColiseumMove": "ParallelMovePose",
                "ParallelColiseumDelta": "ParallelMoveDelta",
                "ParallelColiseumGripper": "ParallelSetGripper",
            },
        ),
        "ground": StatelessToolPresentation(
            title="ColiseumGround", omit_description=True
        ),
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
        "Robot and observations": (
            f"Control {ROBOT_DESCRIPTION} using the advertised Lento interface. "
            "The task and API reference are fixed. Each update provides current state "
            f"and calibrated RGB images from {CAMERA_LIST_STR}. Use measured world XYZ and radians."
        ),
        "Gripper": _GRIPPER,
        "Grounding": _molmo_grounding(wrist),
        "Grasping": _MANUAL_PICK,
        "Motion primitives": _MOTION_TEMPLATE.format(
            robot=ROBOT_DESCRIPTION, cameras=CAMERA_LIST_STR, default_arm=arm
        ),
        "Python motion composition": _CODE_MOTION,
        "Execution feedback": _FEEDBACK,
        "Semantic map": _MAP_ON
        if bool(v.get("semantic_map_enabled", True))
        else _MAP_OFF,
        "Capabilities": "Enabled ACT primitives: "
        + ", ".join(sorted(LENTO_PRIMITIVE_NAMES)),
        "Access boundaries": "Do not use shell, filesystem, hidden simulator object state or expert scripts.",
        "Coordinate frame": _G2_COORDINATE_FRAME,
        "Environment guide": _OPERATIONS_GUIDE,
    }
    return sections, task


def _fallback_system(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    sections, task = _build_sections(variables)
    return {**sections, **({"TASK": task} if task is not None else {})}


def _user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    v = variables or {}
    return {
        "CELL": (
            f"- robocoliseum_task: {v.get('robocoliseum_task', 'g2op_if_pick_block_color')}\n"
            f"- robocoliseum_instance: {v.get('robocoliseum_instance', 0)}\n"
            f"- robocoliseum_episode: {v.get('robocoliseum_episode', 0)}\n"
            f"- seed: {v.get('seed', 1)}"
        )
    }


@dataclass(frozen=True)
class RoboColiseumPromptBundle(PromptBundle):
    """PromptBundle preserving RoboColiseum stateless layout and JSON API contract."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        v = variables or {}
        if v.get("policy_mode") == "code" and v.get("planner") == "stateless":
            return FULL_FEEDBACK_LAYOUT
        return None

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        v = variables or {}
        if variant != "system" or self.stateless_full_feedback_layout(v) is None:
            return super().render(variant, variables=variables)
        sections, task = _build_sections(v)
        ordered = []
        for name, body in sections.items():
            ordered.append((name.upper(), body))
            if name.upper() == "EXECUTION FEEDBACK":
                ordered.append(("HISTORY", STRUCTURED_FULL_FEEDBACK_HISTORY))
        head = "\n\n".join(
            [STRUCTURED_SUBMISSION_PROTOCOL, _RUNTIME_RULES, _PERSISTENCE_AND_BUDGET]
        )
        body_text = "\n\n".join(f"{name}\n{body}" for name, body in ordered)
        text = f"{head}\n\n{STRUCTURED_HISTORY_FIRST_GUIDANCE}\n{body_text}"
        if task:
            text += f"\nTASK: {task}"
        rt = v.get("_stateless_robot_tools")
        if isinstance(rt, Iterable) and not isinstance(rt, (str, bytes)):
            dt = v.get("_stateless_data_tools")
            api_ref = stateless_code_json_api_reference(
                rt,
                dt
                if isinstance(dt, Iterable) and not isinstance(dt, (str, bytes))
                else (),
                data_prefix=str(v.get("_stateless_data_prefix") or "data_"),
                pointing_mode=str(v["pointing_mode"])
                if v.get("pointing_mode") is not None
                else None,
                include_explanation=False,
                tool_presentations=robocoliseum_tool_presentations(),
                return_contract={**STATELESS_RETURN_CONTRACT, **_RETURNS_OVERRIDES},
            )
        else:
            api_ref = str(v.get("code_policy_api") or "")
        if api_ref:
            text += f"\nAPI REFERENCE: {api_ref}"
        raw_lim = v.get("_stateless_limits")
        limits = (
            json.dumps(dict(raw_lim), ensure_ascii=False, separators=(",", ":"))
            if isinstance(raw_lim, Mapping)
            else str(v.get("execution_limits") or "")
        )
        if limits:
            text += f"\nEXECUTION LIMITS: {limits}"
        return text


def build_robocoliseum_prompt_bundle() -> RoboColiseumPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.robocoliseum``."""
    return RoboColiseumPromptBundle(
        system=_fallback_system,
        user=_user_prompt,
        code_system=_fallback_system,
    )
