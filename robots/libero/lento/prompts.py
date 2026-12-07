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

"""LIBERO robot-specific system prompt sections for Lento stateless code mode.

Robot-agnostic protocol sections (single-cell submission, stdout exclusion,
persistence/task budget, and history policy) live in the core loop and are
deliberately not duplicated here.
"""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    StatelessCodePrompt,
    StatelessToolPresentation,
)
from rpent.prompt.utils import PromptNode

LENTO_PRIMITIVE_NAMES: tuple[str, ...] = (
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
)

_V3_RUNTIME_RULES = """robo exposes only the methods in the API reference. Call them with keyword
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
that native servo motion is collision-checked. Use only the advertised API."""

_V3_ROTATION_EXAMPLES = """Full three-axis rotation is available through the same Python methods:
robo.move_delta(dxyz=[0,0,0.03], rotation_vector_world=[0,0.12,0], gripper="hold")
translates +3 cm in world Z and rotates +0.12 rad about world Y simultaneously.
robo.move_pose(quaternion_xyzw=q_goal, gripper="hold") uses an absolute
world-from-EEF unit quaternion [x,y,z,w]; omit position to rotate in place.
The rotation vector is axis times angle, not Euler angles, and left-multiplies
the execution-start orientation. Do not mix it with delta_pitch/delta_yaw;
do not mix quaternion_xyzw with target_pitch/target_yaw. Legacy angles remain
available.
Use data.state()['robot']['eef_quaternion_xyzw'] for the measured orientation;
re-read after movement rather than assuming an old quaternion is current."""

_GENERAL_PREFIX = """Control this LIBERO Panda through persistent Python cells. The task and the
Python API reference below are fixed; each observation update supplies the current state and
current agentview/wrist 512 RGB images. Use measured world XYZ and radians.
The exposed native motion primitives remain usable before and after grasping.
move_delta accepts dxyz=[dx,dy,dz] in WORLD meters and optional delta_pitch /
delta_yaw in radians, relative to the current measured native pitch/yaw angles.
All components may change together. Omit dxyz for pure rotation; omitted angles
hold orientation. move_pose combines absolute XYZ and target_pitch/target_yaw;
omit XYZ for orientation-only motion. Omitted pose components stay unchanged.
For full three-axis orientation prefer move_pose(quaternion_xyzw=[x,y,z,w])
for an absolute world-from-EEF unit quaternion, or
move_delta(rotation_vector_world=[rx,ry,rz]) for a relative WORLD-axis rotation
vector in radians. Its direction is the rotation axis and its norm is the angle;
it is NOT three Euler angles. Positive angles follow the right-hand rule.
The relative goal is R_goal = Exp(vector) @ R_start, using execution-start pose.
For example rotation_vector_world=[0,0.12,0] rotates +0.12 rad about WORLD Y.
Combine dxyz and rotation_vector_world to translate and rotate simultaneously.
Do not combine quaternion_xyzw with target_pitch/target_yaw, or
rotation_vector_world with delta_pitch/delta_yaw, in the same call.
In Molmo mode an orientation-only quaternion needs no target; translation still
requires a descriptive target, never direct xyz. Omitted orientation keeps the
existing hold behavior. Inspect final quaternion and orientation_error_rad;
completed motion does not imply successful grasping.
Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a
fresh observation; move the wrist camera with move_pose to inspect another view.
The public primitives are move_pose, move_delta, set_gripper, ground,
and finish. gripper=0 or 'hold' preserves
the actuator target/preload, not zero force. -1 opens; +1 closes.
"""

_GENERAL_PIXEL_POINTING = """Select pixels YOURSELF in the current agentview/wrist 512x512 images.
Molmo is disabled. ground accepts pixel_xy=[column,row], camera and the current
observation_id, returning measured world XYZ from depth. Origin is top-left;
columns increase rightward and rows downward. move_pose may instead use
target={pixel_xy:[u,v],camera:...,observation_id:...,offset_xyz:[dx,dy,dz]}.
Use a visible surface pixel, inspect the returned point and choose gripper
offset/orientation yourself. Move the wrist camera with move_pose if unclear.
Use move_pose/move_delta and set_gripper for grasping and articulated contacts.
"""

_GENERAL_MOLMO_POINTING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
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
Automatic cuRobo pick is disabled. Use ground for visible surface points,
choose gripper offset/orientation, approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place.
"""


_COMPACT_DYNAMIC_EXECUTION = """DYNAMIC / CONVEYOR EFFICIENCY RULES:
- Minimize separate Coder turns on moving targets! Chain approach + immediate fresh re-ground descent + grasp + lift inside ONE Python cell instead of stopping to think while hovering above the target:
  1. `r1 = robo.move_pose(target={'query': '...', 'camera': 'agentview', 'offset_xyz': [0, 0, 0.08]}, gripper=-1, explanation='...')`
  2. `if r1['result']['status'] == 'completed': r2 = robo.move_pose(target={'query': '...', 'camera': 'agentview', 'offset_xyz': [0, 0, -0.015]}, gripper=-1, explanation='...')` (each `move_pose` automatically captures the freshest post-motion frame; do not end the cell just to hover!)
  3. `if r2['result']['status'] == 'completed': robo.set_gripper(gripper=1, steps=12, explanation='...'); robo.move_delta(dxyz=[0, 0, 0.14], gripper='hold', explanation='...')`
- Similarly, when the placement destination (basket/plate/bowl/drawer) is clearly visible in agentview, chain transport + lower + open (`steps=10`) + retreat in ONE cell rather than pausing midway for another Coder turn.
- Keep gripper settling concise (`steps=12` for close, `steps=10` for open). Only split into a fresh cell if an action was interrupted, failed, or needs close wrist inspection."""


_GENERAL_SUFFIX = """Judge possession from images, finger positions and raw contact feedback yourself.
Pad readings cover finger pads, not every robot contact; their absence alone
does not prove an empty hand.
Do not release because a backend certificate is absent. Observe real progress.
An observation may be historical; use its explicit observation_id. Labels and
object associations are estimates. Native task_success is the final verdict."""

TEACHER_EXPLANATION = """Include an ENGLISH explanation keyword argument in every single-ACT robo method call: one or two short user-facing sentences stating
what you intend to do and the expected observable effect. For ground describe
the selected object/part. For motion describe the target or relative offset,
grip command and expected contact/clearance. For rotation explicitly state
absolute target vs relative increment, rotation axis/frame, sign and magnitude in radians
(and approximate degrees if useful), and the intended physical orientation.
For example: move_delta(delta_yaw=0.1, explanation="Rotate yaw by +0.1 rad
(about 5.7 degrees) from the measured heading while holding grip to align the
fingers with the visible edge."). Use Python keyword arguments inside the submitted cell.
Report the decision summary only; do not provide hidden chain-of-thought.
explanation is a log annotation, not a motion instruction or success claim."""

MOTION_GUIDANCE = """Motion and contact guidance for the merged primitives:
- Rotation meanings: target_pitch / target_yaw in move_pose are ABSOLUTE
  native measured angles; delta_pitch / delta_yaw in move_delta are increments
  from the angles measured immediately before execution, not velocity commands.
  All angles are radians: pi/2=1.5708 (90 degrees), pi=3.1416 (180 degrees).
  With R the world-from-EEF matrix from quaternion [x,y,z,w], native pitch is
  atan2(R[1,2],-R[2,2]); native yaw is atan2(R[1,0],R[0,0]). This pitch is a
  controller-specific tilt, not a generic Euler Y angle. Near the default
  downward orientation and zero yaw, pitch=0 points tool Z down, +pi/2 tilts
  toward world +Y, -pi/2 toward -Y. Yaw is world-Z heading of tool X, positive
  from +X toward +Y. Do not infer rotation sign from image left/right; use the
  measured pose and verify small changes, especially at large coupled tilts.
  Example: move_delta(delta_pitch=0.1,delta_yaw=-0.1) rotates in place by
  about +5.7 / -5.7 degrees; add dxyz to translate simultaneously. In Molmo
  mode, move_pose(target_pitch=0,target_yaw=0) rotates at the current position;
  moving and rotating together uses a descriptive target, never direct xyz.
  Omitted angles preserve orientation; explicit zero is an absolute zero goal
  in move_pose but a zero increment in move_delta. For full three-axis rotation use move_pose(quaternion_xyzw=[x,y,z,w]) or move_delta(rotation_vector_world=[rx,ry,rz]). Quaternion is absolute world-from-EEF; the relative rotation vector is in WORLD axes, radians, left-multiplied onto the execution-start orientation. Do not mix these with legacy pitch/yaw in one call. Positive rotation follows the right-hand rule. Omit orientation to hold it.
- Use world meters for XYZ and radians for rotation vectors and legacy pitch/yaw. These native OSC servos
  are not cuRobo collision-checked trajectories. Inspect the current images.
- For a long transfer, lift to a clearance height visible in the scene, traverse
  through 2-3 intermediate waypoints, then lower near the destination. Avoid a
  single horizontal jump greater than 0.30 m: native OSC can flip configuration
  or stall. Use modest waypoints for both absolute and relative movement.
- move_pose with only XYZ preserves orientation. If cabinet-front / low-shelf
  motion stalls, change position AND pitch/yaw together with move_pose, or use
  dxyz plus delta_pitch/delta_yaw in move_delta. Repeating a fixed-orientation
  move or merely increasing max_steps does not resolve a contact or singularity.
- move_delta without rotation keeps the existing translation defaults: at most
  0.30 m per request, step_clip default 0.008 m and at most 0.025 m, tol default
  0.003 m, max_steps default 120. Use small increments near contact. step_clip
  is a per-control-step translation cap, not the requested total displacement.
- For move_pose, position-only defaults are 80 steps / step_clip 0.025 m;
  an orientation target uses the joint position-orientation servo with defaults
  150 steps / step_clip 0.02 m. Position tol defaults to 0.012 m, orientation
  tol to 0.05 rad. A relative rotation uses move_delta's 120-step / 0.008 m /
  0.003 m defaults. Tune only as needed and check the achieved pose.
- Carry with gripper='hold' (or numeric 0). set_gripper(+1, steps=...) closes
  while retaining the current end-effector pose and can firm up a grip.
  set_gripper(-1, steps=20) opens at the current pose; then retreat and inspect
  support/placement. Omitted set_gripper steps means 5, not 20.
- For an articulated handle, establish contact/grip, then use short held-grip
  moves and adapt the direction to the observed hinge/slide motion. A curved
  path can require simultaneous changes of multiple XYZ components. Do not
  open the gripper just because an intermediate motion missed its endpoint.
- An execution_failed result can still mean partial movement/contact. Compare
  requested and achieved poses, finger readings and images before retrying.
  A completed motion alone does not certify possession or task completion.
- Use agentview for global layout and wrist for nearby details, occlusions and
  container interiors. If identity or depth is unclear, move the wrist camera
  and inspect the fresh images. Pixel coordinates must match that camera and
  observation. A measured visible surface point needs a chosen gripper offset;
  it is not automatically the object's center, container center or grasp pose.
  Multiple ground calls on visible points can help estimate a center; only
  single-point grounding is implemented here, not rectangular region sampling."""


def move_delta_guidance(
    reference_view: str = "agentview", *, python: bool = True
) -> str:
    """Shared camera-to-world displacement guidance (camera-to-world displacement helper)."""
    guidance = (
        f"Use {reference_view} as the primary visual reference for motion direction. "
        "move_delta.dxyz is a displacement in this environment's world axes, in "
        "meters, from the measured end-effector position at execution start. "
        "Image directions depend on the camera orientation. Use the calibration "
        "of the current view when converting image directions to world directions."
    )
    if python:
        guidance += (
            " Read the current camera's world_from_camera via data.read() and "
            "state observation_refs. The first three columns of its rotation block "
            "point image-right, image-down and optical-forward in world coordinates. "
            "Multiply a metric camera-frame displacement by that rotation block. "
            "For motion along a table or canvas, project the direction onto its "
            "plane and normalize before scaling to the desired distance."
        )
    return guidance


SEMANTIC_MAP_ENABLED_GUIDANCE = (
    "Semantic map enabled: coarse segmented regions, category guesses and surface "
    "bounds are estimates, not verified object identities or complete geometry. "
    "IDs can change after motion; overlapping regions can duplicate one object. "
    "observed means seen this capture, historical means not refreshed. Relations "
    "are estimated near/above only, not containment, possession or task success. "
    "Compare with current images and ground measurements."
)

SEMANTIC_MAP_DISABLED_GUIDANCE = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback; do not assume "
    "missing map information has been verified."
)

MAP_INPUT_GUIDANCE = (
    "The model-visible semantic_map is a compact JSON table: zip columns with each objects row; "
    "zip view_columns with each views row and relation_columns with each relations row. "
    "source is an index into sources (null means unknown), preserving observation IDs. "
    "center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses "
    "or full object extents. verified flags are [identity,label], not implied by category. "
    "historical rows and non-fresh views remain historical; near/above estimates do not prove "
    "containment or success. Python data.state() and ACT execution keep the original detailed "
    "state contract; this table is only the model-input presentation."
)


def _build_sections(
    variables: Mapping[str, object] | None = None,
    *,
    python_camera_in_motion_details: bool,
) -> tuple[dict[str, str], str | None]:
    vars_ = variables or {}
    pointing_mode = str(vars_.get("pointing_mode", "pixel"))
    if pointing_mode not in {"pixel", "molmo"}:
        raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")

    pointing_block = (
        _GENERAL_PIXEL_POINTING if pointing_mode == "pixel" else _GENERAL_MOLMO_POINTING
    )
    general = _GENERAL_PREFIX + pointing_block + _GENERAL_SUFFIX
    if vars_.get("code_explanation"):
        general += "\n\n" + TEACHER_EXPLANATION
    dynamic_motion = vars_.get("dynamic_motion")
    compact_grasp = bool(vars_.get("compact_grasp_prompt", False))
    if not compact_grasp and dynamic_motion is not None:
        compact_grasp = bool(
            dynamic_motion.get("compact_grasp_prompt", False)
            if isinstance(dynamic_motion, Mapping)
            else getattr(dynamic_motion, "compact_grasp_prompt", False)
        )
    if compact_grasp:
        general += "\n\n" + _COMPACT_DYNAMIC_EXECUTION

    semantic_map_enabled = bool(vars_.get("semantic_map_enabled", False))
    semantic_map_block = (
        (
            SEMANTIC_MAP_ENABLED_GUIDANCE
            if semantic_map_enabled
            else SEMANTIC_MAP_DISABLED_GUIDANCE
        )
        + "\n"
        + MAP_INPUT_GUIDANCE
    )

    task_text = vars_.get("task_language")
    if not isinstance(task_text, str) or not task_text.strip():
        raw_task = vars_.get("task")
        task_text = (
            raw_task.strip() if isinstance(raw_task, str) and raw_task.strip() else None
        )
    else:
        task_text = task_text.strip()

    motion_details = (
        (MOTION_GUIDANCE + "\n" + move_delta_guidance("agentview", python=True))
        if python_camera_in_motion_details
        else (
            "\n"
            + MOTION_GUIDANCE
            + "\n\n"
            + move_delta_guidance("agentview", python=False)
        )
    )
    sections: dict[str, str] = {
        "GENERAL": general,
        "NATIVE_MOTION_DETAILS": motion_details,
        "SEMANTIC_MAP": semantic_map_block,
        "CAPABILITIES": "Enabled ACT primitives: "
        + ", ".join(sorted(LENTO_PRIMITIVE_NAMES)),
    }
    return sections, task_text


def code_system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return LIBERO's Lento robot-specific operating sections for ``code_system``."""
    sections, task_text = _build_sections(
        variables, python_camera_in_motion_details=True
    )
    result: dict[str, PromptNode] = dict(sections)
    if task_text is not None:
        result["TASK"] = task_text
    return result


_EXPLANATION_PROPERTY_DESCRIPTION = (
    "Brief user-facing action intent and expected effect, not private reasoning. "
    "For motion state target/offset and grip; for rotation state absolute vs "
    "relative, axis/sign, radians and intended physical change. This is logged "
    "only, never a controller argument."
)

_MOVE_POSE_DESCRIPTION = (
    "Absolute native OSC pose servo. Omit angles to hold orientation; omit\n"
    "position to rotate in place. Split long transfers into clearance waypoints;\n"
    "jointly adjust XYZ and pitch/yaw near shelves if fixed-orientation motion stalls."
)

_MOVE_DELTA_DESCRIPTION = (
    "Relative world XYZ and native pitch/yaw increments, jointly executed.\n"
    "Omit dxyz for pure rotation; retain grip during carry/contact. Native OSC,\n"
    "not collision-checked planning; use short increments near contacts."
)

_SET_GRIPPER_DESCRIPTION = (
    "Hold end-effector pose and drive fingers for steps controls: -1 opens,\n"
    "+1 closes, 0 preserves actuator target. Use -1 with steps=20 for release."
)


def _lento_tool_presentations(
    pointing_mode: str,
) -> dict[str, StatelessToolPresentation]:
    """Stateless-only Lento API schema presentation overrides for LIBERO tools."""
    is_molmo = pointing_mode == "molmo"
    move_pose_presentation = StatelessToolPresentation(
        title="Move" if is_molmo else "PixelMove",
        description=_MOVE_POSE_DESCRIPTION,
        clear_unspecified_property_descriptions=True,
        property_descriptions={
            "explanation": _EXPLANATION_PROPERTY_DESCRIPTION,
            "quaternion_xyzw": (
                "Absolute world-from-EEF unit quaternion [x,y,z,w], all three "
                "rotational degrees of freedom. Mutually exclusive with "
                "target_pitch/target_yaw."
            ),
            "target_pitch": (
                "Absolute native tilt radians: atan2(R[1,2],-R[2,2]); zero is "
                "gripper-down near default heading. Not Euler Y pitch."
            ),
            "target_yaw": (
                "Absolute world-Z heading radians: atan2(R[1,0],R[0,0]); tool X "
                "heading, positive +X toward +Y."
            ),
        },
        def_renames={"MolmoTarget": "Surface"}
        if is_molmo
        else {"PixelTarget": "PixelSurface"},
        def_defaults={"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}}
        if is_molmo
        else {"PixelSurface": {"offset_xyz": [0.0, 0.0, 0.0]}},
        def_property_descriptions={"Surface": {"query": None}}
        if is_molmo
        else {
            "PixelSurface": {
                "pixel_xy": (
                    "Selected [column,row] in the current 512x512 camera image; "
                    "origin top-left."
                ),
                "observation_id": "ID of the current image used to select this pixel.",
            }
        },
        strip_def_descriptions=True,
    )
    return {
        "move_pose": move_pose_presentation,
        "move_delta": StatelessToolPresentation(
            title="Delta",
            description=_MOVE_DELTA_DESCRIPTION,
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "explanation": _EXPLANATION_PROPERTY_DESCRIPTION,
                "rotation_vector_world": (
                    "World-axis rotation vector in radians. R_goal = Exp(vector) @ "
                    "R_start. All three rotational degrees; mutually exclusive "
                    "with delta_pitch/delta_yaw."
                ),
                "delta_pitch": (
                    "Increment in native measured tilt, radians, added to "
                    "execution-start pitch; not velocity or Euler Y rotation."
                ),
                "delta_yaw": (
                    "Increment in measured world-Z heading, radians, added to "
                    "execution-start yaw; not velocity."
                ),
            },
        ),
        "set_gripper": StatelessToolPresentation(
            title="Gripper",
            description=_SET_GRIPPER_DESCRIPTION,
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "explanation": _EXPLANATION_PROPERTY_DESCRIPTION,
            },
        ),
        "ground": StatelessToolPresentation(
            title="Ground" if is_molmo else "PixelGround",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "explanation": _EXPLANATION_PROPERTY_DESCRIPTION,
            },
        ),
        "finish": StatelessToolPresentation(
            title="Finish",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "explanation": _EXPLANATION_PROPERTY_DESCRIPTION,
                "status": (
                    "success requires native task success; stuck is reserved for "
                    "explicitly exhausted task budget or host terminal state. "
                    "Continue trying while task budget remains."
                ),
            },
        ),
    }


def stateless_code_prompt(
    variables: Mapping[str, object] | None = None,
) -> StatelessCodePrompt:
    """Return LIBERO's Lento structured slots for ``--planner stateless``."""
    vars_ = variables or {}
    pointing_mode = str(vars_.get("pointing_mode", "pixel"))
    sections, task_text = _build_sections(vars_, python_camera_in_motion_details=False)
    return StatelessCodePrompt(
        leading_guidance=move_delta_guidance("agentview", python=True),
        runtime_rules=_V3_RUNTIME_RULES,
        post_budget_guidance=_V3_ROTATION_EXAMPLES,
        sections=sections,
        task=task_text,
        include_history_section=True,
        history_after="NATIVE_MOTION_DETAILS",
        api_reference_format="json_contract",
        compact_execution_limits=True,
        tool_presentations=_lento_tool_presentations(pointing_mode),
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
