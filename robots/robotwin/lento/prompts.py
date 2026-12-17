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

"""Student Python policy for native RoboTwin control."""

from __future__ import annotations

import json
from collections.abc import Mapping

from robots.robotwin.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    LEGACY_HISTORY_INPUT_GUIDANCE,
    QWEN_PYTHON_FORMAT,
    STRUCTURED_FULL_FEEDBACK_HISTORY,
    STRUCTURED_PERSISTENCE_AND_BUDGET,
    STRUCTURED_SUBMISSION_PROTOCOL,
    StatelessToolPresentation,
    stateless_code_json_api_reference,
)
from rpent.prompt.utils import format_prompt
from rpent.robots.prompt_bundle import PromptBundle

_PYTHON_EXECUTION = """robo exposes only the methods in the API reference. Call them with keyword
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

# The RoboTwin prompt omits the 120-cell example and keeps the original line break.
_BUDGET = STRUCTURED_PERSISTENCE_AND_BUDGET.replace(
    " Do not\ninterpret 32 total ACTs or roughly 30 cells as the end of a 120-cell task.\n",
    " ",
)

_ROBOT_AND_OBSERVATIONS = """Control RoboTwin dual six-joint arms using the advertised Lento interface. The task and API reference are fixed. Each update provides current state and calibrated RGB images from head, left_wrist, right_wrist. Use measured world XYZ and radians."""

_GRIPPER = """Use set_gripper(gripper=-1, steps=20) to release. Each physical action returns a
fresh observation; move a wrist camera with move_pose to inspect another view.
Use only the primitives listed in Capabilities and the API reference.
For set_gripper, move_pose and move_delta, use gripper=0 to preserve the
actuator target/preload throughout all control steps.
-1 opens; +1 closes. The native motion primitives remain usable after grasping."""

_GROUNDING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
move_pose.target with query, camera and optional offset_xyz. A previous ground
result does not authorize direct xyz; use its descriptive target again.
Orientation-only move_pose and relative move_delta remain available.
Treat Molmo as your spatial pointing eyes. You can request a particular visible
point by describing it precisely, not just an object name: identify the object
by color/shape/markings, its position relative to visible landmarks, the exact
part (handle midpoint, rim corner, exposed edge, interior floor), and nearby
look-alikes to exclude. Name the camera whose current image you are describing.
For example: target={query:"midpoint of the exposed gray handle on the lower
open drawer, below the bowl, not the upper drawer handle",camera:"right_wrist",
offset_xyz:[0,0,0.05]}. Do not assume only category centers can be selected.
Molmo can locate many such visible points, including useful placement surfaces;
if uncertain, improve the description or viewpoint instead of inventing world
XYZ or hiding an absolute target inside offset_xyz. Offsets are relative world
meter adjustments from the measured surface, selected for gripper clearance.
It may fail or select a different part: inspect its returned
pixel/XYZ and current images. A surface measurement is not a full gripper pose;
choose appropriate offset_xyz, approach and orientation. When identity or
geometry is unclear, move the wrist camera with move_pose and look again."""

_GRASPING = """Automatic cuRobo pick is disabled in both ACT and Python modes. Follow the
active Grounding rules to select positions and choose gripper offset/orientation.
Approach with move_pose, refine with
move_delta, close with set_gripper, and lift while holding. No VLA or cuRobo place."""

_MOTION_PRIMITIVES = """Robot backend: RoboTwin dual six-joint arms. Active cameras: head, left_wrist, right_wrist.
Default arm: {{default_arm}}. Allowed arms: left, right.
Select arm=left or right on movement and gripper calls; omitted arm uses the configured default. Uncommanded arm is held. Native motion uses the installed RPent plan_arm_path and qpos execution, NOT LIBERO OSC. Public -1=open,+1=close,0=keep is converted to native 1=open,0=closed. Use gripper=0 to keep the current gripper target during movement. Quaternions are native TCP xyzw in WORLD coordinates, not robot tool-link poses. Navigation is not exposed.
move_pose selects an absolute WORLD position using the active Grounding rules.
Omit quaternion_xyzw to keep orientation; omit position
for orientation-only motion. Use quaternion_xyzw=[x,y,z,w] for absolute orientation.
move_delta accepts WORLD dxyz meters and optional rotation_vector_world=[rx,ry,rz]
in radians, composed onto measured start orientation. Pure rotation can omit dxyz.
Do not use target_pitch/yaw or delta_pitch/yaw: those are LIBERO-only conventions.
Use small steps near contact; lift, traverse via waypoints, then lower. A motion
may partially execute before failure. Images and raw finger contacts determine
what happened; completed is not possession. The coarse map is not object truth."""

_PYTHON_MOTION_COMPOSITION = """RoboTwin: every motion/gripper call selects arm=left/right or uses the configured
DEFAULT arm. A previous call does not change that default. Use WORLD-from-native-TCP
quaternion_xyzw or rotation_vector_world, not LIBERO pitch/yaw parameters.
Read data.state()['robot']['arms'][arm] for that arm, not the default-arm alias.
Use robo.parallel(actions=[left_ACT, right_ACT])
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

Use parallel for independent task-relevant arm movements when clearance and task ordering permit. Do not move an idle arm merely to use parallel.
For numeric corrections use the latest returned pose and bounded retries; do not blindly repeat the original relative delta. End the cell when fresh images are needed to judge identity or contact."""

_EXECUTION_FEEDBACK = """Judge possession from images, finger positions and raw contact feedback yourself.
Pad readings cover finger pads, not every robot contact; their absence alone
does not prove an empty hand.
Do not release because a backend certificate is absent. Observe real progress.
An observation may be historical; use its explicit observation_id. Labels and
object associations are estimates. Native task_success is the final verdict."""

_SEMANTIC_MAP = """Semantic map enabled: coarse segmented regions, category guesses and surface
bounds are estimates, not verified object identities or complete geometry.
IDs can change after motion; overlapping regions can duplicate one object.
observed means seen this capture, historical means not refreshed. Relations are
estimated near/above only, not containment, possession or task success. Compare
with current images and ground measurements.

The model-visible semantic_map is a compact JSON table: zip columns with each objects row; zip view_columns with each views row and relation_columns with each relations row. source is an index into sources (null means unknown), preserving observation IDs. center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses or full object extents. verified flags are [identity,label], not implied by category. historical rows and non-fresh views remain historical; near/above estimates do not prove containment or success. Python data.state() and ACT execution keep the original detailed state contract; this table is only the model-input presentation."""

_ACCESS_BOUNDARIES = (
    """Do not use shell, filesystem, hidden simulator object state or expert scripts."""
)

_ENVIRONMENT_GUIDE = """# RoboTwin operating guide

Use the complete current task instruction to identify the intended objects,
destinations and required relations. The task name alone is not a recipe.
The head image gives the scene layout; left_wrist and right_wrist refine contact
geometry for the same candidate. A measured visible surface is not automatically
an object center or a suitable grasp pose. Category labels and associations are
estimates; resolve ambiguity from current images before committing to contact.

Choose the working arm from reach, approach direction and clearance. Read its
own robot.arms entry; a previous call does not change the default arm. Lento poses
are WORLD native-TCP poses with xyzw quaternions. Do not substitute an older
RPent EEF pose, joint vector, wxyz quaternion or native gripper value. The ACT
adapter performs those conversions. Only the currently advertised tools exist.

Stage in free space, approach with appropriate orientation and clearance, then
use small measured corrections near a rim, table, handle or button. Inspect
achieved position and orientation after a move: a prepared path or completed
waypoint stream does not establish arrival. If a plan is rejected or progress
stalls, reconsider the target, approach, orientation and nearby geometry instead
of repeating an unchanged command or merely increasing its budget.

Use parallel when both arms have independent useful work and sufficient
clearance. Both plans prepare before motion, but there is no general guarantee
of inter-arm avoidance, simultaneous arrival or coordinated shared-object
manipulation. Protect the other arm and already completed subgoals. Do not move
an idle arm only to demonstrate parallel execution. A handover needs evidence
of receiver possession before releasing the giver; it is not two independent
motions that can automatically be grouped.

A closed gripper or completed motion does not prove possession. Combine current
images, finger readings, available contact evidence and the observed response
to a small lift. Unavailable contacts are unknown, not proof of an empty hand.
Preserve grip while transporting. Rotation can sweep the fingers and a held
object through surrounding geometry even when the TCP position is fixed.

For articulation, follow the observed hinge/slide direction while retaining
contact. For placement or insertion, distinguish supported placement from
being merely above the destination. Apply checks that match the task: a pad,
plate or stand is not necessarily a container. Near completion, correct the
remaining unmet relation without undoing completed work.

A Python cell can use structured numeric feedback for bounded adjustments.
End it when choosing the next action requires interpreting a new image. Retain
fresh observation IDs with measurements; old arrays and old target coordinates
do not update themselves. Native task_success, not a visual guess or a completed
ACT, is the task verdict."""

_MAP_OFF = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback; "
    "do not assume missing map information has been verified."
)


def _api_reference(v: Mapping[str, object]) -> str:
    from components.tools.lento import inject_parallel_composition_schema

    names = {
        "move_pose": "BenchMove",
        "move_delta": "BenchDelta",
        "set_gripper": "BenchGripper",
        "ground": "BenchGround",
        "finish": "Finish",
    }
    presentations = {
        name: StatelessToolPresentation(
            title=title, omit_description=True, strip_def_descriptions=True
        )
        for name, title in names.items()
    }
    raw = stateless_code_json_api_reference(
        (t for t in v["_stateless_robot_tools"] if t.name != "parallel"),
        v["_stateless_data_tools"],
        pointing_mode="molmo",
        tool_presentations=presentations,
    )
    api = json.loads(raw)
    methods = api["methods"]
    for key in ("move_delta", "move_pose"):
        # The public numeric spelling also accepts "hold" at execution time.
        grip = methods[key]["properties"]["gripper"]
        grip.pop("anyOf")
        grip.update(
            default=0.0,
            type="number",
            description="-1 opens, +1 closes, 0 preserves the previous gripper control target.",
        )
    methods["finish"]["properties"]["status"]["description"] = (
        "success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains."
    )
    return inject_parallel_composition_schema(json.dumps(api))


class RoboTwinPromptBundle(PromptBundle):
    """Keep the existing toolkit prompts outside Lento evaluation."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        if (variables or {}).get("code_api") == "lento":
            return FULL_FEEDBACK_LAYOUT
        return super().stateless_full_feedback_layout(variables)

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        """Render the student contract with the native instruction and active tools."""
        v = variables or {}
        if variant != "system" or v.get("code_api") != "lento":
            return super().render(variant, variables=variables)
        from components.tools.lento.state_format import move_delta_guidance
        from robots.robotwin.lento.contracts import PRIMITIVES

        sections = {
            "Python execution": STRUCTURED_SUBMISSION_PROTOCOL
            + "\n\n"
            + _PYTHON_EXECUTION
            + "\n\n"
            + _BUDGET,
            "Robot and observations": _ROBOT_AND_OBSERVATIONS,
            "Gripper": _GRIPPER,
            "Grounding": _GROUNDING,
            "Grasping": _GRASPING,
            "Motion primitives": _MOTION_PRIMITIVES,
            "Python motion composition": _PYTHON_MOTION_COMPOSITION,
            "Execution feedback": _EXECUTION_FEEDBACK,
            "History": STRUCTURED_FULL_FEEDBACK_HISTORY
            + "\n"
            + LEGACY_HISTORY_INPUT_GUIDANCE,
            "Semantic map": _SEMANTIC_MAP if v["semantic_map_enabled"] else _MAP_OFF,
            "Capabilities": "Enabled ACT primitives: " + ", ".join(sorted(PRIMITIVES)),
            "Access boundaries": _ACCESS_BOUNDARIES,
            "Task": "{{task}}",
            "API reference": "{{api_reference}}",
            "Execution limits": "{{limits}}",
            "Coordinate frame": move_delta_guidance("head"),
            "Environment guide": _ENVIRONMENT_GUIDE,
        }
        return (
            format_prompt(
                sections,
                variables={
                    "task": v["task_language"],
                    "default_arm": v["default_arm"],
                    "api_reference": _api_reference(v),
                    "limits": json.dumps(v["_stateless_limits"], separators=(",", ":")),
                },
            )
            + QWEN_PYTHON_FORMAT
        )


def build_robotwin_prompt_bundle() -> RoboTwinPromptBundle:
    """Build the shared entry point for the default and Lento prompts."""
    return RoboTwinPromptBundle(
        system=system_prompt, user=user_prompt, code_system=code_system_prompt
    )
