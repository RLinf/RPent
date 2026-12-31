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

"""Shared rollout prompt templates for tool-driven RL episodes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from rpent.utils.templates import substitute_text

__all__ = [
    "DEFAULT_MAX_PARALLEL_READ_CALLS",
    "READONLY_MEASUREMENT_TOOLS",
    "USER_PROMPT",
    "reasoning_guidance",
    "system_prompt",
]

DEFAULT_MAX_PARALLEL_READ_CALLS = 1
READONLY_MEASUREMENT_TOOLS = ("segment", "back_project")

USER_PROMPT = "The task and the measured initial state follow."

_GENERAL_TEMPLATE = """\
You control the described robot through measured observations and the available tools. Complete the current task. The environment supplies the task instruction and judges native success; tool completion and your own assessment cannot change that verdict.

Coordinates and actions
All model-visible positions and geometry use the general frame in metres. Its origin is the measured arm mounting centre, or the midpoint of both mounts for a two-arm robot. +x points forward, +y toward the robot's left and +z upward against gravity. Arm and wrist joint motion does not move this frame. Read the reported table or floor height relative to this origin; zero height is not necessarily the support surface.

pose.xyz refers to the specified grasp TCP, not the camera, wrist joint or lowest fingertip. Use it directly without adding a guessed wrist offset. Absolute orientation_rpy=[roll,pitch,yaw] uses radians and fixed-axis XYZ: R=Rz(yaw)@Ry(pitch)@Rx(roll). The tool's +x is the jaw closing axis and +z the approach axis. [pi,0,yaw] points the approach axis downward; its closing line has horizontal heading yaw. These are tool axes expressed in the general frame, not rotations of the world frame. Omitted move target parts hold the measured value at that action's start. opening is dimensionless: 0 closed, 1 fully open.

The frame of an arm target is measured at the start of that item; execution feedback and perception receipts identify the measured coordinate version.

Seeing and measuring
Pixels are [row,col] from the top-left of the named image; boxes are half-open [row_min,col_min,row_max,col_max]. Keep the camera and capture step with every {{targets}}. Cameras have different viewpoints; screen directions are not world axes. {{perception}}

Executing and checking
Read reached/partial/error, the measured pose, opening and residuals. A command is not evidence of arrival, and closing contact is not proof of holding an object. Leave clearance for the entire gripper, other arm and environment. Approach a visible target through a clear hover, align while clear, descend, close and verify after lifting. For placement, lower, open and retreat so the object can settle. Use partial feedback to choose a smaller correction or a different approach; repeated identical blocked commands consume the budget. Physical tolerances do not change with the displayed position unit. Do not invent observations, hidden object states or completed actions."""

_ORIENTATION_CHEATSHEET = """\
Common grasp orientations (fixed-axis XYZ `orientation_rpy` in radians; general frame `+x` forward, `+y` left, `+z` up; tool `+z` approach axis, `+x` jaw closing axis):

| Grasp orientation | `orientation_rpy` (rad) | Numeric example | Tool approach (`+z`) | Jaw closing (`+x`) | Typical use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Top-down | `[pi, 0, yaw]` | `[3.14, 0, 0]` / `[3.14, 0, 1.57]` | `[0, 0, -1]` (down) | Horizontal heading `yaw` (`0` front-back, `pi/2` left-right) | Tabletop top-down grasp (most common) |
| Forward horizontal (vertical jaws) | `[0, pi/2, 0]` | `[0, 1.57, 0]` | `[+1, 0, 0]` (forward) | `[0, 0, -1]` (vertical close) | Horizontal bars, drawer handles, plugs |
| Forward horizontal (horizontal jaws) | `[pi/2, 0, pi/2]` | `[1.57, 0, 1.57]` | `[+1, 0, 0]` (forward) | `[0, +1, 0]` (left-right close) | Side grasp of upright bottles, cans, door handles |
| 45-deg forward-down (horizontal jaws) | `[3*pi/4, 0, pi/2]` | `[2.36, 0, 1.57]` | `[+0.71, 0, -0.71]` | `[0, +1, 0]` (horizontal left-right) | Angled tabletop grasp, avoiding wrist singularities |
| 45-deg forward-down (angled jaws) | `[pi, -pi/4, 0]` | `[3.14, -0.79, 0]` | `[+0.71, 0, -0.71]` | `[+0.71, 0, +0.71]` | Angled downward grasp of thin horizontal handles |
| Horizontal left / right | `[-pi/2, 0, 0]` / `[pi/2, 0, 0]` | `[-1.57, 0, 0]` / `[1.57, 0, 0]` | `[0, +1, 0]` / `[0, -1, 0]` | `[+1, 0, 0]` (front-back close) | Lateral push or side grasp |

Fixed-axis yaw warning: because `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`, changing `yaw` rotates only the jaw heading when pointing straight down (`[pi, 0, yaw]`); for tilted or horizontal orientations (such as `[pi, -pi/4, 0]`), changing `yaw` rotates the approach axis around world `+z` as well (for example `[pi, -pi/4, pi/2]` points left-down rather than forward-down)."""

_ROLLOUT_TEMPLATE = """\
Keep one conversation for the entire task. {{call_rule}} Older reasoning or camera images may be removed by history compaction; request a fresh view when you need pixels absent from the current history.

All camera views for step=0 are supplied in the opening message, so call {{first_tools}} directly on turn 1 without calling view_env first. Use execute_actions(..., observe=...) for post-motion camera views or view_env to inspect without moving. Perception does not advance physics.{{query_hint}} Observe the measured outcome after moving before selecting the next action.

{{reasoning}} The episode ends automatically as soon as native task success is satisfied (or when the step/turn budget expires). As long as the episode has not ended automatically, the task has NOT yet met the native success criteria: NEVER stop calling tools or emit a plain-text final reply declaring completion based on visual inspection alone. Always issue another tool call to inspect, fine-tune alignment, release the gripper, retract the arm, press fully, or verify every task constraint until the environment itself ends the episode."""

_DEPTH_TEMPLATE = (
    "world_xyz is the per-axis median of valid visible points in the current general axes. "
    "top_z_m is their 95th-percentile height and size_xyz_m the 5th-to-95th-percentile extents. "
    "axis_yaw is the visible surface's horizontal major-axis heading modulo pi, or null when ambiguous; "
    "it is not a commanded gripper angle. z_range_m filters points by general-frame height. "
    "Background and occlusion can bias these measurements. Historical queries keep the image's original "
    "depth and calibration: expressing them in a new coordinate frame does not update an object's old "
    "position. Observe again after objects move."
)


def reasoning_guidance(enabled: bool) -> str:
    """Tell the planner whether to reason before its next tool call."""
    if not enabled:
        return "Call the next tool directly without reasoning or explanatory text."
    return (
        "Keep thinking concise and act-then-observe. "
        "Never spend long derivations proving exact contact geometry or rotation matrices. "
        "Reason briefly about the next decision using observations, not hypothetical completed actions, "
        "and refine from measured feedback."
    )


def system_prompt(
    instructions: str,
    variables: Mapping[str, object] | None = None,
    *,
    units: Any = None,
) -> str:
    """Render the rollout system prompt in SI metres (default) or a unit adapter (e.g. ``CENTIMETERS``)."""
    variables = variables or {}
    sections = [_GENERAL_TEMPLATE]
    if variables.get("include_orientation_cheatsheet", True):
        sections.append(_ORIENTATION_CHEATSHEET)
    sections.extend((instructions.strip(), _ROLLOUT_TEMPLATE))

    raw_max_parallel = variables.get("max_parallel_read_calls")
    max_parallel_read = int(raw_max_parallel or DEFAULT_MAX_PARALLEL_READ_CALLS)  # type: ignore[arg-type]
    tools = cast(
        tuple[str, ...], variables.get("measurements", READONLY_MEASUREMENT_TOOLS)
    )
    segment = "segment" in tools
    depth = "back_project" in tools
    measurements = " and ".join(tools)
    call_rule = "Emit exactly one tool call per reply."
    if max_parallel_read > 1 and tools:
        call_rule = (
            "Call execute_actions, view_env, or any termination tool alone as the single tool call in a reply. "
            f"Read-only measurements ({measurements}) may be batched up to {max_parallel_read} calls in one reply"
        )
        if segment:
            call_rule += (
                " (text-only segment(prompt=...) may query any camera on the current step, while "
                "point/pixel/box or historical-step queries require an already-displayed (step, camera) view)"
            )
            if depth:
                call_rule += (
                    "; any back_project(mask_id=...) in a batch must reference a mask_id returned "
                    "in an earlier turn—never guess a mask_id in the same turn as segment"
                )
            call_rule += "."
        else:
            call_rule += ". Use only previously displayed (step, camera) views."
    query_hint = ""
    perception = "Use the camera views to check the result of each action."
    if segment and depth:
        perception = (
            "segment identifies visible surfaces with SAM3. back_project uses the recorded depth; "
            "neither tool infers an unseen object centre or guarantees a grasp pose."
        )
    elif segment:
        perception = "segment identifies visible surfaces with SAM3."
    elif depth:
        perception = "back_project uses recorded depth to measure visible surfaces."

    if depth:
        perception += "\n\n" + _DEPTH_TEMPLATE
        query_hint = " For pixel or box queries pass the matching camera name and observation step—never mix an old pixel with new depth"
        if segment:
            query_hint += "; for back_project(mask_id=...) omit camera and step since the mask already binds both"
        query_hint += "."
    fields = {
        "call_rule": call_rule,
        "targets": "pixel, box or mask" if segment else "pixel or box",
        "perception": perception,
        "first_tools": "segment, back_project, or execute_actions"
        if len(tools) == 2
        else " or ".join((*tools, "execute_actions")),
        "query_hint": query_hint,
        "reasoning": reasoning_guidance(bool(variables.get("reasoning", True))),
    }
    limit = variables.get("max_actions_per_call", 4)
    action_lines = [
        f"Batch limit: execute_actions accepts 1 to {limit} ordered physical items per call. "
        "The coordinates block is provided at episode start and whenever frame_version changes.",
    ]
    if variables.get("include_jaw_mm", False):
        action_lines.append(
            "jaw_mm reports the measured physical inner clearance between the two gripper pads in millimetres; "
            "compare it with object size_xyz_m to help judge whether an object is held."
        )
    sections.append(" ".join(action_lines))
    text = substitute_text("\n\n".join(sections), fields, strict=True)
    return text if units is None else units.description(text, strip_examples=False)
