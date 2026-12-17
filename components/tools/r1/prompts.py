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

"""Shared instructions for tool-driven episodes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from components.tools.r1.units import CENTIMETERS
from rpent.r1.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    READONLY_MEASUREMENT_TOOLS,
)
from rpent.utils.templates import substitute_text

USER_PROMPT = "The task and the measured initial state follow."
DYNAMIC_ACTION_HINT = (
    "Use the declared actions for this robot. "
    "Set observe to none, all, or a declared camera."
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
    instructions: str, variables: Mapping[str, object] | None = None
) -> str:
    """Render the R1 robot system prompt in its published action units."""

    variables = variables or {}
    prompts = Path(__file__).parent / "prompts"
    sections = [(prompts / "general.md").read_text().strip()]
    if variables.get("include_orientation_cheatsheet", True):
        sections.append((prompts / "orientation_cheatsheet.md").read_text().strip())
    sections.extend(
        (instructions.strip(), (prompts / "episode.md").read_text().strip())
    )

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
        perception += "\n\n" + (prompts / "depth.md").read_text().strip()
        query_hint = " For pixel or box queries pass the matching camera name and observation step—never mix an old pixel with new depth"
        if segment:
            query_hint += "; for back_project(mask_id=...) omit camera and step since the mask already binds both"
        query_hint += "."
    fields = {
        "call_rule": call_rule,
        "measurement_tools": measurements or "the camera views",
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
            "compare it with object size_xyz_cm to help judge whether an object is held."
        )
    sections.append(" ".join(action_lines))
    text = substitute_text("\n\n".join(sections), fields)
    return CENTIMETERS.description(text, strip_examples=False)
