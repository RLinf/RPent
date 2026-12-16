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

from components.tools.r1.units import CENTIMETERS
from rpent.r1.validation import DEFAULT_MAX_PARALLEL_READ_CALLS

_REASONING_GUIDANCE = (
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
    include_cheatsheet = variables.get("include_orientation_cheatsheet", True)
    names: list[str] = ["general.md"]
    if include_cheatsheet:
        names.append("orientation_cheatsheet.md")
    sections = [(prompts / name).read_text().strip() for name in names]
    sections.extend(
        [
            instructions.strip(),
            (prompts / "episode.md").read_text().strip(),
        ]
    )
    raw_max_parallel = variables.get("max_parallel_read_calls")
    max_parallel_read = (
        DEFAULT_MAX_PARALLEL_READ_CALLS
        if raw_max_parallel is None
        else max(1, int(raw_max_parallel))  # type: ignore[arg-type]
    )
    if max_parallel_read > 1:
        sections[-1] = sections[-1].replace(
            "Emit exactly one tool call per reply.",
            f"Call execute_actions, view_env, or any termination tool alone as the single tool call in a reply. "
            f"Read-only measurements (segment and back_project) may be batched up to {max_parallel_read} calls "
            f"in one reply (text-only segment(prompt=...) may query any camera on the current step, while "
            f"point/pixel/box or historical-step queries require an already-displayed (step, camera) view); any "
            f"back_project(mask_id=...) in a batch must reference a mask_id returned in an earlier turn—never guess "
            f"a mask_id in the same turn as segment.",
        )
    if not variables.get("reasoning", True):
        sections[-1] = sections[-1].replace(
            _REASONING_GUIDANCE,
            "Call the next tool directly without reasoning or explanatory text.",
        )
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
    return CENTIMETERS.description("\n\n".join(sections), strip_examples=False)


def user_prompt(variables: Mapping[str, object] | None = None) -> str:
    """Introduce the task and initial measured state."""
    return "The task and the measured initial state follow."
