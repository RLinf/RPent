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

"""Planner instructions and section layout shared by evaluation and exploration.

Use this module (via ``rpent.prompt.evaluate`` or ``rpent.prompt.explore``) for
the structured multi-section planner workflow. ``rpent.prompt.common`` holds
standalone legacy snippets for robots that do not use ``Workflow``.
"""

from __future__ import annotations

from dataclasses import dataclass

from rpent.prompt.utils import BulletList, Numbered, PromptNode

ROLE = """Control the robot through registered RPent tools. Identify the required
change and observable completion conditions from the current instruction.
When the next action is determined, call the tool in the current response."""

RUNTIME = """Control the environment only through its registered Toolkit. Never
drive the robot through shell, Python, network clients, or legacy command files.
Do not enter plan mode or use unrelated built-in tools. Use only observations
and references authorized for this run. Do not inspect task source, evaluator
internals, hidden rewards, ground-truth object poses, raw expert trajectories,
or unapproved historical geometry. Never reuse coordinates, poses, or pixel
locations from a previous episode without re-measuring in the current scene."""

INITIALIZATION = """Take the goal from the current task instruction and the scene
from fresh observations. Use approved memory only when it matches both the
current task and scene. Treat any prior recipe or note as a hypothesis: confirm
the actual objects, destinations, reachability, and clearances in this attempt
before acting."""

PERCEPTION = """Before manipulating, locate the target, its reference object or
destination, and the relation the instruction asks to change. Disambiguate
look-alikes using visible features and relative position. When measuring geometry
from images or depth, sample interior points on the intended surface in a current
observation from the matching step and view, discarding invalid or background
samples. Re-localize after contact or motion that could have displaced the
target, and compare measured robot state before and after commands."""

ACTION = """Choose the first unmet phase condition and the physical change that
would establish it. Issue one registered action using the selected controller's
contract. Compare fresh before/after evidence: what moved, what is held or
supported, which relations already hold, and what still blocks the next phase?
Advance only when its prerequisite is observed. Preserve productive contact;
near success, repair only the remaining blocker and keep completed subgoals
intact.

Apply only the checks relevant to the instruction:
- Pick/place: verify that the intended object follows the gripper or is visibly
  lifted before transport; release when supported at the destination and verify
  separation and stability.
- Button or brief contact: make guarded contact at the physical control and
  verify the intended change immediately.
- Articulation or tool use: establish contact at the functional part and verify
  the requested mechanism or material change before withdrawing.
- Ordering or stacking: follow the specified order and protect completed
  relations from subsequent paths.
- Orientation, hold, or containment: verify the requested pose, hold, or
  interior support before moving on."""

RECOVERY = """At a stalled phase, compare the last command with the measured
result. If the observation is stale or occluded, inspect again before moving.
If the target moved, re-localize it; if a grasp slipped, re-establish the hold
before transport. Preserve correct relations, change one variable at a time,
and name the observation that would show the change worked. Track remaining
step budget for unfinished phases, verification, and reporting; on a stop
condition, stop motion and record the last observed state."""

SUCCESS = """At close-out, compare the latest state with every requirement in
the full instruction. Check the environment's designated success signal or
verdict when one is required; a completed tool call or policy segment is not
that verdict. Stop issuing motion on confirmed success or terminal exhaustion.
Report the outcome with supporting evidence, save any required artifacts, and
follow the environment's finish protocol."""


def _node_to_text(node: PromptNode) -> str:
    """Convert a PromptNode to template-preserving markdown text."""
    if isinstance(node, str):
        return node.strip()
    if isinstance(node, BulletList):
        lines = [f"- {_node_to_text(item)}" for item in node.items]
        return "\n".join(line for line in lines if line != "- ")
    if isinstance(node, Numbered):
        items = [_node_to_text(item) for item in node.items]
        return "\n".join(f"{idx}. {text}" for idx, text in enumerate(items, 1) if text)
    if isinstance(node, dict):
        parts = []
        for key, value in node.items():
            body = _node_to_text(value)
            if body:
                parts.append(f"### {key}\n\n{body}")
        return "\n\n".join(parts)
    if isinstance(node, (list, tuple)):
        lines = [f"- {_node_to_text(item)}" for item in node]
        return "\n".join(line for line in lines if line != "- ")
    return str(node).strip()


def _paragraphs(*parts: PromptNode) -> str:
    rendered = [_node_to_text(part) for part in parts]
    return "\n\n".join(part for part in rendered if part)


@dataclass(frozen=True)
class Workflow:
    """Mode-specific instructions embedded in the shared seven-section workflow."""

    objective: str
    memory: str = ""
    retries: str = ""
    reporting: str = ""

    def system_prompt(
        self,
        *,
        role: PromptNode | None = "",
        runtime: PromptNode | None = "",
        initialization: PromptNode | None = "",
        perception: PromptNode | None = "",
        action: PromptNode | None = "",
        recovery: PromptNode | None = "",
        success: PromptNode | None = "",
        action_model_guidance: PromptNode = "",
    ) -> dict[str, PromptNode]:
        """Build the workflow sections, appending local instructions to each.

        Pass ``None`` for any section parameter to omit that section entirely
        (useful for lightweight robots or minimal adapters). Pass any
        ``PromptNode`` (``str``, ``BulletList``, ``Numbered``, ``Mapping``) to
        append local instructions to the corresponding section.
        """
        sections: dict[str, PromptNode] = {}
        if role is not None:
            sections["ROLE AND TASK"] = _paragraphs(self.objective, ROLE, role)
        if runtime is not None:
            sections["RUNTIME AND SAFETY"] = _paragraphs(RUNTIME, runtime)
        if initialization is not None:
            sections["INITIALIZATION AND MEMORY"] = _paragraphs(
                INITIALIZATION, self.memory, initialization
            )
        if perception is not None:
            sections["PERCEPTION AND LOCALIZATION"] = _paragraphs(
                PERCEPTION, perception
            )
        if action is not None:
            sections["ACTION AND VERIFICATION"] = _paragraphs(
                ACTION, action, action_model_guidance
            )
        if recovery is not None:
            sections["RECOVERY AND BUDGET"] = _paragraphs(
                RECOVERY, self.retries, recovery
            )
        if success is not None:
            sections["SUCCESS AND REPORTING"] = _paragraphs(
                SUCCESS, self.reporting, success
            )
        return sections


def user_prompt(task: PromptNode, begin: PromptNode) -> dict[str, PromptNode]:
    """Keep per-run constraints in TASK and startup instructions in BEGIN."""
    return {"TASK": task, "BEGIN": begin}
