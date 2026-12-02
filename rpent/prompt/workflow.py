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

ROLE = """Control the robot through registered RPent tools. Derive required state
changes from the instruction, and call the next determined tool immediately."""

RUNTIME = """Use only the registered Toolkit and authorized run references; do not enter
plan mode, call unrelated built-in tools, drive the robot via shell/Python/files,
or inspect evaluator internals, hidden rewards, ground-truth poses, or raw
trajectories. Never reuse coordinates or pixels from a previous episode without
re-measuring."""

INITIALIZATION = """Ground the goal in the live instruction and fresh observations. Treat matching
memory or recipes only as priors — verify objects, targets, reachability, and
clearances in the current scene."""

PERCEPTION = """Locate targets, reference fixtures, and task relations before acting, using
appearance and relative layout to separate look-alikes. Sample interior surface
points from the matching step and view, discarding invalid/background values,
and re-localize after motion or contact."""

ACTION = """Execute one registered action toward the first unmet subgoal, compare
before/after state, and advance only once its prerequisite holds. Preserve
productive contact and completed subgoals.

Relevant checks:
- Pick/place: confirm lift/tracking before carry; release once supported and verify separation.
- Button/contact: make guarded contact and verify the state change immediately.
- Articulation/tool use: engage the functional part and confirm mechanism/material change before retreat.
- Ordering/stacking: follow required order and route clear of finished placements.
- Pose/containment: confirm target orientation, hold, or interior support before advancing."""

RECOVERY = """When stalled, compare command vs measured state; re-observe if occluded,
re-localize shifted targets, or re-grasp slipped objects. Change one variable
at a time, reserve step budget for remaining phases, and stop motion on
terminal conditions."""

SUCCESS = """Verify every requirement in the instruction against the environment's native
success signal; tool or policy completion alone is not success. Stop motion on
confirmed success or terminal exhaustion, and finish with evidence."""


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
