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

"""Common prompt for exploration across attempts and session handoffs."""

from __future__ import annotations

from rpent.prompt.utils import PromptNode
from rpent.prompt.workflow import Workflow, _paragraphs, user_prompt

__all__ = ["proposal_frontmatter", "system_prompt", "user_prompt"]

_REPORTING = """On native success, write the solved audit JSON for the winning attempt
alongside the recipe, ground the winning procedure in that attempt's executed
actions, keep failed-attempt lessons separate, write proposals only to
designated inbox paths, and leave published memory intact. On an unsolved exit,
record evidence, blocker, and next hypothesis."""


def proposal_frontmatter(
    *,
    suite: str = "<suite>",
    regime: str = "<regime>",
    task_id: str = "<task identifier>",
    cell: str = "<cell identifier>",
    seed: str = "<seed>",
) -> str:
    """Render task-family and global memory proposal YAML frontmatter."""
    return f"""Begin each proposed task-family or global memory Markdown file with parseable
YAML frontmatter (quote strings with YAML punctuation; use `single-shot` for
one solved cell; `related: []` is optional):

Task-family proposal (`id` resolves to `task-family_{suite}_{regime}_t{task_id}`):

---
scope: task-family
suite: {suite}
regime: {regime}
task_id: {task_id}
task_language: "<verbatim task instruction>"
evidence:
  cells: ["{cell}"]
  attempts: <attempt count>
  solved_seeds: [{seed}]
  failed_seeds: []
confidence: single-shot
---

Global proposal (`id`: `global_<kind>_<short-name>`):

---
scope: global
kind: <primitive|perception|strategy|failure|infra>
title: "<lesson title>"
applies_when: "<conditions for applying the lesson>"
evidence:
  cells: ["{cell}"]
  attempts: <attempt count>
  solved_seeds: [{seed}]
  failed_seeds: []
confidence: single-shot
---"""


_WORKFLOW = Workflow(
    objective="""Solve the task and distill a transferable procedure, keeping each attempt's
scene, instruction, and verdict distinct.""",
    memory="""Read prior working notes during startup, verify findings against the current
scene, and check the active attempt on handoff.""",
    retries="""Recover in place when safe. Before `reset` or an unsolved handoff, record
observations, actions, blocker, and one next variable to test while preserving
prior notes; after `reset`, inspect the fresh post-reset observation (`step=-1`)
and re-localize before acting.""",
    reporting=_REPORTING,
)


def system_prompt(
    *,
    role: PromptNode | None = "",
    runtime: PromptNode | None = "",
    initialization: PromptNode | None = "",
    perception: PromptNode | None = "",
    action: PromptNode | None = "",
    recovery: PromptNode | None = "",
    success: PromptNode | None = "",
    proposal: PromptNode | None = None,
) -> dict[str, str]:
    """Build the exploration system prompt with parameterized proposal YAML."""
    merged_success: str | None
    if success is None:
        merged_success = None
    else:
        frontmatter = proposal_frontmatter() if proposal is None else proposal
        merged_success = _paragraphs(success, frontmatter)
    return _WORKFLOW.system_prompt(
        role=role,
        runtime=runtime,
        initialization=initialization,
        perception=perception,
        action=action,
        recovery=recovery,
        success=merged_success,
    )
