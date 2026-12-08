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

from rpent.prompt.workflow import Workflow, user_prompt

__all__ = ["system_prompt", "user_prompt"]

system_prompt = Workflow(
    objective="""Solve the task and distill a transferable procedure, keeping each attempt's
scene, instruction, and verdict distinct.""",
    memory="""Read prior working notes during startup, verify findings against the current
scene, and check the active attempt on handoff.""",
    retries="""Recover in place when safe. Before `reset` or an unsolved handoff, record
observations, actions, blocker, and one next variable to test while preserving
prior notes; after `reset`, inspect the fresh post-reset observation (`step=-1`)
and re-localize before acting.""",
    reporting="""On native success, write the solved audit JSON for the winning attempt
alongside the recipe, ground the winning procedure in that attempt's executed
actions, keep failed-attempt lessons separate, write proposals only to
designated inbox paths, and leave published memory intact. On an unsolved exit,
record evidence, blocker, and next hypothesis.

Begin each proposed task-family or global memory Markdown file with parseable
YAML frontmatter (quote strings with YAML punctuation; use `single-shot` for
one solved cell):

Task-family proposal:

---
scope: task-family
suite: <suite>
regime: <regime>
task_id: <task identifier>
task_language: "<verbatim task instruction>"
evidence:
  cells: ["<cell identifier>"]
  # Include under evidence when recorded:
  # attempts: <attempt count>
  # solved_seeds: [<seed>]
  # failed_seeds: [<seed>]
confidence: single-shot
---

Global proposal:

---
scope: global
kind: <primitive|perception|strategy|failure|infra>
title: "<lesson title>"
applies_when: "<conditions for applying the lesson>"
evidence:
  cells: ["<cell identifier>"]
  # Include under evidence when recorded:
  # attempts: <attempt count>
  # solved_seeds: [<seed>]
  # failed_seeds: [<seed>]
confidence: single-shot
---

Use the environment's naming conventions for optional id and related fields.""",
).system_prompt
