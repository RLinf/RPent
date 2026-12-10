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

"""Robot-agnostic system prompt sections and API rendering for stateless code policy."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from rpent.prompt.utils import PromptNode
from rpent.tools.base import Tool
from rpent.utils import logging as run_logging
from rpent.utils.templates import substitute


def _resolve_template(value: object) -> object:
    if run_logging._output_dir is None:
        return value
    return substitute(value)


FULL_FEEDBACK_LAYOUT = "full_feedback.history_first.v1"

STATELESS_SUBMISSION_PROTOCOL = """
Use the registered `python(code=...)` tool to submit exactly ONE complete Python
cell per decision for a persistent task-local session. Output only this tool call,
without surrounding prose or Markdown fences. The complete validated tool call is
the end-of-code marker; no DONE sentinel is used.

The tool acknowledges `accepted=true` and `cell_id` only; it does NOT execute code.
After acknowledgement the host ends model generation, executes the accepted cell,
and supplies execution results and current images in the NEXT decision. Do not
submit a second cell or infer success from acceptance. You may repair a syntax or
validation error before acceptance. Never resubmit an accepted cell.

Within the cell, `robo` methods execute synchronously and return real structured
results for subsequent statements and conditionals. `stdout` and `stderr` are
audit-only local logs and are NEVER included in model feedback. Do not use
`print(...)` to report observations or analysis to the next decision; the host
supplies structured receipts, exceptions, and current state instead.

Variables, imports, and functions persist between cells and ordinary Python
exceptions. No context or previous_cell is injected. No variables survive a
task reset or an interrupted worker. Do not rediscover tools or use shell,
network, or hidden simulator services.
"""

STATELESS_RUNTIME_RULES = """
`robo` exposes only the methods listed in the API reference. Call them with
keyword arguments. Check returned status fields and actual evidence after each
action; ordinary failures return structured dictionaries rather than raising
exceptions. A completed motion does not prove grasping, possession, or task
completion, and errors can follow partial motion.

No derived image output is supported. End the cell whenever you need to inspect
fresh camera images before deciding; use bounded loops for numeric feedback
within the per-cell allowance.
"""

STATELESS_PERSISTENCE_AND_BUDGET = """
Do not voluntarily give up while task budget remains. Continue with another cell
until native task success is true or the host explicitly reports an exhausted
budget or terminal state. Ordinary execution failures, localization failures,
failed grasps, or several unsuccessful attempts are feedback for recovery, not
reasons to call `finish(status="stuck")`. Inspect achieved pose, finger/contact
feedback, and current images; change viewpoint, approach, orientation, waypoint,
or grasp strategy instead of blindly repeating a failed motion. Do not claim
success without the native verdict.

`budget.task_cells_remaining` is the authoritative remaining cell count for this
task. `max_cells` is the TOTAL TASK cell budget. `max_act_calls` and `timeout_s`
are PER-CELL execution limits and reset in the next cell. Total
`actions_executed` can exceed `max_act_calls` without exhausting the task. When
this cell's allowance is nearly used, end the cell normally and continue in the
next decision. Do not interpret cumulative action counts near `max_act_calls` or
a small fraction of cells as the end of the task.

Use `finish(status="success")` when native success is confirmed. Reserve
`finish(status="stuck")` for an explicitly exhausted task budget or host terminal
state; the host normally stops such tasks automatically. Do not call it early.

Timeout or worker failure stops and drains the active action, discards variables,
and allows a fresh cell only after recovery. Completed physical actions are never
rolled back or automatically replayed. Inspect current state before recovery. A
terminal finish or native episode completion immediately stops the cell and blocks
later calls, even inside `try ... except Exception`.
"""

STATELESS_HISTORY_GUIDANCE = """
Full-feedback history is stored once: `session_history` contains prior Python
source and cell outcomes; `state.step_feedback` contains all prior action attempts
and full receipts. Each cell's `act_range=[start,end]` selects its zero-based,
end-exclusive slice in `step_feedback`. The final entry is the latest cell. There
is no additional `cell_feedback` or `last_tool_result` copy. Raw execution
archives retain their original complete structure.

The model-facing `full_feedback.history_first.v1` text groups each prior cell and
its action receipts before `CURRENT_CONTEXT`, followed by only the current camera
images; no old images or unreported model reasoning are retained.
"""

PYTHON_TOOL_FORMAT_GUIDANCE = (
    "\nPYTHON TOOL FORMAT: Use the native function-call format in the tool template. "
    "The code parameter is raw Python source, with REAL line breaks and normal "
    "indentation. Do not write literal backslash-n or backslash-escaped quotes "
    "inside that parameter. Compound statements such as if/for/def must start "
    "on their own lines; do not put them after semicolons. Keep each cell short "
    "and inspect its actual receipts before continuing."
)


def system_prompt() -> dict[str, PromptNode]:
    """Return robot-agnostic system prompt sections for stateless code policy."""
    return {
        "Submission and Python session protocol": STATELESS_SUBMISSION_PROTOCOL,
        "Runtime rules": STATELESS_RUNTIME_RULES,
        "Persistence and task budget": STATELESS_PERSISTENCE_AND_BUDGET,
        "History format": STATELESS_HISTORY_GUIDANCE,
    }


def stateless_code_api_reference(robot_tools: Iterable[Tool]) -> str:
    """Render registered ``robo.*`` schemas for Python cells."""
    entries: list[str] = []
    for declaration in robot_tools:
        entries.append(
            f"### robo.{declaration.name}(**arguments)\n"
            f"{declaration.description}\n"
            + json.dumps(
                _resolve_template(declaration.input_schema), ensure_ascii=False
            )
        )
    return "\n\n".join(entries)


_SUBMISSION_ANCHORS = (
    (
        "Use the registered python(code=...) tool to submit",
        "Use the registered tools.mcp__rpent__python(code=...) tool to submit",
    ),
    (
        "Use the registered `python(code=...)` tool to submit",
        "Use the registered `tools.mcp__rpent__python(code=...)` tool to submit",
    ),
)
_PROTECTED_TAIL_RE = re.compile(r"\n(?:TASK:|API REFERENCE:|EXECUTION LIMITS:)")


def adapt_stateless_system_prompt(
    text: str,
    *,
    transport: str = "api",
    python_tool_format: bool = False,
) -> str:
    """Apply transport formatting and optional ``PYTHON TOOL FORMAT:`` guidance."""
    if transport == "codex":
        match = _PROTECTED_TAIL_RE.search(text)
        head, tail = (
            (text, "")
            if match is None
            else (text[: match.start()], text[match.start() :])
        )
        if not any(dst in head for _, dst in _SUBMISSION_ANCHORS):
            for src, dst in _SUBMISSION_ANCHORS:
                if src in head:
                    head = head.replace(src, dst, 1)
                    break
        return head + tail
    if not python_tool_format or "PYTHON TOOL FORMAT:" in text:
        return text
    if "\nEXECUTION LIMITS: " in text:
        return text.rstrip() + PYTHON_TOOL_FORMAT_GUIDANCE
    return text.rstrip() + "\n" + PYTHON_TOOL_FORMAT_GUIDANCE
