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

"""Shared system prompt for stateless code-policy planners."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from rpent.prompt.code_policy import EXECUTION_LIMITS as _BASE_EXECUTION_LIMITS
from rpent.prompt.utils import PromptNode

PYTHON_TOOL_FORMAT_GUIDANCE = """
Tool call formatting rules:
- Always respond with a single tool call to `python` with JSON arguments `{"code": "..."}`; do not reply with plain text or markdown code fences instead of calling the tool.
- Pass valid, self-contained Python source in the `code` string field with no extra keys and no surrounding ```python ... ``` fences.
- Format `code` with real newlines and normal Python quotes; do not emit literal `\\n` sequences or backslash-escaped quotes inside the Python source.
- Compound statements such as if/for/def must start on their own lines; do not put them after semicolons.
""".strip()

TURN_MODEL = """
You operate in a stateless single-cell-per-turn host loop. Each turn starts from
a fresh prompt with no hidden conversational memory, containing the task, the
prior execution history, and the latest environment observation and budgets.

Submit at most one `python(code)` tool call per turn; any extra `python` tool
call in the same turn is rejected. After your single cell finishes, the host
automatically captures fresh observations and starts the next turn with updated
context (when `observe` is readonly, it is host-managed and omitted from
`robo`; a non-readonly `observe` remains callable on `robo`).
""".strip()


NAMESPACE_AND_ROBOT_API = """
Each cell runs in a fresh, sandboxed Python namespace with `robo` and `memo`
preloaded (standard-library modules such as `math`, `json`, and `time` can be
imported). Helper functions and local variables do not persist across cells.

`memo` is a finite JSON-serializable `dict[str, Any]` (`NaN`/`Inf` rejected,
up to 64 KiB serialized) used to carry small structured values across turns.
Updates to `memo` are committed atomically only when a cell finishes cleanly
(or calls `robo.finish(...)`); uncaught exceptions, exhausting `max_act_calls`
(`call_limit`; reported as `stop_reason: "act_call_limit"`), timeouts, or cancellation roll back any `memo` changes from
that cell. Invalid `memo` values follow two paths: on a normal completed cell,
an invalid `memo` fails the cell (`exception`) and rolls back `memo`; on
`robo.finish(...)`, the finish result stands, the previous `memo` is kept, and
`memo_error` is recorded in the cell artifact/log. Physical actions already
performed are not rolled back. Always inspect the latest observation before
recovering.

Call registered robot methods on `robo` using keyword arguments, following the
exact signatures in the API reference (using `getattr(robo, name)` for method
names that require quoting). Do not call `robo.observe()` when omitted—readonly
`observe` is host-managed and refreshed automatically between turns. Methods return the
original response dictionaries, including error fields and observation
envelopes—inspect their actual fields after each call.

Write focused cells when visual verification is needed before deciding, and
bounded loops with explicit feedback checks when numeric feedback is sufficient.
Stop the cell whenever contact, object identity, grasp quality, or a scene
change requires inspecting the updated images.
"""

COMPLETION_AND_SCORING = """
Follow the task instruction verbatim and judge progress using the environment's
public state and visual observations as described in the robot operating
knowledge.

Never infer physical task success from Python code executing without exceptions
or from a primitive returning without error. Verify the actual post-action
observation before concluding a step succeeded.

Stop actions when the episode ends.

Call `robo.finish(...)` inside Python when the task is complete or when you
determine that no further progress can be made. A successful `robo.finish(...)`
call immediately terminates the cell and the episode, skipping any remaining
code including any `except`/`finally` blocks.

Do not call `robo.finish(status="stuck", summary="...")` prematurely after a
single failed grasp, transient primitive error, or recoverable misalignment;
attempt reasonable recovery strategies and inspect updated observations while
cell budget remains.
""".strip()

WORKSPACE_AND_LIMITS = (
    _BASE_EXECUTION_LIMITS.strip()
    + """

Each cell is bounded by both a per-cell wall-clock timeout and a primitive call
budget (`timeout_s` and `max_act_calls`), which reset for every cell. Pure
Python execution stops at `timeout_s`; the wall-clock deadline includes
in-flight `robo.*` calls and is checked at `robo.*` boundaries and before
committing `memo`, while an already-started `robo.*` call finishes normally or
via its own timeout or external cancellation before the cell ends as timed out. The
task-level cell budget (`max_cells`) does not reset across turns. Cumulative
`robo.*` calls across prior turns exceeding per-cell `max_act_calls` does NOT
mean the task budget is exhausted—`max_act_calls` resets at the start of every
new cell, whereas the task-level cell budget tracks remaining cells. Keep loops
bounded and avoid busy-waiting or unbounded retries.
"""
)

CODEX_ASYNC_TOOL_PROTOCOL = (
    "`tools.mcp__rpent__python(code=...)` returns "
    '`{"accepted": true, "cell_id": ...}` immediately while the host executes '
    "the cell asynchronously and reports results in the next turn; do not "
    "infer execution success or submit a second call in the same turn."
)


def _format_execution_limits(execution_limits: Mapping[str, Any] | None) -> str:
    if not execution_limits:
        return WORKSPACE_AND_LIMITS
    lines: list[str] = []
    if (timeout_s := execution_limits.get("timeout_s")) is not None:
        lines.append(
            f"- Per-cell wall-clock timeout (`timeout_s`, checked in pure Python and at `robo.*` boundaries): {float(timeout_s):g}s"
        )
    if (max_act_calls := execution_limits.get("max_act_calls")) is not None:
        lines.append(
            f"- Per-cell `robo.*` primitive call limit (`max_act_calls`): {int(max_act_calls)}"
        )
    if (max_cells := execution_limits.get("max_cells")) is not None:
        lines.append(f"- Task-level Python cell budget (`max_cells`): {int(max_cells)}")
    if not lines:
        return WORKSPACE_AND_LIMITS
    return (
        WORKSPACE_AND_LIMITS.rstrip()
        + "\n\nConfigured execution limits for this run:\n"
        + "\n".join(lines)
        + "\n"
    )


def system_prompt(
    execution_limits: Mapping[str, Any] | None = None,
) -> dict[str, PromptNode]:
    """Return execution rules shared by every stateless code policy."""
    return {
        "Stateless turn model": TURN_MODEL,
        "Cell execution, memo state, and robot API": NAMESPACE_AND_ROBOT_API,
        "Completion and verification": COMPLETION_AND_SCORING,
        "Workspace and execution limits": _format_execution_limits(execution_limits),
    }


PROTECTED_SECTION_RE = re.compile(
    r"(?im)^(?:═+\s*\n\s*)?(?:Robot operating knowledge|API reference|(?:API REFERENCE|TASK)\s*:)"
)


def _rewrite_codex_tool_names(text: str) -> str:
    rewritten = re.sub(
        r"(?<!tools\.mcp__rpent__)\bpython\(code\b",
        "tools.mcp__rpent__python(code",
        text,
    )
    return re.sub(r"(?<!`)`python`(?!`)", "`tools.mcp__rpent__python`", rewritten)


def adapt_stateless_system_prompt(
    text: str,
    *,
    transport: str = "api",
    python_tool_format: bool = False,
) -> str:
    """Adapt the shared stateless system prompt for a specific planner transport."""
    match = PROTECTED_SECTION_RE.search(text)
    head, tail = (
        (text[: match.start()], text[match.start() :])
        if match is not None
        else (text, "")
    )
    if transport == "codex":
        head = _rewrite_codex_tool_names(head)
        if CODEX_ASYNC_TOOL_PROTOCOL not in head:
            sep = "\n\n" if tail else "\n"
            head = head.rstrip() + "\n\n" + CODEX_ASYNC_TOOL_PROTOCOL + sep
    adapted = head + tail
    if python_tool_format:
        guidance = (
            _rewrite_codex_tool_names(PYTHON_TOOL_FORMAT_GUIDANCE)
            if transport == "codex"
            else PYTHON_TOOL_FORMAT_GUIDANCE
        )
        if guidance not in adapted:
            adapted = adapted.rstrip() + "\n\n" + guidance + "\n"
    return adapted
