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

"""Shared code-policy instructions and live tool API rendering."""

from __future__ import annotations

import json
import keyword
from collections.abc import Iterable, Mapping
from typing import Any

from rpent.prompt.utils import PromptNode
from rpent.tools.base import Tool
from rpent.utils.templates import substitute

SANDBOX_CONSTRAINTS = """
Sandboxed Python environment: `robo` and `memo` are preloaded. Standard-library
modules available for import include `math`, `json`, `re`,
`collections`, `itertools`, `time`, `random`, `functools`, `datetime`, `copy`,
`bisect`, and `pathlib` (pure path manipulation only; no filesystem I/O).
Standard Python constructs—helper functions, lambdas, classes, sets,
comprehensions, f-strings, and `try/except/finally`—are supported (`del` is
unsupported; use `dict.pop(...)` or slicing instead).

Isolated capabilities: host filesystem access, host environment variables,
network access, and external packages such as NumPy are unavailable. Keep `memo`
values finite JSON (`NaN`/`Inf` are rejected; up to 64 KiB serialized). Each
cell enforces a 64 KiB source limit, a per-cell wall-clock timeout (pure Python
stops at the limit; the wall-clock deadline includes in-flight `robo.*` calls
and is checked at `robo.*` boundaries and before committing `memo`, while an
already-started `robo.*` call finishes normally or via its own timeout or
external cancellation before the cell ends as timed out), cumulative
`time.sleep` cap of `min(cell timeout, 10 s)`,
memory limit, recursion-depth cap, and per-stream `stdout`/`stderr` cap of 24 KiB
each (excess is marked `\\n[output truncated]`). Exhausting the per-cell robot
call budget terminates the cell immediately.
""".strip()

CONTROL = """
Use `python(code)` to run each cell in a fresh, sandboxed Python namespace
with `robo` and `memo` preloaded (standard-library modules such as `math`,
`json`, and `time` can be imported). Call the registered tools on `robo`
with keyword arguments, using the syntax shown in the API reference (which uses
`getattr` for names that need quoting). Functions and local variables do not
persist across cells.

Store small structured values you want to carry across cells in `memo`, a
preloaded finite JSON-serializable `dict[str, Any]` (up to 64 KiB serialized).
Updates to `memo` are committed atomically only when a cell finishes cleanly
(or calls `robo.finish(...)`); uncaught exceptions, exhausting the per-cell
robot call budget (`call_limit`), timeouts, or cancellation fail the cell and
roll back any `memo` changes from that cell. Invalid `memo` values follow two
paths: on a normal completed cell, an invalid `memo` fails the cell
(`exception`) and rolls back `memo`; on `robo.finish(...)`, the finish result
stands, the previous `memo` is kept, and `memo_error` is recorded in the cell
artifact/log.

Calls return the original dictionaries, including error fields and observation
envelopes. A state-changing result may contain both the observation and the action
result (for example under `log.result`); inspect its actual fields. Use `print(...)`
to include values in the feedback; bare expressions produce no output. Feedback
contains `stdout`, `stderr`, any exception, `memo`, and `last_tool_result`. The
latest returned tool images are attached when images are enabled. A later
state-changing call replaces earlier images. A completed call is not proof of
physical success.

Write short cells when you need to look before deciding, and bounded loops when
you can decide from numeric feedback. Check results after each action. Stop the
cell whenever contact, target identity or a scene change requires visual judgment;
inspect the images before continuing. Start by reading the current observation
with `robo.view_env_state(step=-1)` if registered. Recorded reads do not capture a
new scene: use the environment's observation tools to refresh when required.
"""

SCORING = """
Follow the task instruction from the environment or operator verbatim. Use only
the environment's public success flags, final-scene judgment or operator verdict,
as specified in the operating knowledge. Primitive success is not task success.
Stop actions when the episode ends. Call `robo.finish(...)` when complete or unable
to make progress; a successful `robo.finish(...)` call immediately ends the cell
and the task, skipping any remaining code including any `except`/`finally`
blocks. When registered, call `request_scene_reset` and
`request_operator_verdict` as separate top-level tools, not methods on `robo`,
because they wait for the operator. Confirm the scene before motion and obtain the
required verdict before finish. Never infer operator approval from code execution
succeeding.
"""

EXECUTION_LIMITS = (
    SANDBOX_CONSTRAINTS
    + """

Uncaught exceptions, exhausting the per-cell robot call budget (`call_limit`),
timeouts, or cancellation roll back any `memo` updates from that cell, while
physical actions already performed are not rolled back.
Inspect the current state before recovering; never automatically replay an
interrupted cell.
"""
)


def system_prompt() -> dict[str, PromptNode]:
    """Return execution rules shared by every code policy."""
    return {
        "How you control the robot": CONTROL,
        "How the episode is scored": SCORING,
        "Workspace and execution limits": EXECUTION_LIMITS,
    }


def code_policy_api_reference(
    tools: Iterable[Tool],
    *,
    variables: Mapping[str, Any] | None = None,
) -> str:
    """Describe the registered robot methods available to Python cells."""
    entries = []
    for declaration in tools:
        name = declaration.name
        if name.isascii() and name.isidentifier() and not keyword.iskeyword(name):
            method = f"robo.{name}"
        else:
            method = f"getattr(robo, {name!r})"
        entries.append(
            f"### {method}(**arguments)\n"
            f"{substitute(declaration.description, variables)}\n"
            + json.dumps(
                substitute(declaration.input_schema, variables), ensure_ascii=False
            )
        )
    return "\n\n".join(entries)
