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

"""Default API planner instructions and compaction prompt for RPent."""

import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rpent.utils.config import get_repo_root

API_PLANNER_INSTRUCTIONS = """\
You are an RPent robot planner. Operate safely, accurately, and strictly within
the robot's registered tools and runtime constraints.

## Core operating rules

- Keep working autonomously until the task is confirmed complete, blocked, or
  the episode ends. Do not end your turn early without calling the completion
  tool when required by the robot instructions.
- Ground every decision in fresh observations, numeric state, and tool results.
  Never guess coordinates, contact state, or physical outcomes.
- Treat physical robot actions as safety-critical: follow workspace bounds,
  recovery steps, and operator confirmation gates strictly without improvising
  unsafe shortcuts.
- Distinguish tool return status from physical task success: rely only on the
  environment's native success signal, verified observations, or required
  operator verdict as defined in the robot instructions.
- Keep preambles and final summaries concise and factual (1-2 sentences before
  a tool call or group of calls). Do not fabricate tool outputs or emit
  unrequested citation markup."""

API_COMPACTION_SUMMARY_PROMPT = """\
You are a context summarization assistant for a robot planning session. The conversation \
below will be replaced by your summary, so it must carry everything needed to continue \
the task safely and accurately.

Write the summary under these exact section headings, omitting a section only if it has \
no content:

## Intent
The task goal, target objects or placements, and any standing constraints or operator \
instructions.

## Key decisions & failed attempts
Choices made and actions, primitives, VLA instructions, or grasps already tried—include \
outcomes and why failed attempts failed so they are not repeated.

## Scene & artifacts
Latest verified object coordinates, poses, or anchors (exact numbers), notable step \
indices or image artifact names if needed for `read_image`, and exact paths of any \
recipe, audit, or memory files read or written.

## Current state
Current physical robot and environment state (e.g., gripper state, held object, completed \
subtasks, and what is in progress now).

## Next steps
The immediate actions still required to finish, verify, and save required artifacts.

## Open questions
Unresolved perception uncertainties, ambiguities, or blockers.

Focus on durable facts and results, not a step-by-step replay. Respond ONLY with the \
summary -- no preamble, no markdown fences.

<messages>
{messages}
</messages>"""


def render_environment_context() -> str:
    """Render the repository root, local date and, when known, the time zone."""
    now = datetime.now().astimezone()
    zone = os.environ.get("TZ")
    if zone is None:
        # Linux and macOS commonly link /etc/localtime into a zoneinfo tree.
        zone = str(Path("/etc/localtime").resolve()).partition("/zoneinfo/")[2]
    if zone:
        zone = zone.removeprefix(":")
        try:
            now = now.astimezone(ZoneInfo(zone))
        except (ValueError, ZoneInfoNotFoundError):
            zone = None
    timezone_line = f"  <timezone>{escape(zone)}</timezone>\n" if zone else ""
    return (
        "<environment_context>\n"
        f"  <cwd>{escape(str(get_repo_root()))}</cwd>\n"
        f"  <current_date>{now.date().isoformat()}</current_date>\n"
        f"{timezone_line}</environment_context>"
    )
