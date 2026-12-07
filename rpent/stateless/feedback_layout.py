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

"""Lossless history-first presentation of full_feedback model inputs.

Archives retain their original context dictionaries. Only the model-facing text
changes: immutable cell/receipt events precede the changing current snapshot so
adjacent turns share a stable prompt prefix.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    HISTORY_FIRST_INPUT_GUIDANCE,
    LEGACY_HISTORY_INPUT_GUIDANCE,
    SUPPORTED_FULL_FEEDBACK_LAYOUTS,
)

__all__ = [
    "FULL_FEEDBACK_LAYOUT",
    "SUPPORTED_FULL_FEEDBACK_LAYOUTS",
    "project_export_row",
    "render_full_feedback",
    "restore_full_feedback",
]

_HEADER = (
    "FULL_FEEDBACK "
    + FULL_FEEDBACK_LAYOUT
    + "\nPrior cells and their complete ACT receipts, in execution order:\n"
)
_CURRENT = "CURRENT_CONTEXT (latest state, map, limits and budget):\n"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _ranges(cells: list[Any], acts: list[Any]) -> list[list[int]] | None:
    offset = 0
    ranges: list[list[int]] = []
    for cell in cells:
        if not isinstance(cell, dict):
            return None
        bounds = cell.get("act_range")
        if bounds is None:
            count = cell.get("tool_call_count", cell.get("primitive_call_count"))
            if type(count) is not int or count < 0:
                return None
            bounds = [offset, offset + count]
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or any(type(x) is not int for x in bounds)
            or bounds[0] != offset
            or not offset <= bounds[1] <= len(acts)
        ):
            return None
        ranges.append([bounds[0], bounds[1]])
        offset = bounds[1]
    return ranges if offset == len(acts) else None


def render_full_feedback(context: Any) -> str | None:
    """Return history-first presentation text, or None for non-full-feedback contexts.

    Every source field is retained, including duplicate legacy feedback fields.
    Old archives without reliable cell-to-ACT ranges use a lossless split block;
    do not guess ownership, discard receipts, or exclude such rows.
    """
    if not isinstance(context, Mapping) or not isinstance(
        context.get("state"), Mapping
    ):
        return None
    cells = context.get("session_history")
    acts = context["state"].get("step_feedback")
    if not isinstance(cells, list) or not isinstance(acts, list):
        return None

    current = deepcopy(dict(context))
    current["state"] = deepcopy(dict(context["state"]))
    del current["session_history"]
    del current["state"]["step_feedback"]

    ranges = _ranges(cells, acts)
    if ranges is None:
        events: list[dict[str, Any]] = [
            {"legacy_history": {"session_history": cells, "step_feedback": acts}}
        ]
    else:
        events = [
            {"cell": cell, "act_feedback": acts[start:end]}
            for cell, (start, end) in zip(cells, ranges)
        ]
    return (
        _HEADER + "".join(_dump(e) + "\n" for e in events) + _CURRENT + _dump(current)
    )


def restore_full_feedback(text: str) -> dict[str, Any]:
    """Inverse of :func:`render_full_feedback` for audits and export migration."""
    if not isinstance(text, str) or not text.startswith(_HEADER):
        raise ValueError("Unknown full_feedback text layout")
    body = text[len(_HEADER) :]
    if _CURRENT not in body:
        raise ValueError("Unknown full_feedback text layout")
    history, current = body.split(_CURRENT, 1)
    # split on "\n" only: ensure_ascii=False keeps U+2028/U+2029/U+0085 raw inside JSON
    # strings, and str.splitlines() would cut those strings apart.
    events = [json.loads(line) for line in history.split("\n") if line]
    result = json.loads(current)
    if len(events) == 1 and "legacy_history" in events[0]:
        legacy = events[0]["legacy_history"]
        cells, acts = legacy["session_history"], legacy["step_feedback"]
    else:
        cells = [event["cell"] for event in events]
        acts = [act for event in events for act in event["act_feedback"]]
    result["session_history"] = cells
    result["state"]["step_feedback"] = acts
    return result


def project_export_row(row: Any) -> Any:
    """Upgrade an audited full_feedback export row without altering labels or images.

    Non-``full_feedback`` rows, non-Python rows, and rows without a valid
    ``input.context`` are returned unchanged so legacy exports remain unaffected.
    """
    if not isinstance(row, Mapping):
        return row
    if row.get("history_mode") not in (None, "full_feedback"):
        return row
    inputs = row.get("input")
    context = inputs.get("context") if isinstance(inputs, Mapping) else None
    rendered = render_full_feedback(context)
    if rendered is None:
        return row

    result = deepcopy(dict(row))
    message_sets: list[list[dict[str, Any]]] = []
    if "messages" in result:
        message_sets.append(result["messages"])
    if "request" in result:
        message_sets.append(result["request"]["messages"])
    if not message_sets:
        raise ValueError("Full_feedback row has no model messages")

    for messages in message_sets:
        for message in messages:
            if (
                message.get("role") == "system"
                and isinstance(message.get("content"), str)
                and FULL_FEEDBACK_LAYOUT not in message["content"]
            ):
                message["content"] = message["content"].replace(
                    LEGACY_HISTORY_INPUT_GUIDANCE,
                    HISTORY_FIRST_INPUT_GUIDANCE,
                )
        users = [msg for msg in messages if msg.get("role") == "user"]
        if len(users) != 1:
            raise ValueError("Python full_feedback exports need one audited user input")
        content = users[0].get("content")
        if (
            not isinstance(content, list)
            or not content
            or content[0].get("type") != "text"
        ):
            raise ValueError("Expected audited context as first user text block")
        content[0]["text"] = rendered

    audit = result.setdefault("audit", {})
    if isinstance(audit, dict):
        audit["full_feedback_layout"] = FULL_FEEDBACK_LAYOUT
    return result
