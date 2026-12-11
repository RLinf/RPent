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

"""Single-copy history projection and history-first text rendering."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from rpent.planner.stateless.contracts import StatelessLimits
from rpent.prompt.stateless_code import FULL_FEEDBACK_LAYOUT as FULL_FEEDBACK_LAYOUT

HISTORY_INPUT_POLICY = "single_copy_cells_and_acts.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"

BUDGET_SCOPE_NOTE = (
    "ACT-call and execution-time limits reset for every cell; task cells do not "
    "reset. Continue while task budget remains and native success is false."
)

_BULKY_RESULT_KEYS = frozenset({"images", "image"})
_HEADER = (
    "FULL_FEEDBACK "
    + FULL_FEEDBACK_LAYOUT
    + "\nPrior cells and their complete ACT receipts, in execution order:\n"
)
_CURRENT = "CURRENT_CONTEXT (latest state, limits and budget):\n"


def _strip_bulky_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_bulky_fields(item)
            for key, item in value.items()
            if key not in _BULKY_RESULT_KEYS
        }
    if isinstance(value, list):
        return [_strip_bulky_fields(item) for item in value]
    return deepcopy(value)


def _project_call_result(call: Mapping[str, Any]) -> dict[str, Any]:
    """Project one raw ``robo.*`` call record into a ``step_feedback`` entry.

    If the tool returned ``{"result", "state"}``, keep only ``result`` (dropping
    the repeated environment snapshot) and recursively strip bulky fields.
    Otherwise keep the payload stripped of bulky image/snapshot fields.
    """
    tool_name = call.get("tool")
    arguments = call.get("arguments")
    act: dict[str, Any] = {"primitive": tool_name}
    if isinstance(arguments, Mapping):
        for key, value in arguments.items():
            if key != "primitive":
                act[key] = deepcopy(value)

    if "result" in call:
        raw = call["result"]
        if isinstance(raw, Mapping) and "result" in raw and "state" in raw:
            projected_result = _strip_bulky_fields(raw["result"])
        elif isinstance(raw, Mapping):
            projected_result = _strip_bulky_fields(raw)
        else:
            projected_result = deepcopy(raw)
        if (
            "error" in call
            and isinstance(projected_result, dict)
            and "error" not in projected_result
        ):
            projected_result["error"] = call["error"]
    elif "error" in call:
        projected_result = {"error": call["error"]}
    else:
        projected_result = {}

    return {"act": act, "result": projected_result}


def build_turn_context(
    *,
    state: Mapping[str, Any],
    limits: StatelessLimits,
    namespace_epoch: int,
    cell_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble the single-copy per-turn context and receipt ranges in one pass."""
    state_copy = deepcopy(dict(state))
    step_feedback: list[dict[str, Any]] = []
    session_history: list[dict[str, Any]] = []

    for record in cell_records:
        raw_count = record.get("primitive_call_count", 0)
        if type(raw_count) is not int or raw_count < 0:
            raise ValueError("invalid history primitive call count")
        start = len(step_feedback)
        for call in record.get("calls") or ():
            step_feedback.append(_project_call_result(call))
        end = len(step_feedback)
        if end - start != raw_count:
            raise ValueError(
                "cell history does not cover exactly the prior ACT receipts"
            )
        session_history.append(
            {
                "cell_id": record["cell_id"],
                "cell": record["cell"],
                "planner_turn": record["planner_turn"],
                "code": record["code"],
                "exception": deepcopy(record.get("exception")),
                "interrupted": bool(record.get("interrupted", False)),
                "timed_out": bool(record.get("timed_out", False)),
                "namespace_reset": bool(record.get("namespace_reset", False)),
                "stop_reason": record.get("stop_reason", "cell_complete"),
                "primitive_call_count": raw_count,
                "elapsed_s": round(float(record.get("elapsed_s", 0.0)), 4),
                "act_range": [start, end],
            }
        )

    state_copy["step_feedback"] = step_feedback
    cells_executed = len(cell_records)
    return {
        "history_policy": HISTORY_INPUT_POLICY,
        "feedback_policy": FEEDBACK_POLICY,
        "limits": limits.to_dict(),
        "namespace_epoch": namespace_epoch,
        "session_history": session_history,
        "budget": {
            "task_cells_limit": limits.max_cells,
            "task_cells_executed": cells_executed,
            "task_cells_remaining": max(0, limits.max_cells - cells_executed),
            "act_calls_per_cell_limit": limits.max_act_calls,
            "execution_seconds_per_cell": float(limits.timeout_s),
            "scope": BUDGET_SCOPE_NOTE,
        },
        "state": state_copy,
    }


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def render_full_feedback(context: Mapping[str, Any]) -> str:
    """Render a projected turn context in ``full_feedback.history_first.v1`` text."""
    state = context.get("state") if isinstance(context, Mapping) else None
    cells = context.get("session_history") if isinstance(context, Mapping) else None
    acts = state.get("step_feedback") if isinstance(state, Mapping) else None
    if (
        not isinstance(state, Mapping)
        or not isinstance(cells, list)
        or not isinstance(acts, list)
    ):
        raise ValueError(f"context is incompatible with {FULL_FEEDBACK_LAYOUT}")

    offset = 0
    events: list[dict[str, Any]] = []
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise ValueError("invalid session_history cell entry")
        bounds = cell.get("act_range")
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or any(type(x) is not int for x in bounds)
            or bounds[0] != offset
            or not offset <= bounds[1] <= len(acts)
        ):
            raise ValueError(
                "cell history does not cover exactly the prior ACT receipts"
            )
        start, end = bounds
        events.append({"cell": cell, "act_feedback": acts[start:end]})
        offset = end
    if offset != len(acts):
        raise ValueError("cell history does not cover exactly the prior ACT receipts")

    current_state = {
        key: value for key, value in state.items() if key != "step_feedback"
    }
    current = {key: value for key, value in context.items() if key != "session_history"}
    current["state"] = current_state
    return (
        _HEADER + "".join(_dump(e) + "\n" for e in events) + _CURRENT + _dump(current)
    )
