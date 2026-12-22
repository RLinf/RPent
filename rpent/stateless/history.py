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

"""Single-copy history projection (``single_copy_cells_and_acts.v1``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from rpent.prompt.stateless_code import (
    HISTORY_FIRST_INPUT_GUIDANCE as HISTORY_FIRST_INPUT_GUIDANCE,
)
from rpent.prompt.stateless_code import (
    LEGACY_HISTORY_INPUT_GUIDANCE as LEGACY_HISTORY_INPUT_GUIDANCE,
)
from rpent.stateless.contracts import StatelessLimits
from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT, render_full_feedback
from rpent.stateless.map_input import MAP_INPUT_POLICY, project_state_map

HISTORY_INPUT_POLICY = "single_copy_cells_and_acts.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"

HISTORY_INPUT_GUIDANCE = LEGACY_HISTORY_INPUT_GUIDANCE

BUDGET_SCOPE_NOTE = (
    "ACT-call and execution-time limits reset for every cell; task cells do not "
    "reset. Follow the task completion criteria within the remaining budget."
)

_BULKY_RESULT_KEYS = frozenset(
    {
        "images",
        "image",
        "_image_bytes",
        "_image_wrist_bytes",
        "robot",
        "observation_refs",
        "semantic_map",
        "semantic_refresh_s",
    }
)

_CELL_HISTORY_STRIPPED_KEYS = frozenset(
    {"last_tool_result", "stdout", "stderr", "calls", "state"}
)


def _strip_bulky_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        if len(value) == 1 and "__ndarray__" in value:
            spec = value["__ndarray__"]
            if isinstance(spec, Mapping):
                return {
                    "__ndarray__": {
                        "dtype": spec.get("dtype"),
                        "shape": spec.get("shape"),
                    }
                }
        return {
            key: _strip_bulky_fields(item)
            for key, item in value.items()
            if key not in _BULKY_RESULT_KEYS
        }
    if isinstance(value, list):
        return [_strip_bulky_fields(item) for item in value]
    return deepcopy(value)


def project_call_result(call: Mapping[str, Any]) -> dict[str, Any]:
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


def project_step_feedback(
    cell_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten all prior cell ``robo.*`` calls into a single deduplicated list."""
    feedback: list[dict[str, Any]] = []
    for record in cell_records:
        calls = record.get("calls") or ()
        for call in calls:
            feedback.append(project_call_result(call))
    return feedback


def project_history(context: Mapping[str, Any]) -> dict[str, Any]:
    """Deduplicate full-feedback presentation without mutating raw evidence.

    Guarantees:
    - Each cell's Python source appears once in ``session_history``.
    - Each primitive call's receipt appears once in ``state.step_feedback``.
    - Every cell entry carries a 0-based, end-exclusive ``act_range = [s, e]``
      whose total coverage matches ``len(state.step_feedback)``.
    - ``stdout``, ``stderr``, ``last_tool_result``, and ``cell_feedback`` are
      excluded from model input.
    """
    result = deepcopy(dict(context))
    policy = result.get("history_policy")
    if policy is not None:
        if policy != HISTORY_INPUT_POLICY:
            raise ValueError(f"unknown history input policy: {policy!r}")
        return result

    cells = result.get("session_history")
    state = result.get("state")
    acts = state.get("step_feedback") if isinstance(state, dict) else None
    if not isinstance(cells, list) or not isinstance(acts, list):
        return result

    offset = 0
    counted = all("primitive_call_count" in cell for cell in cells)
    for cell in cells:
        count = cell.get("tool_call_count", cell.get("primitive_call_count", 0))
        if type(count) is not int or count < 0:
            raise ValueError("invalid history primitive call count")
        if counted:
            cell["act_range"] = [offset, offset + count]
        offset += count
        for forbidden in _CELL_HISTORY_STRIPPED_KEYS:
            cell.pop(forbidden, None)

    if counted and offset != len(acts):
        raise ValueError("cell history does not cover exactly the prior ACT receipts")

    result.pop("cell_feedback", None)
    result["history_policy"] = HISTORY_INPUT_POLICY
    return result


def estimate_prompt_tokens(
    system_prompt: str,
    user_text: str,
    *,
    image_count: int = 0,
) -> int:
    """Conservatively estimate total prompt tokens including dense JSON and images.

    Dense JSON payloads with coordinates and IDs tokenize near ~2 UTF-8 bytes per
    token on Qwen BPE, whereas prose system prompts tokenize near ~3+ bytes per
    token. Adding a per-image and tool/template allowance prevents underestimating
    server-side context length.
    """
    sys_bytes = len(system_prompt.encode("utf-8")) if system_prompt else 0
    user_bytes = len(user_text.encode("utf-8")) if user_text else 0
    return (sys_bytes // 3) + (user_bytes // 2) + max(0, image_count) * 512 + 512


def summarize_compacted_cells(
    omitted_records: Sequence[Mapping[str, Any]],
    *,
    include_recent_entries: bool = True,
    max_recent_entries: int = 6,
) -> dict[str, Any]:
    """Build a compact summary of omitted older cell records."""
    if not omitted_records:
        return {}
    first_cell = omitted_records[0].get("cell")
    last_cell = omitted_records[-1].get("cell")
    total_acts = sum(int(rec.get("primitive_call_count", 0)) for rec in omitted_records)
    total_alerts = sum(len(rec.get("observer_alerts") or ()) for rec in omitted_records)
    summary: dict[str, Any] = {
        "omitted_cells": len(omitted_records),
        "omitted_cell_range": [first_cell, last_cell],
        "omitted_act_calls": total_acts,
        "omitted_observer_alerts": total_alerts,
    }
    if include_recent_entries:
        recent_entries: list[dict[str, Any]] = []
        for rec in omitted_records[-max_recent_entries:]:
            acts = [
                str(call.get("tool") or "")
                for call in (rec.get("calls") or ())
                if isinstance(call, Mapping)
            ]
            item: dict[str, Any] = {
                "cell": rec.get("cell"),
                "acts": acts,
                "stop_reason": rec.get("stop_reason", "cell_complete"),
            }
            exc = rec.get("exception")
            if isinstance(exc, Mapping) and exc.get("type"):
                item["exception"] = str(exc["type"])
            alerts = rec.get("observer_alerts")
            if alerts:
                item["alerts"] = [
                    str(a.get("summary") or "")[:80]
                    for a in alerts
                    if isinstance(a, Mapping)
                ]
            recent_entries.append(item)
        summary["recent_omitted"] = recent_entries
    return summary


def build_turn_context(
    *,
    state: Mapping[str, Any],
    limits: StatelessLimits,
    namespace_epoch: int,
    cell_records: Sequence[Mapping[str, Any]],
    observer_alerts: Sequence[Mapping[str, Any]] | None = None,
    total_cells_executed: int | None = None,
    compacted_history: Mapping[str, Any] | None = None,
    prior_attempts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and project the per-turn JSON context sent in the user message."""
    state_copy = project_state_map(state)
    state_copy["step_feedback"] = project_step_feedback(cell_records)

    cells_executed = (
        len(cell_records) if total_cells_executed is None else total_cells_executed
    )
    session_history: list[dict[str, Any]] = []
    for record in cell_records:
        entry: dict[str, Any] = {
            "cell_id": record["cell_id"],
            "cell": record["cell"],
            "planner_turn": record["planner_turn"],
            "code": record["code"],
            "exception": deepcopy(record.get("exception")),
            "interrupted": bool(record.get("interrupted", False)),
            "timed_out": bool(record.get("timed_out", False)),
            "namespace_reset": bool(record.get("namespace_reset", False)),
            "stop_reason": record.get("stop_reason", "cell_complete"),
            "primitive_call_count": int(record.get("primitive_call_count", 0)),
            "elapsed_s": round(float(record.get("elapsed_s", 0.0)), 4),
        }
        if record.get("observer_alerts"):
            entry["observer_alerts"] = deepcopy(list(record["observer_alerts"]))
        session_history.append(entry)

    context: dict[str, Any] = {
        "state": state_copy,
        "limits": limits.to_dict(),
        "namespace_epoch": namespace_epoch,
        "feedback_policy": FEEDBACK_POLICY,
        "map_policy": MAP_INPUT_POLICY,
        "budget": {
            "task_cells_limit": limits.max_cells,
            "task_cells_executed": cells_executed,
            "task_cells_remaining": max(0, limits.max_cells - cells_executed),
            "act_calls_per_cell_limit": limits.max_act_calls,
            "execution_seconds_per_cell": float(limits.timeout_s),
            "scope": BUDGET_SCOPE_NOTE,
        },
        "session_history": session_history,
    }
    if compacted_history:
        context["compacted_history"] = deepcopy(dict(compacted_history))
    if prior_attempts:
        context["prior_attempts"] = deepcopy(dict(prior_attempts))
    if observer_alerts:
        context["observer_alerts"] = deepcopy([dict(item) for item in observer_alerts])
    return project_history(context)


def _render_turn_text(
    context: Mapping[str, Any],
    *,
    full_feedback_layout: str | None,
    ensure_ascii: bool,
) -> str:
    if full_feedback_layout == FULL_FEEDBACK_LAYOUT:
        rendered = render_full_feedback(context)
        if rendered is None:
            raise RuntimeError(f"context is incompatible with {FULL_FEEDBACK_LAYOUT}")
        return rendered
    return json.dumps(context, ensure_ascii=ensure_ascii, allow_nan=False)


def _trim_state_for_budget(
    state: Mapping[str, Any],
    *,
    keep_measurements: int | None = None,
    max_map_relations: int | None = None,
    drop_non_fresh_objects: bool = False,
) -> tuple[dict[str, Any], int]:
    """Return a trimmed copy of ``state`` and count of omitted measurements."""
    trimmed = deepcopy(dict(state))
    omitted_measurements = 0
    measurements = trimmed.get("measurements")
    if isinstance(measurements, list) and keep_measurements is not None:
        if len(measurements) > keep_measurements:
            omitted_measurements = len(measurements) - keep_measurements
            trimmed["measurements"] = (
                measurements[-keep_measurements:] if keep_measurements > 0 else []
            )
    smap = trimmed.get("semantic_map")
    if isinstance(smap, dict):
        if drop_non_fresh_objects and isinstance(smap.get("objects"), list):
            fresh_objs = [
                obj
                for obj in smap["objects"]
                if isinstance(obj, Mapping)
                and (
                    obj.get("status") == "current"
                    or any(
                        isinstance(v, Mapping) and v.get("fresh") is True
                        for v in (obj.get("views") or {}).values()
                        if isinstance(obj.get("views"), Mapping)
                    )
                )
            ]
            smap["objects"] = fresh_objs
            kept_ids = {obj.get("id") for obj in fresh_objs if isinstance(obj, Mapping)}
            if isinstance(smap.get("relations"), list):
                smap["relations"] = [
                    rel
                    for rel in smap["relations"]
                    if isinstance(rel, Mapping)
                    and rel.get("source") in kept_ids
                    and rel.get("target") in kept_ids
                ]
        if (
            max_map_relations is not None
            and isinstance(smap.get("relations"), list)
            and len(smap["relations"]) > max_map_relations
        ):
            smap["relations"] = (
                smap["relations"][-max_map_relations:] if max_map_relations > 0 else []
            )
    return trimmed, omitted_measurements


def build_fitted_turn_context(
    *,
    state: Mapping[str, Any],
    limits: StatelessLimits,
    namespace_epoch: int,
    cell_records: Sequence[Mapping[str, Any]],
    observer_alerts: Sequence[Mapping[str, Any]] | None = None,
    system_prompt: str = "",
    image_count: int = 0,
    target_input_tokens: int,
    full_feedback_layout: str | None = None,
    ensure_ascii: bool = True,
    min_omitted_cells: int = 0,
    prior_attempts: Mapping[str, Any] | None = None,
    working_memory_anchor: int = 0,
) -> tuple[dict[str, Any], str, int]:
    """Build turn context and compact older history/measurements if over budget.

    Preserves full append-only history whenever estimated prompt tokens are
    within ``target_input_tokens`` (maximizing KV prefix caching). When over
    budget, compacts older cells in chunks while preserving recent cells,
    latest state, and active ``observer_alerts``. Pass a monotonic
    ``min_omitted_cells`` watermark across turns so the compacted prefix stays
    stable until the active suffix exceeds ``target_input_tokens`` again.
    """
    total_cells = len(cell_records)
    wm_anchor = max(0, min(int(working_memory_anchor), total_cells))
    start_idx = max(wm_anchor, min(int(min_omitted_cells), total_cells))

    def _attempt(
        kept_records: Sequence[Mapping[str, Any]],
        cur_state: Mapping[str, Any],
        *,
        omitted_measurements: int = 0,
        include_recent_entries: bool = True,
    ) -> tuple[dict[str, Any], str, int]:
        omitted_count = total_cells - len(kept_records)
        compacted: dict[str, Any] | None = None
        if omitted_count > 0 and not (prior_attempts and omitted_count <= wm_anchor):
            summary_start = wm_anchor if prior_attempts else 0
            compacted = summarize_compacted_cells(
                cell_records[summary_start:omitted_count],
                include_recent_entries=include_recent_entries,
            )
        if omitted_measurements > 0:
            compacted = dict(compacted or {})
            compacted["omitted_measurements"] = omitted_measurements
        ctx = build_turn_context(
            state=cur_state,
            limits=limits,
            namespace_epoch=namespace_epoch,
            cell_records=kept_records,
            observer_alerts=observer_alerts,
            total_cells_executed=total_cells,
            compacted_history=compacted,
            prior_attempts=prior_attempts,
        )
        text = _render_turn_text(
            ctx,
            full_feedback_layout=full_feedback_layout,
            ensure_ascii=ensure_ascii,
        )
        est = estimate_prompt_tokens(system_prompt, text, image_count=image_count)
        return ctx, text, est

    initial_records: Sequence[Mapping[str, Any]] = (
        cell_records[start_idx:] if start_idx > 0 else cell_records
    )
    ctx, text, est = _attempt(initial_records, state)
    if est <= target_input_tokens:
        return ctx, text, est

    soft_target = max(1, int(target_input_tokens * 0.75))
    kept_records: Sequence[Mapping[str, Any]] = initial_records
    active_count = len(initial_records)
    if active_count > 0:
        candidates: list[int] = []
        for count in (
            max(4, active_count // 2),
            max(4, active_count // 4),
            8,
            4,
            2,
            1,
            0,
        ):
            if count < active_count and count not in candidates:
                candidates.append(count)
        for keep_n in candidates:
            slice_records = initial_records[-keep_n:] if keep_n > 0 else ()
            ctx, text, est = _attempt(slice_records, state)
            kept_records = slice_records
            goal = soft_target if keep_n >= 4 else target_input_tokens
            if est <= goal:
                if est <= target_input_tokens:
                    return ctx, text, est
                break

    if est <= target_input_tokens:
        return ctx, text, est

    # Stage 2: Trim accumulated historical measurements if still over budget.
    measurements = state.get("measurements")
    if isinstance(measurements, list) and measurements:
        for keep_m in (8, 3, 1, 0):
            if keep_m >= len(measurements):
                continue
            trimmed_state, omitted_m = _trim_state_for_budget(
                state, keep_measurements=keep_m
            )
            ctx, text, est = _attempt(
                kept_records, trimmed_state, omitted_measurements=omitted_m
            )
            if est <= target_input_tokens:
                return ctx, text, est

    # Stage 3: Trim semantic_map relations / non-fresh objects as a last resort.
    trimmed_state, omitted_m = _trim_state_for_budget(
        state,
        keep_measurements=1,
        max_map_relations=16,
    )
    ctx, text, est = _attempt(
        kept_records, trimmed_state, omitted_measurements=omitted_m
    )
    if est <= target_input_tokens:
        return ctx, text, est

    trimmed_state, omitted_m = _trim_state_for_budget(
        state,
        keep_measurements=0,
        max_map_relations=0,
        drop_non_fresh_objects=True,
    )
    ctx, text, est = _attempt(
        kept_records,
        trimmed_state,
        omitted_measurements=omitted_m,
        include_recent_entries=False,
    )
    return ctx, text, est
