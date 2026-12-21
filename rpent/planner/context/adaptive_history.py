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

"""Compact older cell receipts without changing the execution timeline."""

from __future__ import annotations

from typing import Any

from rpent.planner.context.reconstructed_history import (
    ReconstructedHistoryStrategy,
    _format_cell_event,
    _project_call_result,
)
from rpent.planner.context.strategy import Request, TurnContext
from rpent.planner.context.types import (
    IMAGE_TOKEN_ESTIMATE,
    CellRecord,
    Item,
    TextPart,
    dump_json_strict,
)

_RECENT_CELLS = 3


def _delta(before: Any, after: Any) -> Any:
    """Keep absolute changed values, including explicit field removals."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return after
    changes = {
        key: _delta(before.get(key), value)
        for key, value in after.items()
        if key not in before or before[key] != value
    }
    for key in before.keys() - after.keys():
        changes[key] = {"removed": True}
    return changes


def _failed(value: Any) -> bool:
    if isinstance(value, list):
        return any(_failed(item) for item in value)
    if not isinstance(value, dict):
        return False
    return (
        value.get("error") is not None
        or value.get("is_error") is True
        or value.get("failed") is True
        or value.get("success") is False
        or value.get("ok") is False
        or value.get("status") in ("failed", "failure", "error")
        or any(_failed(child) for child in value.values())
    )


def _transition(changes: Any) -> bool:
    """Prioritize discrete state changes over continuous motion telemetry."""
    if isinstance(changes, list):
        return any(_transition(item) for item in changes)
    if isinstance(changes, dict):
        return any(
            key in {"gripper", "contact", "grasp", "phase", "stage", "reward"}
            or _transition(value)
            for key, value in changes.items()
        )
    return isinstance(changes, (bool, str)) or changes is None


def _archive(records: list[CellRecord]) -> list[tuple[str, bool]]:
    lines = []
    previous = None
    for cell in records:
        event: dict[str, Any] = {"cell": cell.cell_id}
        required = (
            cell.namespace_reset
            or cell.finished
            or cell.stop_reason != "completed"
            or cell.error is not None
        )
        if required:
            event.update(
                stop_reason=cell.stop_reason,
                error=cell.error,
                namespace_reset=cell.namespace_reset,
                epoch=cell.epoch,
                code=cell.code,
            )
        actions = []
        for call in cell.calls:
            receipt = _project_call_result(call, include_state=True)
            result = receipt["result"]
            failed = _failed(result)
            # Different primitives can return unrelated state schemas.
            if (
                previous is None
                or failed
                or receipt["act"]["primitive"] != previous["act"]["primitive"]
            ):
                actions.append(receipt)
                required |= failed or _transition(result)
            elif receipt != previous:
                changes = _delta(previous["result"], result)
                actions.append({"act": receipt["act"], "delta": changes})
                required |= _transition(changes)
            previous = receipt
        if cell.namespace_reset:
            previous = None
        if actions:
            event["actions"] = actions
        if required or actions:
            lines.append((dump_json_strict(event) + "\n", required))
    return lines


class AdaptiveHistoryStrategy(ReconstructedHistoryStrategy):
    """Keep older state changes before a rolling suffix of recent cells."""

    name = "adaptive_history"
    _header_prefix = "ADAPTIVE_HISTORY\n"
    _history_section = "Selected earlier events in execution order:\n"
    _format_prompt = """
TASK gives your instructions. Earlier events omit repetitions and may skip
routine actions. Each delta gives absolute fields changed since the preceding
call, even if that call was omitted. A removed marker means the field vanished.
Recent cells show code and structured action receipts. Use CURRENT_CONTEXT
for the latest observation, images, namespace epoch and remaining budgets.
Process logs are omitted. Keep variables in the Python namespace until reset.
""".strip()

    def build_request(self, ctx: TurnContext) -> Request:
        """Reserve the task, recent cells, current view and critical events first."""
        header, current, images = self._render_sections(ctx)
        archive_count = ctx.events.cell_count - _RECENT_CELLS
        older = []
        recent = ["Recent cells and notes:\n"]
        for entry in ctx.events.entries:
            if len(older) < archive_count:
                if isinstance(entry, CellRecord):
                    older.append(entry)
                continue
            if isinstance(entry, CellRecord):
                assert entry.act_range is not None
                payload = _format_cell_event(
                    entry, act_range=entry.act_range, include_state=True
                )
            else:
                turn, text = entry
                payload = {"assistant_note": {"turn": turn, "text": text}}
            recent.append(dump_json_strict(payload) + "\n")
        suffix = "".join(recent) + current
        lines = _archive(older)
        # Invert estimate_tokens' floor division, including the last two bytes.
        remaining = (ctx.budget.window - len(images) * IMAGE_TOKEN_ESTIMATE) * 3 + 2
        remaining -= sum(
            len(text.encode()) for text in (ctx.system_prompt, header, suffix)
        )
        remaining -= sum(len(line.encode()) for line, required in lines if required)
        selected = []
        for line, required in reversed(lines):
            if not required:
                size = len(line.encode())
                if size > remaining:
                    continue
                remaining -= size
            selected.append(line)
        prefix = header + "".join(reversed(selected))
        return Request(
            system=ctx.system_prompt,
            items=(
                Item(
                    role="user",
                    parts=(
                        TextPart(prefix, cache_boundary=True),
                        TextPart(suffix),
                        *images,
                    ),
                ),
            ),
        )
