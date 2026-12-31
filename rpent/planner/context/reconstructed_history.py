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

"""Reconstructed-history JSONL context strategy."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Request,
    StrategyDefaults,
    TurnContext,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    CellRecord,
    Item,
    Part,
    TextPart,
    dump_json_strict,
    sanitize_json_value,
)

FULL_FEEDBACK_LAYOUT = "full_feedback.reconstructed_history.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"
# Kept in sync with rpent.prompt.stateless_code.PROTECTED_SECTION_RE via unit
# tests so rpent/planner/context/ avoids importing rpent.prompt.
DEFAULT_PROTECTED_SECTION_RE = re.compile(
    r"(?im)^(?:═+\s*\n\s*)?"
    r"(?:Robot operating knowledge|API reference|(?:API REFERENCE|TASK)\s*:)"
)

RECONSTRUCTED_HISTORY_FORMAT_PROMPT = f"""
Input format (`{FULL_FEEDBACK_LAYOUT}`) and feedback policy (`{FEEDBACK_POLICY}`):
- `TASK`: the task instruction.
- Prior cells and their complete structured `robo.*` ACT receipts (`act` and
  stripped `result` payloads), in execution order, along with `cell_id`,
  `act_range`, `elapsed_s`, `stop_reason`, and `error`.
- `CURRENT_CONTEXT`: the latest environment observation, current `memo`
  state, execution `limits`, remaining `budget` (including
  `task_cells_remaining`), and attached current camera images when images are
  enabled.

Under `{FEEDBACK_POLICY}`, raw process logs (`stdout` / `stderr`) are NOT
included in the history. Do NOT rely on `print(...)` or local variables to
carry state or values across turns. Store intermediate structured values in
`memo` (up to 64 KiB serialized, JSON-serializable), and rely on structured
`robo.*` calls and their returned receipts for execution feedback.
""".strip()

BUDGET_SCOPE_NOTE = (
    "ACT-call and execution-time limits reset for every cell; task cells do not "
    "reset. Continue while task budget remains and task completion is not yet "
    "confirmed by the environment's public state."
)

_BULKY_RESULT_KEYS = frozenset({"images", "image"})
_HEADER_PREFIX = "FULL_FEEDBACK\n"
_HISTORY_SECTION = "Prior cells and their complete ACT receipts, in execution order:\n"
_CURRENT_SECTION = "CURRENT_CONTEXT (latest state, limits and budget):\n"


def _strip_bulky_fields(value: Any) -> Any:
    return sanitize_json_value(value, strip_keys=_BULKY_RESULT_KEYS)


def _project_call_result(call: Mapping[str, Any]) -> dict[str, Any]:
    """Project one raw ``robo.*`` call record into a structured ACT receipt."""
    act: dict[str, Any] = {"primitive": call.get("tool")}
    arguments = call.get("arguments")
    if isinstance(arguments, Mapping):
        for key, value in arguments.items():
            key_str = str(key)
            if key_str != "primitive":
                act[key_str] = sanitize_json_value(value)

    if "result" in call:
        raw = call["result"]
        if isinstance(raw, Mapping) and set(raw) == {"result", "state"}:
            projected_result = _strip_bulky_fields(raw["result"])
        else:
            projected_result = _strip_bulky_fields(raw)
        if "error" in call:
            if isinstance(projected_result, dict):
                projected_result.setdefault("error", call["error"])
            else:
                projected_result = {
                    "value": projected_result,
                    "error": call["error"],
                }
    elif "error" in call:
        projected_result = {"error": call["error"]}
    else:
        projected_result = {}

    return {"act": act, "result": projected_result}


def _format_cell_event(
    record: CellRecord,
    *,
    act_range: tuple[int, int],
) -> dict[str, Any]:
    start, end = act_range
    cell_payload: dict[str, Any] = {
        "cell_id": f"cell_{record.cell_id:06d}",
        "cell": record.cell_id,
        "turn": record.turn,
        "code": record.code,
        "error": record.error,
        "finished": record.finished,
        "stop_reason": record.stop_reason,
        "primitive_call_count": len(record.calls),
        "elapsed_s": round(float(record.elapsed_s), 4),
        "act_range": [start, end],
    }
    if record.assistant_note:
        cell_payload["assistant_note"] = record.assistant_note
    return {
        "cell": cell_payload,
        "act_feedback": [_project_call_result(call) for call in record.calls],
    }


class ReconstructedHistoryStrategy(BaseContextStrategy):
    """Prompt-only strategy rebuilding deterministic JSONL history each turn."""

    name: str = "reconstructed_history"
    defaults: StrategyDefaults = StrategyDefaults(
        max_turns=DEFAULT_MAX_CELLS,
        code_timeout_s=DEFAULT_STATELESS_CODE_TIMEOUT_S,
        code_max_calls=DEFAULT_STATELESS_CODE_MAX_CALLS,
        reasoning_effort="high",
        codex_sandbox="read-only",
    )

    def __init__(
        self,
        protected_section_re: re.Pattern[str] | None = DEFAULT_PROTECTED_SECTION_RE,
    ) -> None:
        """Initialize the strategy with an optional protected-section anchor pattern.

        Args:
            protected_section_re: Regex matching the start of protected prompt
                sections before which the format instructions are injected, or
                ``None`` to always append the format prompt at the end.
        """
        self._protected_section_re = protected_section_re

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Inject the reconstructed-history wire-format prompt idempotently."""
        if (
            not system_prompt.strip()
            or RECONSTRUCTED_HISTORY_FORMAT_PROMPT in system_prompt
        ):
            return system_prompt
        match = (
            self._protected_section_re.search(system_prompt)
            if self._protected_section_re is not None
            else None
        )
        if match is not None:
            head = system_prompt[: match.start()].rstrip()
            tail = system_prompt[match.start() :]
            return f"{head}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n\n{tail}"
        return f"{system_prompt.rstrip()}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n"

    def _render_timeline_lines(self, ctx: TurnContext) -> list[str]:
        offset = 0
        lines: list[str] = []
        for item in ctx.events.entries:
            if isinstance(item, CellRecord):
                if item.act_range is not None:
                    act_range = item.act_range
                    offset = max(offset, act_range[1])
                else:
                    act_range = (offset, offset + len(item.calls))
                    offset = act_range[1]
                lines.append(
                    dump_json_strict(_format_cell_event(item, act_range=act_range))
                )
            else:
                note_turn, note_text = item
                lines.append(
                    dump_json_strict(
                        {"assistant_note": {"turn": note_turn, "text": note_text}}
                    )
                )
        return lines

    def _render_parts(
        self,
        ctx: TurnContext,
    ) -> tuple[str, str, tuple[Any, ...]]:
        lines = self._render_timeline_lines(ctx)
        limits_dict: dict[str, Any] = {
            "max_cells": ctx.limits.max_turns,
            "timeout_s": ctx.limits.code_timeout_s,
            "max_act_calls": ctx.limits.code_max_calls,
        }
        if ctx.limits.wall_timeout_s is not None:
            limits_dict["wall_timeout_s"] = ctx.limits.wall_timeout_s

        max_cells = ctx.limits.max_turns
        cells_executed = ctx.events.cell_count

        observation = ctx.observation
        if observation is None:
            obs_payload: Any = ""
            valid_images: tuple[Any, ...] = ()
            step_index: int | None = None
        else:
            obs_payload = (
                sanitize_json_value(observation.state)
                if observation.state is not None
                else observation.text
            )
            valid_images = tuple(img for img in observation.images if img.data)
            step_index = observation.step_index

        current_context: dict[str, Any] = {
            "turn": ctx.turn,
            "memo": sanitize_json_value(ctx.memo),
            "limits": limits_dict,
            "budget": {
                "task_cells_limit": max_cells,
                "task_cells_executed": cells_executed,
                "task_cells_remaining": max(0, max_cells - cells_executed),
                "act_calls_per_cell_limit": limits_dict["max_act_calls"],
                "execution_seconds_per_cell": limits_dict["timeout_s"],
                "scope": BUDGET_SCOPE_NOTE,
            },
            "observation": obs_payload,
        }
        if step_index is not None:
            current_context["step_index"] = step_index
        if valid_images:
            current_context["attached_images"] = [img.label for img in valid_images]

        task_section = f"TASK:\n{ctx.task_prompt.strip()}\n"
        current_blob = _CURRENT_SECTION + dump_json_strict(current_context)
        instruction_suffix = (
            f"\n\nINSTRUCTION:\n{ctx.extra_instruction.strip()}"
            if ctx.extra_instruction and ctx.extra_instruction.strip()
            else ""
        )
        static_header = _HEADER_PREFIX + task_section + _HISTORY_SECTION
        body = "".join(f"{line}\n" for line in lines)
        return static_header + body, current_blob + instruction_suffix, valid_images

    def build_request(self, ctx: TurnContext) -> Request:
        """Build a prompt-only Request with cache-split text and valid images."""
        static_prefix, dynamic_suffix, valid_images = self._render_parts(ctx)
        parts: list[Part] = [TextPart(text=static_prefix, cache_boundary=True)]
        if dynamic_suffix:
            parts.append(TextPart(text=dynamic_suffix, cache_boundary=False))
        parts.extend(valid_images)
        return Request(
            system=ctx.system_prompt,
            items=(Item(role="user", parts=tuple(parts)),),
        )
