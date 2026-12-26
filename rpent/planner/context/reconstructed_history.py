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
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from rpent.planner.context.prefix_compaction import is_retry_item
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
    PYTHON_TOOL_NAME,
    ImagePart,
    Item,
    Part,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    sanitize_json_value,
)
from rpent.prompt.stateless_code import PROTECTED_SECTION_RE

FULL_FEEDBACK_LAYOUT = "full_feedback.reconstructed_history.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"

RECONSTRUCTED_HISTORY_FORMAT_PROMPT = f"""
Input format (`{FULL_FEEDBACK_LAYOUT}`) and feedback policy (`{FEEDBACK_POLICY}`):
- `TASK`: the task instruction.
- Prior steps (tool calls / cells) and their structured receipts, in execution
  order: in code-policy mode, Python cells and their complete structured
  `robo.*` ACT receipts (`act` and stripped `result` payloads), along with
  `cell_id`, `act_range`, `elapsed_s`, `stop_reason`, and `error`; in generic
  tool-calling mode, prior `tool` call/result entries and any `user_feedback`
  entries.
- `CURRENT_CONTEXT`: the latest environment observation, current `memo`
  state (in code-policy mode), execution `limits`, remaining `budget`
  (including `task_cells_remaining`) when provided, and attached current
  images when images are enabled.

Under `{FEEDBACK_POLICY}`, raw process logs (`stdout` / `stderr`) are NOT
included in the history. Do NOT rely on `print(...)` or local variables to
carry state or values across turns. In code-policy mode, store intermediate
structured values in `memo` (up to 64 KiB serialized, JSON-serializable), and
rely on structured `robo.*` calls and their returned receipts for execution
feedback.
""".strip()

BUDGET_SCOPE_NOTE = (
    "ACT-call and execution-time limits reset for every cell; task cells do not "
    "reset. Continue while task budget remains and task completion is not yet "
    "confirmed by the environment's public state."
)

_BULKY_RESULT_KEYS = frozenset({"images", "image"})
_HEADER_PREFIX = "FULL_FEEDBACK\n"
_HISTORY_SECTION = "Prior cells and their complete ACT receipts, in execution order:\n"
_GENERIC_HISTORY_SECTION = "Prior turns and structured tool receipts, in order:\n"
_CURRENT_SECTION = "CURRENT_CONTEXT (latest state, limits and budget):\n"
_EMPTY_OBSERVATION_TAG_RE = re.compile(r"<observation\b[^>]*>\s*</observation>")
_OBSERVATION_CAMERA_RE = re.compile(r'<observation\b[^>]*\bcamera="([^"]+)"')
_TOOL_RESULT_NAME_RE = re.compile(r'<tool_result\b[^>]*\btool_name="([^"]+)"')


def _derive_item_image_entries(
    item: Item,
    *,
    start_index: int,
) -> list[tuple[ImagePart, str]]:
    valid_indices = [
        idx
        for idx, part in enumerate(item.parts)
        if isinstance(part, ImagePart) and part.data
    ]
    if not valid_indices:
        return []
    image_count = len(valid_indices)
    fallback_tool_name = next(
        (
            part.name
            for part in item.parts
            if isinstance(part, ToolResultPart) and part.name
        ),
        "",
    )
    entries: list[tuple[ImagePart, str]] = []
    global_idx = start_index
    for local_idx, part_idx in enumerate(valid_indices):
        img = item.parts[part_idx]
        assert isinstance(img, ImagePart)
        prev_text = (
            item.parts[part_idx - 1].text
            if part_idx > 0 and isinstance(item.parts[part_idx - 1], TextPart)
            else ""
        )
        if img.label:
            label = img.label
        elif img.metadata is not None and img.metadata.camera:
            label = img.metadata.camera
        elif prev_text and (obs_match := _OBSERVATION_CAMERA_RE.search(prev_text)):
            label = obs_match.group(1)
        else:
            tool_match = _TOOL_RESULT_NAME_RE.search(prev_text) if prev_text else None
            tool_name = (
                tool_match.group(1) if tool_match is not None else fallback_tool_name
            )
            if tool_name:
                label = tool_name if image_count == 1 else f"{tool_name}:{local_idx}"
            else:
                label = f"image_{global_idx}"
        entries.append((img, label))
        global_idx += 1
    return entries


def _latest_turn_image_entries(
    items: Sequence[Item],
) -> tuple[tuple[ImagePart, str], ...]:
    """Return ``(image, label)`` pairs for the most recent turn without stale frames."""
    end = len(items)
    while end > 0 and is_retry_item(items[end - 1]):
        end -= 1
        if end > 0 and items[end - 1].role == "assistant":
            end -= 1
    items = items[:end]
    if not items:
        return ()
    if len(items) == 1 and items[0].role == "user":
        selected_items: Sequence[Item] = (items[0],)
    elif all(item.turn is not None for item in items):
        latest_turn = max(item.turn for item in items if item.turn is not None)
        tool_items = [
            item for item in items if item.role == "tool" and item.turn == latest_turn
        ]
        if not tool_items and not any(
            item.role in ("assistant", "tool") for item in items
        ):
            selected_items = [item for item in items if item.role == "user"]
        else:
            selected_items = tool_items
    else:
        tool_items = []
        saw_non_opening = False
        for idx in range(len(items) - 1, -1, -1):
            item = items[idx]
            if item.role == "tool":
                saw_non_opening = True
                tool_items.append(item)
            elif item.role == "assistant":
                saw_non_opening = True
                break
            elif item.role == "user" and idx > 0:
                saw_non_opening = True
                break
        tool_items.reverse()
        if not saw_non_opening:
            selected_items = [item for item in items if item.role == "user"]
        else:
            selected_items = tool_items
    entries: list[tuple[ImagePart, str]] = []
    for item in selected_items:
        entries.extend(_derive_item_image_entries(item, start_index=len(entries)))
    return tuple(entries)


def _latest_turn_images(items: Sequence[Item]) -> tuple[ImagePart, ...]:
    """Return images for the most recent turn without re-attaching stale frames."""
    return tuple(img for img, _ in _latest_turn_image_entries(items))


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
    record: Mapping[str, Any],
    *,
    calls: Sequence[Mapping[str, Any]] | None = None,
    act_range: tuple[int, int],
    assistant_note: str | None = None,
    turn: int | None = None,
) -> dict[str, Any]:
    start, end = act_range
    raw_cell_id = record.get("cell_id", record.get("cell", 0))
    if isinstance(raw_cell_id, str):
        cell_id_str = raw_cell_id
        try:
            cell_num = int(raw_cell_id.removeprefix("cell_"))
        except ValueError:
            cell_num = int(record.get("cell", 0) or 0)
    else:
        cell_num = int(raw_cell_id)
        cell_id_str = f"cell_{cell_num:06d}"

    resolved_calls = (
        tuple(calls) if calls is not None else tuple(record.get("calls") or ())
    )
    resolved_turn = int(record.get("turn", 0) if turn is None else turn)
    resolved_note = (
        assistant_note if assistant_note is not None else record.get("assistant_note")
    )

    cell_payload: dict[str, Any] = {
        "cell_id": cell_id_str,
        "cell": cell_num,
        "turn": resolved_turn,
        "code": record.get("code", ""),
        "error": record.get("error"),
        "finished": bool(record.get("finished", False)),
        "stop_reason": record.get("stop_reason", "completed"),
        "primitive_call_count": len(resolved_calls),
        "elapsed_s": round(float(record.get("elapsed_s", 0.0)), 4),
        "act_range": [start, end],
    }
    if resolved_note:
        cell_payload["assistant_note"] = resolved_note
    return {
        "cell": cell_payload,
        "act_feedback": [_project_call_result(call) for call in resolved_calls],
    }


class ReconstructedHistoryStrategy(BaseContextStrategy):
    """Prompt-only strategy rebuilding deterministic JSONL history each turn."""

    name: str = "reconstructed_history"
    persist_history: ClassVar[bool] = False
    defaults: StrategyDefaults = StrategyDefaults(
        max_turns=DEFAULT_MAX_CELLS,
        code_timeout_s=DEFAULT_STATELESS_CODE_TIMEOUT_S,
        code_max_calls=DEFAULT_STATELESS_CODE_MAX_CALLS,
        reasoning_effort="high",
        codex_sandbox="read-only",
    )

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Inject the reconstructed-history wire-format prompt idempotently."""
        if (
            not system_prompt.strip()
            or RECONSTRUCTED_HISTORY_FORMAT_PROMPT in system_prompt
        ):
            return system_prompt
        match = PROTECTED_SECTION_RE.search(system_prompt)
        if match is not None:
            head = system_prompt[: match.start()].rstrip()
            tail = system_prompt[match.start() :]
            return f"{head}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n\n{tail}"
        return f"{system_prompt.rstrip()}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n"

    def _render_timeline_lines(self, ctx: TurnContext) -> tuple[list[str], int]:
        offset = 0
        cells_executed = 0
        lines: list[str] = []
        pending_calls: dict[str, tuple[ToolCallPart, str | None, int | None]] = {}

        indexed_items = list(enumerate(ctx.items))
        if all(item.turn is not None for _, item in indexed_items):
            ordered_items = sorted(
                indexed_items,
                key=lambda pair: (pair[1].turn or 0, pair[0]),
            )
        else:
            ordered_items = indexed_items
        for orig_idx, item in ordered_items:
            if item.role == "assistant":
                tool_calls = [p for p in item.parts if isinstance(p, ToolCallPart)]
                note_text = "\n".join(
                    p.text.strip()
                    for p in item.parts
                    if isinstance(p, TextPart) and p.text.strip()
                )
                if tool_calls:
                    for call in tool_calls:
                        pending_calls[call.call_id] = (
                            call,
                            note_text or None,
                            item.turn,
                        )
                elif note_text:
                    lines.append(
                        dump_json_strict(
                            {
                                "assistant_note": {
                                    "turn": item.turn or 0,
                                    "text": note_text,
                                }
                            }
                        )
                    )
            elif item.role == "tool":
                for part in item.parts:
                    if not isinstance(part, ToolResultPart):
                        continue
                    paired = pending_calls.pop(part.call_id, None)
                    call_part, assistant_note, call_turn = (
                        paired if paired is not None else (None, None, None)
                    )
                    turn = item.turn if item.turn is not None else (call_turn or 0)
                    if (
                        part.name == PYTHON_TOOL_NAME
                        and isinstance(part.content, Mapping)
                        and isinstance(part.content.get("cell"), Mapping)
                    ):
                        cell_dict = dict(part.content["cell"])
                        if "code" not in cell_dict and call_part is not None:
                            cell_dict["code"] = call_part.arguments.get("code", "")
                        calls = tuple(part.content.get("calls") or ())
                        raw_act_range = cell_dict.get("act_range")
                        if (
                            isinstance(raw_act_range, (list, tuple))
                            and len(raw_act_range) == 2
                        ):
                            act_range = (
                                int(raw_act_range[0]),
                                int(raw_act_range[1]),
                            )
                            offset = max(offset, act_range[1])
                        else:
                            act_range = (offset, offset + len(calls))
                            offset = act_range[1]
                        lines.append(
                            dump_json_strict(
                                _format_cell_event(
                                    cell_dict,
                                    calls=calls,
                                    act_range=act_range,
                                    assistant_note=(
                                        assistant_note
                                        if assistant_note is not None
                                        else cell_dict.get("assistant_note")
                                    ),
                                    turn=cell_dict.get("turn", turn),
                                )
                            )
                        )
                        cells_executed += 1
                    else:
                        tool_payload: dict[str, Any] = {
                            "turn": turn,
                            "call_id": part.call_id,
                            "name": part.name,
                            "arguments": (
                                sanitize_json_value(call_part.arguments)
                                if call_part is not None
                                else {}
                            ),
                            "result": _strip_bulky_fields(part.content),
                            "is_error": part.is_error,
                        }
                        if assistant_note:
                            tool_payload["assistant_note"] = assistant_note
                        lines.append(dump_json_strict({"tool": tool_payload}))
            elif ctx.observation is None and item.role == "user" and orig_idx > 0:
                feedback_text = "\n".join(
                    p.text.strip()
                    for p in item.parts
                    if isinstance(p, TextPart) and p.text.strip()
                )
                if feedback_text:
                    lines.append(
                        dump_json_strict(
                            {
                                "user_feedback": {
                                    "turn": item.turn or 0,
                                    "text": feedback_text,
                                }
                            }
                        )
                    )

        return lines, cells_executed

    def _render_parts(
        self,
        ctx: TurnContext,
    ) -> tuple[str, str, tuple[Any, ...]]:
        lines, cells_executed = self._render_timeline_lines(ctx)

        observation = ctx.observation
        if observation is None:
            obs_payload: Any = ""
            image_entries = _latest_turn_image_entries(ctx.items)
            valid_images: tuple[Any, ...] = tuple(img for img, _ in image_entries)
            attached_labels = [label for _, label in image_entries]
            step_index: int | None = None
        else:
            obs_payload = (
                sanitize_json_value(observation.state)
                if observation.state is not None
                else observation.text
            )
            valid_images = tuple(img for img in observation.images if img.data)
            attached_labels = [img.label for img in valid_images]
            step_index = observation.step_index

        current_context: dict[str, Any] = {
            "turn": ctx.turn,
            "memo": sanitize_json_value(ctx.memo),
            "observation": obs_payload,
        }
        if ctx.limits is not None:
            limits_dict: dict[str, Any] = {
                "max_cells": ctx.limits.max_turns,
                "timeout_s": ctx.limits.code_timeout_s,
                "max_act_calls": ctx.limits.code_max_calls,
            }
            if ctx.limits.wall_timeout_s is not None:
                limits_dict["wall_timeout_s"] = ctx.limits.wall_timeout_s
            max_cells = ctx.limits.max_turns
            current_context["limits"] = limits_dict
            current_context["budget"] = {
                "task_cells_limit": max_cells,
                "task_cells_executed": cells_executed,
                "task_cells_remaining": max(0, max_cells - cells_executed),
                "act_calls_per_cell_limit": limits_dict["max_act_calls"],
                "execution_seconds_per_cell": limits_dict["timeout_s"],
                "scope": BUDGET_SCOPE_NOTE,
            }
        if step_index is not None:
            current_context["step_index"] = step_index
        if valid_images:
            current_context["attached_images"] = attached_labels

        if observation is None:
            opening_text = ""
            if ctx.items and ctx.items[0].role == "user":
                raw_opening = "\n".join(
                    part.text.strip()
                    for part in ctx.items[0].parts
                    if isinstance(part, TextPart) and part.text.strip()
                )
                opening_text = _EMPTY_OBSERVATION_TAG_RE.sub("", raw_opening).strip()
            base_task = ctx.task_prompt.strip()
            if base_task and opening_text:
                task_text = (
                    opening_text
                    if opening_text.startswith(base_task)
                    else f"{base_task}\n\n{opening_text}"
                )
            else:
                task_text = base_task or opening_text
        else:
            task_text = ctx.task_prompt.strip()

        task_section = f"TASK:\n{task_text}\n"
        current_blob = _CURRENT_SECTION + dump_json_strict(current_context)
        instruction_suffix = (
            f"\n\nINSTRUCTION:\n{ctx.extra_instruction.strip()}"
            if ctx.extra_instruction and ctx.extra_instruction.strip()
            else ""
        )
        history_section = (
            _GENERIC_HISTORY_SECTION if observation is None else _HISTORY_SECTION
        )
        static_header = _HEADER_PREFIX + task_section + history_section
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
            items=(Item(role="user", parts=tuple(parts), turn=ctx.turn),),
        )
