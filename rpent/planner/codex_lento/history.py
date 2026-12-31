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

"""Reconstructed-history store, JSONL rendering, and Codex turn-input formatting."""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

from rpent.utils.image import infer_image_media_type as infer_image_media_type

if TYPE_CHECKING:
    from rpent.tools.media import CameraMetadata

PYTHON_TOOL_NAME = "python"
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_MAX_CELLS = 120
DEFAULT_CODEX_LENTO_CODE_TIMEOUT_S = 600.0
DEFAULT_CODEX_LENTO_CODE_MAX_CALLS = 32
IMAGE_TOKEN_ESTIMATE = 1200
_MAX_INLINE_ARRAY_SIZE = 64

FULL_FEEDBACK_LAYOUT = "full_feedback.reconstructed_history.v1"
FEEDBACK_POLICY = "structured_no_process_logs.v1"

# Kept in sync with rpent.prompt.stateless_code.PROTECTED_SECTION_RE via unit
# tests so history formatting has no mandatory dependency on rpent.prompt.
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


class InputTokenBudgetExceeded(Exception):
    """Raised before a model request when estimated input tokens exceed budget."""

    def __init__(self, *, estimated_tokens: int, limit: int) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        super().__init__(
            f"token_window_exceeded: estimated_input_tokens={estimated_tokens} "
            f"limit={limit}"
        )


def estimate_tokens(*text_parts: str, image_count: int = 0) -> int:
    """Estimate input tokens as UTF-8 bytes ``// 3`` plus per-image token allowance."""
    return (
        sum(len(part.encode("utf-8")) for part in text_parts if part) // 3
        + max(0, image_count) * IMAGE_TOKEN_ESTIMATE
    )


def _format_array_placeholder(value: Any) -> str:
    try:
        shape: Any = tuple(value.shape)
    except TypeError:
        shape = getattr(value, "shape", "?")
    return f"<ndarray shape={shape} dtype={getattr(value, 'dtype', '?')}>"


def sanitize_json_value(value: Any, *, strip_keys: frozenset[str] = frozenset()) -> Any:
    """Recursively sanitize a value for strict JSON serialization."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {
            str(key): sanitize_json_value(item, strip_keys=strip_keys)
            for key, item in value.items()
            if str(key) not in strip_keys
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item, strip_keys=strip_keys) for item in value]
    if isinstance(value, (set, frozenset)):
        return [
            sanitize_json_value(item, strip_keys=strip_keys)
            for item in sorted(value, key=lambda x: (type(x).__qualname__, str(x)))
        ]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        size = getattr(value, "size", None)
        if not isinstance(size, int) or isinstance(size, bool):
            try:
                size = math.prod(tuple(value.shape))
            except TypeError:
                size = None
        if size is not None and 0 <= size <= _MAX_INLINE_ARRAY_SIZE:
            tolist = getattr(value, "tolist", None)
            if callable(tolist):
                try:
                    return sanitize_json_value(tolist(), strip_keys=strip_keys)
                except Exception:
                    pass
        return _format_array_placeholder(value)
    return str(value)


def dump_json_strict(value: Any) -> str:
    """Sanitize ``value`` and serialize it as deterministic strict JSON."""
    return json.dumps(
        sanitize_json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


@dataclass(frozen=True)
class ObservationImage:
    """Binary camera image payload with inferred MIME media type and label."""

    data: bytes
    media_type: str = ""
    label: str = ""
    metadata: CameraMetadata | None = None

    def __post_init__(self) -> None:
        if self.metadata is not None:
            if not self.media_type:
                object.__setattr__(self, "media_type", self.metadata.media_type)
            if not self.label:
                object.__setattr__(self, "label", self.metadata.label)
        elif not self.media_type and self.data:
            object.__setattr__(self, "media_type", infer_image_media_type(self.data))


@dataclass(frozen=True)
class ObservationSnapshot:
    """Full normalized state dict, serialized text, and camera images for one turn."""

    state: dict[str, Any] | None
    text: str = ""
    images: tuple[ObservationImage, ...] = ()
    step_index: int | None = None
    is_error: bool = False
    error: str | None = None
    native_finish: dict[str, Any] | None = None
    execution_uncertain: bool = False
    native_stop_reason: str | None = None
    cancelled: bool = False

    def __post_init__(self) -> None:
        if self.text == "" and self.state is not None:
            object.__setattr__(self, "text", dump_json_strict(self.state))


@dataclass(frozen=True)
class ExecutionLimits:
    """Resolved execution limits for the current Codex Lento run."""

    max_turns: int
    code_timeout_s: float
    code_max_calls: int
    wall_timeout_s: float | None = None


@dataclass
class CellRecord:
    """Recorded structured outcome of one Python cell executed in a Codex Lento turn."""

    cell_id: int
    turn: int
    code: str
    calls: tuple[dict[str, Any], ...] = ()
    act_range: tuple[int, int] | None = None
    elapsed_s: float = 0.0
    stop_reason: str = "completed"
    error: str | None = None
    finished: bool = False
    assistant_note: str | None = None


TimelineEntry = Union[CellRecord, tuple[int, str]]


class HistoryStore:
    """In-memory timeline of executed cells and assistant notes with continuous ``act_range``."""

    def __init__(self) -> None:
        self._entries: list[tuple[int, int, TimelineEntry]] = []
        self._next_act_index: int = 0

    @property
    def entries(self) -> tuple[TimelineEntry, ...]:
        """Return unified timeline entries ordered by turn and insertion order."""
        return tuple(
            item for _, _, item in sorted(self._entries, key=lambda x: (x[0], x[1]))
        )

    @property
    def cells(self) -> tuple[CellRecord, ...]:
        """Return executed cell records in insertion order."""
        return tuple(
            item for _, _, item in self._entries if isinstance(item, CellRecord)
        )

    @property
    def notes(self) -> list[tuple[int, str]]:
        """Return recorded no-code assistant notes."""
        return [item for _, _, item in self._entries if isinstance(item, tuple)]

    @property
    def cell_count(self) -> int:
        return sum(1 for _, _, item in self._entries if isinstance(item, CellRecord))

    @property
    def total_act_calls(self) -> int:
        return self._next_act_index

    def append_cell(self, record: CellRecord) -> None:
        """Record an executed Python cell and assign its continuous ``act_range``."""
        start = self._next_act_index
        end = start + len(record.calls)
        record.act_range = (start, end)
        self._next_act_index = end
        self._entries.append((record.turn, len(self._entries), record))

    def append_note(self, turn: int, note: str) -> None:
        """Record a no-code assistant note for a turn."""
        cleaned = note.strip()
        if cleaned:
            self._entries.append((turn, len(self._entries), (turn, cleaned)))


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


def adapt_system_prompt(
    system_prompt: str,
    *,
    protected_section_re: re.Pattern[str] | None = DEFAULT_PROTECTED_SECTION_RE,
) -> str:
    """Inject the reconstructed-history wire-format prompt idempotently."""
    if (
        not system_prompt.strip()
        or RECONSTRUCTED_HISTORY_FORMAT_PROMPT in system_prompt
    ):
        return system_prompt
    match = (
        protected_section_re.search(system_prompt)
        if protected_section_re is not None
        else None
    )
    if match is not None:
        head = system_prompt[: match.start()].rstrip()
        tail = system_prompt[match.start() :]
        return f"{head}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n\n{tail}"
    return f"{system_prompt.rstrip()}\n\n{RECONSTRUCTED_HISTORY_FORMAT_PROMPT}\n"


def _render_timeline_lines(history: HistoryStore) -> list[str]:
    offset = 0
    lines: list[str] = []
    for item in history.entries:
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


def render_codex_turn_input(
    *,
    turn: int,
    task_prompt: str,
    history: HistoryStore,
    observation: ObservationSnapshot | None,
    limits: ExecutionLimits,
    memo: Mapping[str, Any] | None = None,
    extra_instruction: str | None = None,
    no_images: bool = False,
    system_prompt: str = "",
    max_input_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Render reconstructed history and current context straight into Codex turn entries.

    Returns an ordered list of ``{"type": "text", "text": ...}`` and
    ``{"type": "image", "url": "data:<mime>;base64,..."}`` entries suitable for
    converting to ``openai_codex.TextInput`` / ``openai_codex.ImageInput``.
    Raises :class:`InputTokenBudgetExceeded` if ``max_input_tokens`` is exceeded.
    """
    lines = _render_timeline_lines(history)
    limits_dict: dict[str, Any] = {
        "max_cells": limits.max_turns,
        "timeout_s": limits.code_timeout_s,
        "max_act_calls": limits.code_max_calls,
    }
    if limits.wall_timeout_s is not None:
        limits_dict["wall_timeout_s"] = limits.wall_timeout_s

    max_cells = limits.max_turns
    cells_executed = history.cell_count

    if observation is None:
        obs_payload: Any = ""
        valid_images: tuple[ObservationImage, ...] = ()
        step_index: int | None = None
    else:
        obs_payload = (
            sanitize_json_value(observation.state)
            if observation.state is not None
            else observation.text
        )
        valid_images = tuple(img for img in observation.images if img.data)
        step_index = observation.step_index

    attached_images = () if no_images else valid_images

    current_context: dict[str, Any] = {
        "turn": turn,
        "memo": sanitize_json_value(dict(memo) if memo is not None else {}),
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
    if attached_images:
        current_context["attached_images"] = [img.label for img in attached_images]

    task_section = f"TASK:\n{task_prompt.strip()}\n"
    static_prefix = (
        _HEADER_PREFIX
        + task_section
        + _HISTORY_SECTION
        + "".join(f"{line}\n" for line in lines)
    )
    instruction_suffix = (
        f"\n\nINSTRUCTION:\n{extra_instruction.strip()}"
        if extra_instruction and extra_instruction.strip()
        else ""
    )
    dynamic_suffix = (
        _CURRENT_SECTION + dump_json_strict(current_context) + instruction_suffix
    )

    estimated = estimate_tokens(
        system_prompt,
        static_prefix,
        dynamic_suffix,
        image_count=len(attached_images),
    )
    if max_input_tokens is not None and estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )

    entries: list[dict[str, Any]] = []
    text_buf: list[str] = [static_prefix, dynamic_suffix]

    def _flush_text() -> None:
        if text_buf:
            entries.append({"type": "text", "text": "".join(text_buf)})
            text_buf.clear()

    for img in attached_images:
        if img.label:
            text_buf.append(f"\n[{img.label}]\n" if text_buf else f"[{img.label}]")
        _flush_text()
        media_type = img.media_type or infer_image_media_type(img.data)
        b64 = base64.b64encode(img.data).decode("ascii")
        entries.append({"type": "image", "url": f"data:{media_type};base64,{b64}"})

    _flush_text()
    return entries
