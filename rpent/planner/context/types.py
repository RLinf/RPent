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

"""Core context types, items, errors, history store, and shared utilities."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Union

PYTHON_TOOL_NAME = "python"
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_MAX_CELLS = 120
DEFAULT_STATELESS_CODE_TIMEOUT_S = 600.0
DEFAULT_STATELESS_CODE_MAX_CALLS = 32
IMAGE_TOKEN_ESTIMATE = 1200
_MAX_INLINE_ARRAY_SIZE = 64


def estimate_tokens(*text_parts: str, image_count: int = 0) -> int:
    """Estimate input tokens as UTF-8 bytes ``// 3`` plus per-image token allowance."""
    return (
        sum(len(part.encode("utf-8")) for part in text_parts if part) // 3
        + max(0, image_count) * IMAGE_TOKEN_ESTIMATE
    )


def _array_size(value: Any) -> int | None:
    size = getattr(value, "size", None)
    if isinstance(size, int) and not isinstance(size, bool) and size >= 0:
        return size
    try:
        shape = tuple(value.shape)
    except TypeError:
        return None
    total = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            return None
        total *= dim
    return total


def _format_array_placeholder(value: Any) -> str:
    try:
        shape: Any = tuple(value.shape)
    except TypeError:
        shape = getattr(value, "shape", "?")
    dtype = getattr(value, "dtype", "?")
    return f"<ndarray shape={shape} dtype={dtype}>"


def sanitize_json_value(value: Any, *, strip_keys: frozenset[str] = frozenset()) -> Any:
    """Recursively sanitize a value for strict JSON serialization."""
    if (
        value is None
        or isinstance(value, (str, int, bool))
        or (isinstance(value, float) and math.isfinite(value))
    ):
        return value
    if isinstance(value, float):
        return str(value)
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
            for item in sorted(
                value, key=lambda item: (type(item).__qualname__, str(item))
            )
        ]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        size = _array_size(value)
        if size is None or size > _MAX_INLINE_ARRAY_SIZE:
            return _format_array_placeholder(value)
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            try:
                return sanitize_json_value(tolist(), strip_keys=strip_keys)
            except Exception:
                return _format_array_placeholder(value)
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


def infer_image_media_type(data: bytes, *, fallback_name: str | None = None) -> str:
    """Infer MIME media type from image header magic bytes or filename suffix."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if fallback_name is not None:
        suffix = Path(fallback_name).suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if suffix == ".gif":
            return "image/gif"
        if suffix == ".webp":
            return "image/webp"
    return "image/png"


class ContextError(Exception):
    """Base exception for planner context errors."""


class ContextCapabilityError(ContextError):
    """Raised when a context strategy requires a higher backend capability."""


class InvalidRequestError(ContextError):
    """Raised when a model Request fails structural or pairing validation."""


class InputTokenBudgetExceeded(Exception):
    """Raised before a model request when estimated input tokens exceed budget."""

    def __init__(
        self,
        *,
        estimated_tokens: int,
        limit: int,
        partial_result: Any = None,
    ) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        self.partial_result = partial_result
        super().__init__(
            f"token_window_exceeded: estimated_input_tokens={estimated_tokens} "
            f"limit={limit}"
        )


Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class TextPart:
    """Plain text content part with an optional prompt-cache boundary marker."""

    text: str
    cache_boundary: bool = False


@dataclass(frozen=True)
class ImagePart:
    """Binary image content part with inferred MIME media type."""

    data: bytes
    media_type: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if not self.media_type and self.data:
            object.__setattr__(self, "media_type", infer_image_media_type(self.data))


@dataclass(frozen=True)
class ObservationSnapshot:
    """Full normalized state dict, serialized text, and camera images for one turn."""

    state: dict[str, Any] | None
    text: str = ""
    images: tuple[ImagePart, ...] = ()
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
class ToolCallPart:
    """Model-emitted tool invocation part with immutable arguments."""

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


@dataclass(frozen=True)
class ToolResultPart:
    """Host-provided tool execution result part paired to a ToolCallPart."""

    call_id: str
    name: str
    content: Any = None
    is_error: bool = False


Part = Union[TextPart, ImagePart, ToolCallPart, ToolResultPart]


@dataclass(frozen=True)
class Item:
    """Immutable conversation item containing a role and parts."""

    role: Role
    parts: tuple[Part, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parts, tuple):
            object.__setattr__(self, "parts", tuple(self.parts))


@dataclass
class CellRecord:
    """Recorded structured outcome of one Python cell executed in a stateless turn."""

    cell_id: int
    turn: int
    code: str
    epoch: int = 0
    namespace_reset: bool = False
    calls: tuple[dict[str, Any], ...] = ()
    act_range: tuple[int, int] | None = None
    elapsed_s: float = 0.0
    stop_reason: str = "completed"
    error: str | None = None
    finished: bool = False
    assistant_note: str | None = None


@dataclass(frozen=True)
class ToolCallRecord:
    """Recorded outcome of one operator tool call executed during a model turn."""

    turn: int
    tool_name: str
    arguments: dict[str, Any]
    result: Any
    is_error: bool = False


class HistoryStore:
    """In-memory store of executed cells with continuous ``act_range`` tracking."""

    def __init__(self) -> None:
        self._records: list[CellRecord] = []
        self._notes: list[tuple[int, str]] = []
        self._operator_tool_calls: list[ToolCallRecord] = []
        self._timeline: list[
            tuple[int, int, CellRecord | tuple[int, str] | ToolCallRecord]
        ] = []
        self._next_act_index: int = 0

    @property
    def notes(self) -> list[tuple[int, str]]:
        return list(self._notes)

    @property
    def cell_count(self) -> int:
        return len(self._records)

    @property
    def total_act_calls(self) -> int:
        return self._next_act_index

    @property
    def cells(self) -> tuple[CellRecord, ...]:
        """Return executed cell records as an immutable tuple."""
        return tuple(self._records)

    @property
    def tool_calls(self) -> tuple[ToolCallRecord, ...]:
        """Return operator tool call records as an immutable tuple."""
        return tuple(self._operator_tool_calls)

    @property
    def entries(self) -> tuple[CellRecord | tuple[int, str] | ToolCallRecord, ...]:
        """Return unified timeline entries ordered by turn and insertion order."""
        return tuple(
            item for _, _, item in sorted(self._timeline, key=lambda x: (x[0], x[1]))
        )

    @property
    def total_entries(self) -> int:
        """Return total number of timeline entries."""
        return len(self._timeline)

    def append_cell(self, record: CellRecord) -> None:
        """Record an executed Python cell and assign its continuous ``act_range``."""
        start = self._next_act_index
        end = start + len(record.calls)
        record.act_range = (start, end)
        self._next_act_index = end
        self._records.append(record)
        self._timeline.append((record.turn, len(self._timeline), record))

    def append_note(self, turn: int, note: str) -> None:
        """Record a no-code assistant note for a turn."""
        cleaned = note.strip()
        if not cleaned:
            return
        entry = (turn, cleaned)
        self._notes.append(entry)
        self._timeline.append((turn, len(self._timeline), entry))

    def append_operator_tool_call(self, record: ToolCallRecord) -> None:
        """Record an operator tool call so its outcome persists across turns."""
        self._operator_tool_calls.append(record)
        self._timeline.append((record.turn, len(self._timeline), record))
