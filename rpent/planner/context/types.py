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
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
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


def format_tool_result_content(content: Any) -> str:
    """Serialize a ``ToolResultPart.content`` value to text without mutating it."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return dump_json_strict(content)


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
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/png")
    return "image/png"


class ContextError(Exception):
    """Base exception for planner context errors."""


class InvalidRequestError(ContextError):
    """Raised when a model Request fails structural or pairing validation."""


class InputTokenBudgetExceeded(ContextError):
    """Raised before a model request when estimated input tokens exceed budget."""

    def __init__(
        self,
        *,
        estimated_tokens: int,
        limit: int,
    ) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        super().__init__(
            f"token_window_exceeded: estimated_input_tokens={estimated_tokens} "
            f"limit={limit}"
        )


Role = Literal["user", "assistant", "tool"]


@dataclass(frozen=True)
class TextPart:
    """Plain text content part with an optional prompt-cache boundary marker."""

    text: str
    cache_boundary: bool = False


class FrozenMapping(Mapping[str, Any]):
    """Immutable, hashable, picklable mapping for frozen part metadata."""

    __slots__ = ("_data", "_hash")

    def __init__(
        self, data: Mapping[str, Any] | Iterable[tuple[str, Any]] = ()
    ) -> None:
        items = data.items() if isinstance(data, Mapping) else data
        self._data: dict[str, Any] = {k: _freeze_value(v) for k, v in items}
        self._hash: int | None = None

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenMapping({self._data!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenMapping):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == other
        return NotImplemented

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._data.items()))
        return self._hash

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenMapping:
        return self

    def __reduce__(self) -> tuple[type[FrozenMapping], tuple[dict[str, Any]]]:
        return (type(self), (self._data,))


def _freeze_value(value: Any) -> Any:
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(item) for item in value)
    return deepcopy(value)


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    if isinstance(value, frozenset):
        return {_thaw_value(item) for item in value}
    return deepcopy(value)


@dataclass(frozen=True)
class ThinkingPart:
    """Model-emitted reasoning or thinking text part with optional signature/metadata."""

    text: str = ""
    signature: str | None = None
    id: str | None = None
    provider_name: str | None = None
    provider_details: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.provider_details is not None:
            if not isinstance(self.provider_details, Mapping):
                raise TypeError(
                    "ThinkingPart.provider_details must be a Mapping or None"
                )
            object.__setattr__(
                self,
                "provider_details",
                _freeze_value(self.provider_details),
            )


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
    """Model-emitted tool invocation part with immutable arguments.

    When ``raw_arguments`` is provided, adapters preserve that verbatim JSON
    string on the wire so multi-turn prompt prefixes and KV caches stay intact.
    """

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


@dataclass(frozen=True)
class ToolResultPart:
    """Host-provided tool execution result part paired to a ToolCallPart."""

    call_id: str
    name: str
    content: Any = None
    is_error: bool = False


Part = Union[TextPart, ImagePart, ThinkingPart, ToolCallPart, ToolResultPart]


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
    calls: tuple[dict[str, Any], ...] = ()
    act_range: tuple[int, int] | None = None
    elapsed_s: float = 0.0
    stop_reason: str = "completed"
    error: str | None = None
    finished: bool = False
    assistant_note: str | None = None
    thinking_parts: tuple[ThinkingPart, ...] = ()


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
