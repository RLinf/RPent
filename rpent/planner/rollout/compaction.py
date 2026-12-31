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

"""Self-contained rollout request types, OpenAI wire helpers, and KV-cache prefix compaction."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, Protocol, Union, runtime_checkable

from rpent.utils.image import infer_image_media_type, read_image_shape

IMAGE_OMITTED = "[image omitted]"
IMAGE_PLACEHOLDER_PREFIX = "rpent-image://"
RETRY_FEEDBACK_PREFIX = "Validation feedback:\n"
_MAX_INLINE_ARRAY_SIZE = 64

Role = Literal["user", "assistant", "tool"]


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


@dataclass(frozen=True)
class TextPart:
    """Plain text content part."""

    text: str


@dataclass(frozen=True)
class ThinkingPart:
    """Model-emitted reasoning or thinking text part."""

    text: str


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


RolloutPart = Union[TextPart, ImagePart, ThinkingPart, ToolCallPart, ToolResultPart]


@dataclass(frozen=True)
class RolloutItem:
    """Immutable conversation item containing a role and rollout parts."""

    role: Role
    parts: tuple[RolloutPart, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parts, tuple):
            object.__setattr__(self, "parts", tuple(self.parts))


@dataclass(frozen=True)
class RolloutRequest:
    """Immutable rollout model request passed to compaction and wire encoders."""

    system: str
    items: tuple[RolloutItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))


@dataclass(frozen=True)
class TokenBudget:
    """Input token window budget for the current turn."""

    window: int


@runtime_checkable
class RolloutCompaction(Protocol):
    """Protocol for request-level compaction strategies used by :class:`RolloutPlanner`."""

    name: str

    def compact_request(
        self,
        request: RolloutRequest,
        *,
        budget: TokenBudget | int | None = None,
        current_tokens: int | None = None,
        force: bool = False,
    ) -> RolloutRequest | None:
        """Return a compacted request preserving tool-call pairing, or ``None`` if unchanged."""
        ...


def _append_openai_content_part(
    target: list[dict[str, Any]],
    part: TextPart | ImagePart,
    *,
    include_images: bool,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> None:
    if isinstance(part, TextPart):
        target.append({"type": "text", "text": part.text})
    elif include_images:
        if part.label:
            target.append({"type": "text", "text": f"[Image: {part.label}]"})
        if image_url_fn is not None:
            url = image_url_fn(part)
        else:
            media_type = part.media_type or infer_image_media_type(part.data)
            b64 = base64.b64encode(part.data).decode("ascii")
            url = f"data:{media_type};base64,{b64}"
        target.append({"type": "image_url", "image_url": {"url": url}})


def _collapse_openai_content(
    parts: list[dict[str, Any]], *, fallback: str | None = None
) -> str | list[dict[str, Any]] | None:
    if not parts:
        return fallback
    if len(parts) == 1 and parts[0]["type"] == "text":
        return str(parts[0]["text"])
    return parts


def item_to_openai_messages(
    item: RolloutItem,
    *,
    include_images: bool = True,
    include_tool_name: bool = True,
    prefix_tool_error: bool = True,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Convert one :class:`RolloutItem` into OpenAI Chat Completions wire dicts."""
    if item.role == "user":
        content_parts: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, (TextPart, ImagePart)):
                _append_openai_content_part(
                    content_parts,
                    part,
                    include_images=include_images,
                    image_url_fn=image_url_fn,
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in user item")
        content = _collapse_openai_content(
            content_parts,
            fallback="[images omitted]" if item.parts else "",
        )
        return ({"role": "user", "content": content},)

    if item.role == "assistant":
        texts: list[str] = []
        thinkings: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, TextPart):
                texts.append(part.text)
            elif isinstance(part, ThinkingPart):
                thinkings.append(part.text)
            elif isinstance(part, ToolCallPart):
                tool_calls.append(
                    {
                        "id": part.call_id,
                        "type": "function",
                        "function": {
                            "name": part.name,
                            "arguments": (
                                part.raw_arguments
                                if part.raw_arguments is not None
                                else dump_json_strict(dict(part.arguments))
                            ),
                        },
                    }
                )
            else:
                raise TypeError(
                    f"Unsupported part {type(part).__name__} in assistant item"
                )
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(texts) if texts else (None if tool_calls else ""),
        }
        if thinkings:
            msg["reasoning_content"] = "\n".join(thinkings)
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return (msg,)

    if item.role == "tool":
        wire: list[dict[str, Any]] = []
        extra_parts: list[dict[str, Any]] = []
        for part in item.parts:
            if isinstance(part, ToolResultPart):
                body = format_tool_result_content(part.content)
                if prefix_tool_error and part.is_error:
                    body = f"Error: {body}" if body else "Error"
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": part.call_id,
                    "content": body,
                }
                if include_tool_name:
                    tool_msg["name"] = part.name
                wire.append(tool_msg)
            elif isinstance(part, (TextPart, ImagePart)):
                _append_openai_content_part(
                    extra_parts,
                    part,
                    include_images=include_images,
                    image_url_fn=image_url_fn,
                )
            else:
                raise TypeError(f"Unsupported part {type(part).__name__} in tool item")
        if extra_parts:
            wire.append({"role": "user", "content": extra_parts})
        return tuple(wire)

    raise ValueError(f"Unsupported item role {item.role!r} in RolloutRequest")


def request_to_openai_messages(
    request: RolloutRequest,
    *,
    include_images: bool = True,
    include_tool_name: bool = True,
    prefix_tool_error: bool = True,
    image_url_fn: Callable[[ImagePart], str] | None = None,
) -> list[dict[str, Any]]:
    """Convert a :class:`RolloutRequest` into OpenAI Chat Completions ``messages`` dicts."""
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})

    deferred_user_parts: list[dict[str, Any]] = []

    def _flush_deferred() -> None:
        content = _collapse_openai_content(list(deferred_user_parts))
        if content is not None:
            messages.append({"role": "user", "content": content})
            deferred_user_parts.clear()

    for item in request.items:
        if item.role != "tool":
            _flush_deferred()
        rendered = item_to_openai_messages(
            item,
            include_images=include_images,
            include_tool_name=include_tool_name,
            prefix_tool_error=prefix_tool_error,
            image_url_fn=image_url_fn,
        )
        if item.role == "tool":
            for msg in rendered:
                if msg["role"] == "user":
                    deferred_user_parts.extend(msg["content"])
                else:
                    messages.append(msg)
        else:
            messages.extend(rendered)
    _flush_deferred()
    return messages


@dataclass(frozen=True)
class VisionTokenConfig:
    """Configurable patch-grid visual token estimator.

    Defaults match a 32x32 merged patch grid (``patch_size=16``, ``merge_size=2``,
    ``min_pixels=65_536``, ``max_pixels=16_777_216``). Pass a customized instance
    as ``count_image_tokens`` for other vision encoders.
    """

    patch_size: int = 16
    merge_size: int = 2
    min_pixels: int = 65_536
    max_pixels: int = 16_777_216
    fallback_tokens: int = 256

    def __post_init__(self) -> None:
        if (
            self.patch_size < 1
            or self.merge_size < 1
            or self.min_pixels < 1
            or self.max_pixels < self.min_pixels
            or self.fallback_tokens < 1
        ):
            raise ValueError("Invalid VisionTokenConfig parameters")

    @property
    def block_size(self) -> int:
        return self.patch_size * self.merge_size

    def __call__(self, png_bytes: bytes) -> int:
        return count_image_tokens(png_bytes, config=self)


DEFAULT_VISION_TOKENS = VisionTokenConfig()


def file_id_for(png_bytes: bytes) -> str:
    """Return a stable 6-character SHA-1 identifier for an image payload."""
    return hashlib.sha1(png_bytes).hexdigest()[:6]


def smart_resize_dimensions(
    height: int,
    width: int,
    *,
    factor: int = DEFAULT_VISION_TOKENS.block_size,
    min_pixels: int = DEFAULT_VISION_TOKENS.min_pixels,
    max_pixels: int = DEFAULT_VISION_TOKENS.max_pixels,
) -> tuple[int, int]:
    """Round ``(height, width)`` onto a merged-patch grid within pixel bounds."""
    if height <= 0 or width <= 0:
        return factor, factor
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def count_image_tokens_from_size(
    width: int,
    height: int,
    *,
    config: VisionTokenConfig = DEFAULT_VISION_TOKENS,
) -> int:
    """Return estimated merged-patch visual tokens for an image of ``(width, height)``."""
    block = config.block_size
    h_bar, w_bar = smart_resize_dimensions(
        height,
        width,
        factor=block,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    return (h_bar // block) * (w_bar // block)


def count_image_tokens(
    png_bytes: bytes,
    *,
    config: VisionTokenConfig = DEFAULT_VISION_TOKENS,
) -> int:
    """Return estimated merged-patch visual tokens for encoded image bytes."""
    shape = read_image_shape(png_bytes)
    if shape is None:
        return config.fallback_tokens
    height, width = shape
    return count_image_tokens_from_size(width, height, config=config)


def item_images(item: RolloutItem) -> tuple[bytes, ...]:
    """Return all binary image payloads carried by ``item`` in order."""
    return tuple(part.data for part in item.parts if isinstance(part, ImagePart))


def item_image_tokens(
    item: RolloutItem,
    counter: Callable[[bytes], int] | None = None,
) -> int:
    """Return total visual token count across all images in ``item``."""
    count = count_image_tokens if counter is None else counter
    return sum(count(part.data) for part in item.parts if isinstance(part, ImagePart))


def is_retry_item(item: RolloutItem) -> bool:
    """Return whether ``item`` represents validation retry feedback."""
    if item.role == "tool" and item.parts:
        return all(
            isinstance(part, ToolResultPart)
            and part.is_error
            and isinstance(part.content, str)
            and part.content.startswith(RETRY_FEEDBACK_PREFIX)
            for part in item.parts
        )
    return (
        item.role == "user"
        and len(item.parts) == 1
        and isinstance(item.parts[0], TextPart)
        and item.parts[0].text.startswith(RETRY_FEEDBACK_PREFIX)
    )


def placeholder_image_url(part: ImagePart) -> str:
    """Return a compact placeholder URL for token estimation and prefix matching."""
    fid = part.label or file_id_for(part.data)
    return f"{IMAGE_PLACEHOLDER_PREFIX}{fid}"


@dataclass(frozen=True)
class PrefixCompactionConfig:
    """Two-tier history compaction: prune old images/thinking first, then slide window."""

    max_messages: int | None = 80
    keep_messages: int = 6
    context_window: int | None = 262144
    max_fraction: float | None = 0.7
    max_tokens: int | None = None
    preserve_first_user_message: bool = True
    keep_recent_images: int = 2
    keep_recent_thinking: int = 2
    preserve_opening_images: bool = True

    def __post_init__(self) -> None:
        if (
            self.keep_messages < 1
            or min(self.keep_recent_images, self.keep_recent_thinking) < 0
        ):
            raise ValueError(
                "Compaction must retain at least one message and nonnegative image and thinking counts"
            )
        if any(
            value is not None and value < 1
            for value in (self.max_messages, self.max_tokens, self.context_window)
        ):
            raise ValueError("Compaction limits must be positive")
        if self.max_fraction is not None and not 0 < self.max_fraction <= 1:
            raise ValueError("max_fraction must be in (0, 1]")

    @property
    def token_trigger(self) -> int | None:
        if self.max_tokens is not None:
            return int(self.max_tokens)
        if self.max_fraction is not None and self.context_window is not None:
            return int(self.context_window * self.max_fraction)
        return None


DEFAULT_PREFIX_COMPACTION = PrefixCompactionConfig(
    max_messages=None,
    context_window=65_536,
    max_fraction=0.75,
    max_tokens=48_000,
)


def find_safe_cutoff(items: Sequence[RolloutItem], keep_messages: int) -> int:
    """Return earliest index >= 0 keeping at least ``keep_messages`` without splitting tool/retry pairs."""
    if keep_messages <= 0 or len(items) <= keep_messages:
        return 0
    cutoff = len(items) - keep_messages
    while cutoff > 0 and (items[cutoff].role == "tool" or is_retry_item(items[cutoff])):
        cutoff -= 1
    return cutoff


def _noop_image_url(_part: ImagePart) -> str:
    return ""


def _text_chunks(
    items: Sequence[RolloutItem],
    *,
    system: str | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> Iterator[str]:
    if tools:
        yield json.dumps(tools, ensure_ascii=False)
    if system:
        yield system
    for item in items:
        for wire in item_to_openai_messages(
            item,
            include_tool_name=False,
            prefix_tool_error=False,
            image_url_fn=_noop_image_url,
        ):
            content = wire.get("content")
            if isinstance(content, str):
                yield content
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        yield str(part.get("text", ""))
            if wire.get("reasoning_content"):
                yield wire["reasoning_content"]
            if wire.get("tool_calls"):
                yield json.dumps(wire["tool_calls"], ensure_ascii=False)


def estimate_openai_request_tokens(
    request: RolloutRequest,
    tools: Sequence[dict[str, Any]] | None = None,
    count_text: Callable[[str], int] | None = None,
    count_image_tokens_fn: Callable[[bytes], int] | None = None,
) -> int:
    """Estimate OpenAI Chat Completions prompt tokens for compaction triggers."""
    text = _text_chunks(request.items, system=request.system, tools=tools)
    tokens = (
        count_text("\n".join(text))
        if count_text
        else math.ceil(sum(map(len, text)) / 4)
    )
    return tokens + sum(
        item_image_tokens(item, count_image_tokens_fn) for item in request.items
    )


def next_prompt_tokens(
    request: RolloutRequest,
    tools: Sequence[dict[str, Any]],
    last_usage: int = 0,
    *,
    count_text: Callable[[str], int] | None = None,
    count_image_tokens_fn: Callable[[bytes], int] | None = None,
) -> int:
    """Add new observations to the last completed turn's measured token length."""
    items = request.items
    if last_usage and items:
        if items[-1].role == "user" and is_retry_item(items[-1]):
            end = len(items) - 1
        else:
            end = next(
                (
                    i
                    for i in range(len(items), 0, -1)
                    if items[i - 1].role == "assistant"
                ),
                0,
            )
        if end:
            results = items[end:]
            if count_text is not None:
                delta = count_text("\n".join(_text_chunks(results)))
            else:
                prefix = sum(
                    map(
                        len,
                        _text_chunks(items[:end], system=request.system, tools=tools),
                    )
                )
                added = sum(map(len, _text_chunks(results)))
                delta = math.ceil((prefix + added) / 4) - math.ceil(prefix / 4)
            return (
                last_usage
                + delta
                + sum(item_image_tokens(m, count_image_tokens_fn) for m in results)
            )
    return estimate_openai_request_tokens(
        request,
        tools,
        count_text=count_text,
        count_image_tokens_fn=count_image_tokens_fn,
    )


def _non_opening_image_count(
    items: Sequence[RolloutItem], preserve_opening: bool
) -> int:
    start = 1 if preserve_opening else 0
    return sum(
        1
        for i in range(start, len(items))
        if any(isinstance(part, ImagePart) for part in items[i].parts)
    )


def _prune_request_items(items: list[RolloutItem], cfg: PrefixCompactionConfig) -> bool:
    """Keep recent image observations and reasoning independently, newest first."""
    images, thinking = cfg.keep_recent_images, cfg.keep_recent_thinking
    changed = False
    for i in reversed(range(len(items))):
        item = items[i]
        has_images = any(isinstance(part, ImagePart) for part in item.parts)
        if has_images and (i or not cfg.preserve_opening_images):
            if images:
                images -= 1
                continue
            items[i] = RolloutItem(
                role=item.role,
                parts=tuple(
                    TextPart(IMAGE_OMITTED) if isinstance(part, ImagePart) else part
                    for part in item.parts
                ),
            )
            changed = True
        elif item.role == "assistant" and any(
            isinstance(part, ThinkingPart) for part in item.parts
        ):
            if thinking:
                thinking -= 1
                continue
            remaining = tuple(
                part for part in item.parts if not isinstance(part, ThinkingPart)
            )
            if remaining:
                items[i] = RolloutItem(role=item.role, parts=remaining)
                changed = True
            elif len(items) > 1:
                del items[i]
                changed = True
    return changed


class PrefixCompactionStrategy:
    """Request-level compaction pruning older images/thinking first, then sliding turns."""

    name: str = "prefix_compaction"

    def __init__(
        self,
        config: PrefixCompactionConfig = DEFAULT_PREFIX_COMPACTION,
        *,
        tools: Sequence[dict[str, Any]] = (),
        count_text: Callable[[str], int] | None = None,
        count_image_tokens_fn: Callable[[bytes], int] | None = None,
    ) -> None:
        self.config = config
        self.tools = tuple(tools)
        self.count_text = count_text
        self.count_image_tokens = count_image_tokens_fn

    def _budget_window(self, budget: TokenBudget | int | None) -> int | None:
        if budget is None:
            return None
        if isinstance(budget, TokenBudget):
            return budget.window
        return int(budget)

    def _token_limit(self, budget: TokenBudget | int | None) -> int | None:
        cfg_limit = self.config.token_trigger
        window = self._budget_window(budget)
        if window is None:
            return cfg_limit
        budget_limit = (
            int(window * self.config.max_fraction)
            if self.config.max_fraction is not None
            else window
        )
        return budget_limit if cfg_limit is None else min(cfg_limit, budget_limit)

    def compact_request(
        self,
        request: RolloutRequest,
        *,
        budget: TokenBudget | int | None = None,
        current_tokens: int | None = None,
        force: bool = False,
    ) -> RolloutRequest | None:
        """Compact ``request`` while preserving tool-call/retry pairing invariants."""
        cfg = self.config
        tools = self.tools or None
        text_counter = self.count_text
        image_counter = self.count_image_tokens
        limit = self._token_limit(budget)
        over_items = (
            cfg.max_messages is not None and len(request.items) > cfg.max_messages
        )
        estimated: int | None = None
        if force and current_tokens is None:
            estimated = estimate_openai_request_tokens(
                request, tools, text_counter, image_counter
            )
            budget_window = self._budget_window(budget)
            window = budget_window if budget_window is not None else cfg.context_window
            current_tokens = max(estimated, window) if window is not None else estimated
        elif current_tokens is None and limit is not None:
            estimated = estimate_openai_request_tokens(
                request, tools, text_counter, image_counter
            )
            current_tokens = estimated
        if not (force or over_items or (limit is not None and current_tokens > limit)):
            return None

        kept = list(request.items)
        changed = _prune_request_items(kept, cfg)
        # Tier-1 evaluation: accept in-place pruning before sliding messages if it
        # satisfies the token budget (or drops an image under force mode).
        if not over_items and (changed or (force and cfg.keep_recent_images > 1)):
            before: int | None = estimated
            images_before: int | None = None

            def _prune_outcome() -> tuple[RolloutRequest, int, bool, int]:
                # Measure token savings and whether any non-opening image was dropped.
                nonlocal before, images_before
                if before is None:
                    before = estimate_openai_request_tokens(
                        request, tools, text_counter, image_counter
                    )
                if images_before is None:
                    images_before = _non_opening_image_count(
                        request.items, cfg.preserve_opening_images
                    )
                cand = RolloutRequest(system=request.system, items=tuple(kept))
                delta = max(
                    0,
                    before
                    - estimate_openai_request_tokens(
                        cand, tools, text_counter, image_counter
                    ),
                )
                images_after = _non_opening_image_count(
                    kept, cfg.preserve_opening_images
                )
                dropped_image = images_after < images_before
                return cand, delta, dropped_image, images_after

            def _can_return(saved: int, dropped_image: bool, images_after: int) -> bool:
                # Normal mode only needs to fit the limit; force mode requires real
                # savings and prefers dropping at least one image when relaxation is
                # still possible (never below one retained non-opening image).
                if not force:
                    return (
                        limit is None
                        or current_tokens is None
                        or current_tokens - saved <= limit
                    )
                if saved <= 0:
                    return False
                if (
                    limit is not None
                    and current_tokens is not None
                    and current_tokens > limit
                ):
                    return current_tokens - saved <= limit
                can_relax_images = cfg.keep_recent_images > 1 and images_after > 1
                return dropped_image or not can_relax_images

            if changed:
                candidate, saved, dropped_image, images_after = _prune_outcome()
                if _can_return(saved, dropped_image, images_after):
                    return candidate

            # Force fallback: step down image retention (floor 1) against `kept`
            # until the acceptance contract holds or no more images can be dropped.
            if force and cfg.keep_recent_images > 1:
                for relaxed_keep in range(cfg.keep_recent_images - 1, 0, -1):
                    relaxed_cfg = replace(cfg, keep_recent_images=relaxed_keep)
                    if _prune_request_items(kept, relaxed_cfg):
                        changed = True
                        candidate, saved, dropped_image, images_after = _prune_outcome()
                        if _can_return(saved, dropped_image, images_after):
                            return candidate

        cutoff = find_safe_cutoff(kept, cfg.keep_messages)
        start = (
            1
            if cfg.preserve_first_user_message and kept and kept[0].role == "user"
            else 0
        )
        del kept[start:cutoff]
        if not changed and len(kept) == len(request.items):
            return None
        return RolloutRequest(system=request.system, items=tuple(kept))
