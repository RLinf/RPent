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

"""KV-cache-friendly prefix compaction and visual token estimation for ``Request``."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rpent.planner.context.adapters import item_to_openai_messages
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    MessageContext,
    Request,
    TokenBudget,
)
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ThinkingPart,
    ToolResultPart,
)

IMAGE_OMITTED = "[image omitted]"
IMAGE_PLACEHOLDER_PREFIX = "rpent-image://"
RETRY_FEEDBACK_PREFIX = "Validation feedback:\n"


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
    if (
        len(png_bytes) >= 24
        and png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        and png_bytes[12:16] == b"IHDR"
    ):
        width, height = struct.unpack_from(">II", png_bytes, 16)
        return count_image_tokens_from_size(width, height, config=config)
    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as img:
            width, height = img.size
    except (ImportError, ValueError, OSError):
        return config.fallback_tokens
    return count_image_tokens_from_size(width, height, config=config)


def item_images(item: Item) -> tuple[bytes, ...]:
    """Return all binary image payloads carried by ``item`` in order."""
    return tuple(part.data for part in item.parts if isinstance(part, ImagePart))


def item_image_tokens(
    item: Item,
    counter: Callable[[bytes], int] | None = None,
) -> int:
    """Return total visual token count across all images in ``item``."""
    count = count_image_tokens if counter is None else counter
    return sum(count(part.data) for part in item.parts if isinstance(part, ImagePart))


def is_retry_item(item: Item) -> bool:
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

    def resolve_token_limit(self, window: int | None = None) -> int | None:
        """Return the effective token compaction trigger for ``window`` or ``context_window``."""
        effective_window = self.context_window if window is None else window
        frac_limit = (
            int(effective_window * self.max_fraction)
            if effective_window is not None and self.max_fraction is not None
            else None
        )
        if self.max_tokens is not None and frac_limit is not None:
            return min(int(self.max_tokens), frac_limit)
        if self.max_tokens is not None:
            return int(self.max_tokens)
        return frac_limit

    @property
    def token_trigger(self) -> int | None:
        return self.resolve_token_limit(None)


DEFAULT_PREFIX_COMPACTION = PrefixCompactionConfig(
    max_messages=None,
    context_window=64_000,
    max_fraction=0.75,
    max_tokens=None,
)


def find_safe_cutoff(items: Sequence[Item], keep_messages: int) -> int:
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
    items: Sequence[Item],
    *,
    system: str | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> Iterator[str]:
    if tools:
        yield json.dumps(
            [dict(tool) if not isinstance(tool, dict) else tool for tool in tools],
            ensure_ascii=False,
        )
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
    request: Request,
    tools: Sequence[Mapping[str, Any]] | None = None,
    count_text: Callable[[str], int] | None = None,
    count_image_tokens_fn: Callable[[bytes], int] | None = None,
) -> int:
    """Estimate OpenAI Chat Completions prompt tokens for compaction triggers.

    Unlike :func:`rpent.planner.context.strategy.estimate_request_tokens` (which
    uses a fixed per-image allowance and omits tool schemas), this accounts for
    serialized ``tools`` JSON and patch-grid visual tokens and pairs with
    :func:`next_prompt_tokens` for incremental usage tracking.
    """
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
    request: Request,
    tools: Sequence[Mapping[str, Any]],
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


def _prune_request_items(
    items: list[Item],
    cfg: PrefixCompactionConfig,
    *,
    preserve_opening_images: bool | None = None,
    keep_recent_images: int | None = None,
    keep_recent_thinking: int | None = None,
) -> bool:
    """Keep recent image observations and reasoning independently, newest first."""
    eff_preserve_opening = (
        cfg.preserve_opening_images
        if preserve_opening_images is None
        else preserve_opening_images
    )
    images = (
        cfg.keep_recent_images if keep_recent_images is None else keep_recent_images
    )
    thinking = (
        cfg.keep_recent_thinking
        if keep_recent_thinking is None
        else keep_recent_thinking
    )
    changed = False
    for i in reversed(range(len(items))):
        item = items[i]
        has_images = any(isinstance(part, ImagePart) for part in item.parts)
        if has_images and (i > 0 or not eff_preserve_opening):
            if images == 0:
                items[i] = Item(
                    role=item.role,
                    parts=tuple(
                        TextPart(IMAGE_OMITTED) if isinstance(part, ImagePart) else part
                        for part in item.parts
                    ),
                )
                changed = True
            else:
                images -= 1
                continue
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
                items[i] = Item(role=item.role, parts=remaining)
                changed = True
            elif len(items) > 1:
                del items[i]
                changed = True
    return changed


class PrefixCompactionStrategy(BaseContextStrategy[MessageContext]):
    """Message-sourced compaction strategy pruning older images/thinking, then sliding turns."""

    name: str = "prefix_compaction"

    def __init__(
        self,
        config: PrefixCompactionConfig = DEFAULT_PREFIX_COMPACTION,
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        count_text: Callable[[str], int] | None = None,
        count_image_tokens_fn: Callable[[bytes], int] | None = None,
    ) -> None:
        self.config = config
        self.tools = tuple(tools)
        self.count_text = count_text
        self.count_image_tokens = count_image_tokens_fn

    def _token_limit(self, budget: TokenBudget | None) -> int | None:
        return self.config.resolve_token_limit(
            None if budget is None else budget.window
        )

    def build_request(self, ctx: MessageContext) -> Request:
        """Build a compacted ``Request`` from ``ctx.request`` while preserving pairing invariants."""
        request = ctx.request
        raw_items = request.items
        if not raw_items:
            return request

        cfg = self.config
        tools = ctx.tools if ctx.tools else (self.tools or None)
        text_counter = (
            self.count_text if self.count_text is not None else ctx.count_text
        )
        image_counter = (
            self.count_image_tokens
            if self.count_image_tokens is not None
            else ctx.count_image_tokens
        )
        budget = ctx.budget
        current_tokens = ctx.current_tokens
        force = ctx.force_compact
        limit = self._token_limit(budget)
        over_items = cfg.max_messages is not None and len(raw_items) > cfg.max_messages

        base_chunks = tuple(_text_chunks((), system=request.system, tools=tools))
        base_chars = sum(map(len, base_chunks))
        item_cache: dict[int, tuple[Item, tuple[str, ...], int, int]] = {}

        def _item_metrics(item: Item) -> tuple[tuple[str, ...], int, int]:
            key = id(item)
            cached = item_cache.get(key)
            if cached is not None and cached[0] is item:
                return cached[1], cached[2], cached[3]
            chunks = tuple(_text_chunks((item,)))
            chars = sum(map(len, chunks))
            img_tokens = item_image_tokens(item, image_counter)
            item_cache[key] = (item, chunks, chars, img_tokens)
            return chunks, chars, img_tokens

        def _estimate(seq: Sequence[Item]) -> int:
            if text_counter is not None:
                parts = list(base_chunks)
                img_tokens = 0
                for item in seq:
                    chunks, _, item_imgs = _item_metrics(item)
                    parts.extend(chunks)
                    img_tokens += item_imgs
                return text_counter("\n".join(parts)) + img_tokens
            total_chars = base_chars
            img_tokens = 0
            for item in seq:
                _, chars, item_imgs = _item_metrics(item)
                total_chars += chars
                img_tokens += item_imgs
            return math.ceil(total_chars / 4) + img_tokens

        estimated: int | None = None

        def _before() -> int:
            nonlocal estimated
            if estimated is None:
                estimated = _estimate(raw_items)
            return estimated

        if force and current_tokens is None:
            window = budget.window if budget is not None else cfg.context_window
            current_tokens = max(_before(), window) if window is not None else _before()
        elif current_tokens is None and limit is not None:
            current_tokens = _before()

        if not (
            force
            or over_items
            or (
                limit is not None
                and current_tokens is not None
                and current_tokens > limit
            )
        ):
            return request

        kept = list(raw_items)
        changed = _prune_request_items(kept, cfg)
        net_saved = 0
        if changed:
            net_saved = _before() - _estimate(kept)
            if net_saved <= 0:
                kept = list(raw_items)
                changed = False
                net_saved = 0
            elif not over_items and (
                limit is None
                or current_tokens is None
                or current_tokens - net_saved <= limit
            ):
                return Request(system=request.system, items=tuple(kept))

        cutoff = find_safe_cutoff(kept, cfg.keep_messages)
        start = (
            1
            if cfg.preserve_first_user_message and kept and kept[0].role == "user"
            else 0
        )
        if cutoff > start:
            del kept[start:cutoff]
            net_saved = _before() - _estimate(kept)

        still_over = (
            limit is not None
            and current_tokens is not None
            and current_tokens - net_saved > limit
        )
        if force and (net_saved <= 0 or still_over):
            before_emergency = list(kept)
            emergency_changed = _prune_request_items(
                kept,
                cfg,
                preserve_opening_images=False,
                keep_recent_images=0,
                keep_recent_thinking=0,
            )
            if emergency_changed:
                candidate_saved = _before() - _estimate(kept)
                if candidate_saved <= net_saved:
                    kept = before_emergency
                else:
                    changed = True
                    net_saved = candidate_saved

        if net_saved < 0:
            return request
        if net_saved == 0 and (force or not over_items or len(kept) >= len(raw_items)):
            return request
        if not changed and len(kept) == len(raw_items):
            return request

        return Request(system=request.system, items=tuple(kept))
