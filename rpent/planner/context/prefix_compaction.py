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
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rpent.planner.context.adapters import item_to_openai_messages
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Request,
    TurnContext,
)
from rpent.planner.context.types import (
    ImagePart,
    Item,
    TextPart,
    ThinkingPart,
    ToolResultPart,
    dump_json_strict,
)
from rpent.utils.image import read_image_shape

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
    shape = read_image_shape(png_bytes)
    if shape is None:
        return config.fallback_tokens
    height, width = shape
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


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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
        if not _is_strict_int(self.keep_messages) or self.keep_messages < 1:
            raise ValueError("keep_messages must be a positive integer")
        for field_name, val in (
            ("keep_recent_images", self.keep_recent_images),
            ("keep_recent_thinking", self.keep_recent_thinking),
        ):
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        for field_name, val in (
            ("max_messages", self.max_messages),
            ("max_tokens", self.max_tokens),
            ("context_window", self.context_window),
        ):
            if val is not None and (not _is_strict_int(val) or val < 1):
                raise ValueError(f"{field_name} must be a positive integer or None")
        if self.max_fraction is not None and (
            isinstance(self.max_fraction, bool)
            or not isinstance(self.max_fraction, (int, float))
            or not math.isfinite(self.max_fraction)
            or not 0 < self.max_fraction <= 1
        ):
            raise ValueError("max_fraction must be a finite number in (0, 1]")

    def resolve_token_limit(self, window: int | None = None) -> int | None:
        """Resolve the effective compaction token limit for ``window``."""
        eff_window = self.context_window if window is None else window
        frac_limit = (
            max(1, int(eff_window * self.max_fraction))
            if eff_window is not None and self.max_fraction is not None
            else None
        )
        if frac_limit is not None and self.max_tokens is not None:
            return min(frac_limit, self.max_tokens)
        return frac_limit if frac_limit is not None else self.max_tokens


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
        yield dump_json_strict(list(tools))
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


def request_token_size(
    request: Request,
    tools: Sequence[Mapping[str, Any]] | None = None,
    count_text: Callable[[str], int] | None = None,
    count_image_tokens_fn: Callable[[bytes], int] | None = None,
) -> tuple[int, int]:
    """Return ``(tokens, total_chars)`` for token-budget and tie-break comparisons.

    ``total_chars`` is populated only when ``count_text is None``; otherwise ``0``.
    """
    text = _text_chunks(request.items, system=request.system, tools=tools)
    if count_text is not None:
        tokens = count_text("\n".join(text))
        total_chars = 0
    else:
        total_chars = sum(map(len, text))
        tokens = math.ceil(total_chars / 4)
    image_tokens = sum(
        item_image_tokens(item, count_image_tokens_fn) for item in request.items
    )
    return tokens + image_tokens, total_chars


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
    return request_token_size(
        request,
        tools=tools,
        count_text=count_text,
        count_image_tokens_fn=count_image_tokens_fn,
    )[0]


def next_prompt_tokens(
    request: Request,
    tools: Sequence[Mapping[str, Any]],
    last_usage: int = 0,
    *,
    anchor_items: int | None = None,
    count_text: Callable[[str], int] | None = None,
    count_image_tokens_fn: Callable[[bytes], int] | None = None,
) -> int:
    """Add new observations to the last completed turn's measured token length."""
    items = request.items
    if last_usage and items:
        has_valid_anchor = anchor_items is not None and 0 <= anchor_items <= len(items)
        if has_valid_anchor:
            assert anchor_items is not None
            end = anchor_items
            if end == len(items):
                return last_usage
        elif items[-1].role == "user" and is_retry_item(items[-1]):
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
        if end or has_valid_anchor:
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
    *,
    keep_recent_images: int,
    keep_recent_thinking: int,
    preserve_opening_images: bool,
) -> bool:
    """Keep recent image observations and reasoning independently, newest first."""
    images = keep_recent_images
    thinking = keep_recent_thinking
    changed = False
    for i in reversed(range(len(items))):
        item = items[i]
        has_images = any(isinstance(part, ImagePart) for part in item.parts)
        if has_images and (i or not preserve_opening_images):
            if images:
                images -= 1
                continue
            items[i] = Item(
                role=item.role,
                parts=tuple(
                    TextPart(IMAGE_OMITTED) if isinstance(part, ImagePart) else part
                    for part in item.parts
                ),
                turn=item.turn,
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
                items[i] = Item(role=item.role, parts=remaining, turn=item.turn)
                changed = True
            elif len(items) > 1:
                del items[i]
                changed = True
    return changed


class PrefixCompactionStrategy(BaseContextStrategy):
    """History strategy pruning older images/thinking first, then sliding turns."""

    name: str = "prefix_compaction"
    persist_history: ClassVar[bool] = True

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

    def token_counters(
        self,
    ) -> tuple[Callable[[str], int] | None, Callable[[bytes], int] | None]:
        """Return configured text and image token-counting callbacks."""
        return self.count_text, self.count_image_tokens

    def default_tools(self) -> tuple[Mapping[str, Any], ...] | None:
        """Return default tool schemas owned by this strategy, if any."""
        return self.tools or None

    def build_request(self, ctx: TurnContext) -> Request:
        """Build a compacted ``Request`` while preserving tool-call/retry pairing."""
        request = Request(system=ctx.system_prompt, items=ctx.items)
        raw_items = request.items
        if not raw_items:
            return request
        if not ctx.force_compact and len(raw_items) <= 1:
            return request

        cfg = self.config
        tools = (self.tools or None) if ctx.tools is None else (ctx.tools or None)
        text_counter = ctx.count_text if ctx.count_text is not None else self.count_text
        image_counter = (
            ctx.count_image_tokens
            if ctx.count_image_tokens is not None
            else self.count_image_tokens
        )
        window = ctx.budget.window if ctx.budget is not None else None
        limit = cfg.resolve_token_limit(window)
        force = ctx.force_compact
        current_tokens = ctx.current_tokens
        over_items = cfg.max_messages is not None and len(raw_items) > cfg.max_messages

        base_chars = 0
        if text_counter is None:
            if tools:
                base_chars += len(dump_json_strict(list(tools)))
            if request.system:
                base_chars += len(request.system)
        item_cache: dict[int, tuple[Item, int, int]] = {}

        def _item_size(item: Item) -> tuple[int, int]:
            cached = item_cache.get(id(item))
            if cached is not None and cached[0] is item:
                return cached[1], cached[2]
            chars = sum(map(len, _text_chunks((item,))))
            img_tokens = item_image_tokens(item, image_counter)
            item_cache[id(item)] = (item, chars, img_tokens)
            return chars, img_tokens

        def _estimate_key(seq: Sequence[Item]) -> tuple[int, int]:
            if text_counter is not None:
                return request_token_size(
                    Request(system=request.system, items=tuple(seq)),
                    tools,
                    text_counter,
                    image_counter,
                )
            total_chars = base_chars
            total_img_tokens = 0
            for item in seq:
                chars, img_tokens = _item_size(item)
                total_chars += chars
                total_img_tokens += img_tokens
            return math.ceil(total_chars / 4) + total_img_tokens, total_chars

        before_key: tuple[int, int] | None = None

        def _get_before_key() -> tuple[int, int]:
            nonlocal before_key
            if before_key is None:
                before_key = _estimate_key(raw_items)
            return before_key

        if force and current_tokens is None:
            est_tokens = _get_before_key()[0]
            eff_window = window if window is not None else cfg.context_window
            current_tokens = (
                max(est_tokens, eff_window) if eff_window is not None else est_tokens
            )
        elif current_tokens is None and limit is not None:
            current_tokens = _get_before_key()[0]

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

        b_key = _get_before_key()
        kept = list(raw_items)
        changed = _prune_request_items(
            kept,
            keep_recent_images=cfg.keep_recent_images,
            keep_recent_thinking=cfg.keep_recent_thinking,
            preserve_opening_images=cfg.preserve_opening_images,
        )
        current_key = _estimate_key(kept) if changed else b_key

        if changed and current_key < b_key and not over_items:
            net_saved = b_key[0] - current_key[0]
            within_limit = (
                limit is None
                or current_tokens is None
                or current_tokens - net_saved <= limit
            )
            if within_limit:
                return Request(system=request.system, items=tuple(kept))
        elif changed and current_key >= b_key:
            # Avoid retaining bloated placeholders when Tier-1 did not shrink.
            kept = list(raw_items)
            current_key = b_key

        cutoff = find_safe_cutoff(kept, cfg.keep_messages)
        start = (
            1
            if cfg.preserve_first_user_message and kept and kept[0].role == "user"
            else 0
        )
        if start < cutoff:
            slid = kept[:start] + kept[cutoff:]
            slid_key = _estimate_key(slid)
            if slid_key < current_key or over_items:
                kept = slid
                current_key = slid_key

        net_saved = b_key[0] - current_key[0]
        still_over = (
            limit is not None
            and current_tokens is not None
            and current_tokens - net_saved > limit
        )
        step1_ran = False
        if force and (current_key >= b_key or still_over):
            # Step 1: prune remaining thinking while preserving configured images.
            cand_thinking = list(kept)
            if _prune_request_items(
                cand_thinking,
                keep_recent_images=cfg.keep_recent_images,
                keep_recent_thinking=0,
                preserve_opening_images=cfg.preserve_opening_images,
            ):
                cand_key = _estimate_key(cand_thinking)
                if cand_key < current_key:
                    kept = cand_thinking
                    current_key = cand_key
                    step1_ran = True
                    net_saved = b_key[0] - current_key[0]
                    still_over = (
                        limit is not None
                        and current_tokens is not None
                        and current_tokens - net_saved > limit
                    )

            # Step 2: only if still not shrunk or still over limit, prune remaining images.
            if current_key >= b_key or still_over:
                cand_images = list(kept)
                if _prune_request_items(
                    cand_images,
                    keep_recent_images=0,
                    keep_recent_thinking=0 if step1_ran else cfg.keep_recent_thinking,
                    preserve_opening_images=False,
                ):
                    cand_key = _estimate_key(cand_images)
                    if cand_key < current_key:
                        kept = cand_images
                        current_key = cand_key

        if current_key[0] > b_key[0]:
            return request
        if current_key >= b_key and (
            force or not over_items or len(kept) >= len(raw_items)
        ):
            return request
        result_items = tuple(kept)
        if result_items == raw_items:
            return request
        return Request(system=request.system, items=result_items)
