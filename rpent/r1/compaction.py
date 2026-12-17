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


"""Select visible R1 messages without modifying the input sequence."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from rpent.r1.messages import LogicalMessage


@dataclass(frozen=True)
class CompactionConfig:
    """History compaction settings supporting ``base`` sliding window and ``dynamic`` pruning."""

    max_messages: int | None = 80
    keep_messages: int = 6
    context_window: int | None = 262144
    max_fraction: float | None = 0.7
    max_tokens: int | None = None
    preserve_first_user_message: bool = True
    strategy: Literal["base", "dynamic"] = "base"
    keep_recent_images: int = 2
    keep_recent_thinking: int = 2
    preserve_opening_images: bool = True

    def __post_init__(self) -> None:
        if self.strategy not in ("base", "dynamic"):
            raise ValueError(f"Unsupported compaction strategy: {self.strategy!r}")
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


R1_CONTEXT = CompactionConfig(
    strategy="dynamic",
    max_messages=None,
    context_window=65_536,
    max_fraction=0.75,
    max_tokens=48_000,
)


def context_overflow(body: object) -> bool:
    """Only retry a rejected context budget, never arbitrary bad requests."""
    text = str(body).lower()
    return any(
        marker in text
        for marker in (
            "context_length_exceeded",
            "minimum_output_tokens",
            "maximum context length",
        )
    )


def find_safe_cutoff(messages: Sequence[LogicalMessage], keep_messages: int) -> int:
    """Return earliest index >= 0 keeping at least ``keep_messages`` without splitting tool/retry pairs."""
    if keep_messages <= 0 or len(messages) <= keep_messages:
        return 0
    cutoff = len(messages) - keep_messages
    # Receipts and retry feedback follow their owning response. IDs can repeat
    # on the next turn, so looking them up globally can orphan an older batch.
    while cutoff > 0 and messages[cutoff].kind in ("tool", "retry"):
        cutoff -= 1
    return cutoff


def _text_chunks(
    messages: Sequence[LogicalMessage],
    tools: Sequence[dict[str, Any]] | None = None,
) -> Iterator[str]:
    if tools:
        yield json.dumps(tools, ensure_ascii=False)
    for msg in messages:
        for item in msg.wire:
            content = item.get("content")
            if isinstance(content, str):
                yield content
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        yield str(part.get("text", ""))
            if item.get("reasoning_content"):
                yield item["reasoning_content"]
            if item.get("tool_calls"):
                yield json.dumps(item["tool_calls"], ensure_ascii=False)


def estimate_logical_tokens(
    messages: Sequence[LogicalMessage],
    tools: Sequence[dict[str, Any]] | None = None,
    count_text: Callable[[str], int] | None = None,
) -> int:
    """Estimate the Qwen prompt, counting merged image patches separately."""
    text = _text_chunks(messages, tools)
    tokens = (
        count_text("\n".join(text))
        if count_text
        else math.ceil(sum(map(len, text)) / 4)
    )
    return tokens + sum(m.image_tokens for m in messages)


def next_prompt_tokens(
    messages: Sequence[LogicalMessage],
    tools: Sequence[dict[str, Any]],
    last_usage: int = 0,
) -> int:
    """Add the new observations to the last completed turn's measured length."""
    if last_usage:
        for end in range(len(messages), 0, -1):
            if messages[end - 1].kind == "assistant":
                # Round before subtracting so a one-token delta at the boundary
                # cannot trigger compaction early. Usage already includes old images.
                prefix = sum(map(len, _text_chunks(messages[:end], tools)))
                results = messages[end:]
                added = sum(map(len, _text_chunks(results)))
                delta = math.ceil((prefix + added) / 4) - math.ceil(prefix / 4)
                return last_usage + delta + sum(m.image_tokens for m in results)
    return estimate_logical_tokens(messages, tools)


def _prune(messages: list[LogicalMessage], cfg: CompactionConfig) -> bool:
    """Keep recent image observations and reasoning independently, newest first."""
    images, thinking = cfg.keep_recent_images, cfg.keep_recent_thinking
    changed = False
    for i in reversed(range(len(messages))):
        msg = messages[i]
        if msg.images and (i or not cfg.preserve_opening_images):
            if images:
                images -= 1
                continue
            messages[i] = replace(msg, wire=msg.image_wire(inline=False), images=())
            changed = True
        elif (
            i
            and msg.kind == "assistant"
            and any(w.get("reasoning_content") for w in msg.wire)
        ):
            if thinking:
                thinking -= 1
                continue
            wire = tuple(
                {k: v for k, v in item.items() if k != "reasoning_content"}
                for item in msg.wire
            )
            messages[i] = replace(msg, wire=wire)
            changed = True
    return changed


def compact_history(
    messages: Sequence[LogicalMessage],
    cfg: CompactionConfig,
    *,
    current_tokens: int | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    count_text: Callable[[str], int] | None = None,
    force: bool = False,
) -> list[LogicalMessage] | None:
    """Return the compacted history, or None if the prompt is unchanged."""
    limit = cfg.token_trigger
    over_messages = cfg.max_messages is not None and len(messages) > cfg.max_messages
    # A server rejection is stronger evidence than a local length estimate.
    if force and current_tokens is None:
        current_tokens = cfg.context_window
    if current_tokens is None and limit is not None:
        current_tokens = estimate_logical_tokens(messages, tools, count_text)
    if not (force or over_messages or (limit is not None and current_tokens > limit)):
        return None

    kept = list(messages)
    changed = cfg.strategy == "dynamic" and _prune(kept, cfg)
    if changed and not over_messages:
        before = estimate_logical_tokens(messages, tools, count_text)
        after = estimate_logical_tokens(kept, tools, count_text)
        saved = max(0, before - after)
        if (limit is None or current_tokens - saved <= limit) and (not force or saved):
            return kept

    cutoff = find_safe_cutoff(messages, cfg.keep_messages)
    del kept[int(cfg.preserve_first_user_message) : cutoff]
    return kept if changed or len(kept) < len(messages) else None
