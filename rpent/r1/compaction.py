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


"""Select visible R1 messages without mutating the recorded trajectory."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from rpent.r1.messages import LogicalMessage


@dataclass(frozen=True)
class R1Context:
    """Limits for pruning observations and reasoning before a model request."""

    context_window: int = 65_536
    max_tokens: int = 48_000
    keep_messages: int = 10
    keep_recent_images: int = 4
    keep_recent_thinking: int = 4

    def __post_init__(self) -> None:
        if not 0 < self.max_tokens <= self.context_window:
            raise ValueError("max_tokens must fit in the context window")
        if (
            self.keep_messages < 1
            or min(self.keep_recent_images, self.keep_recent_thinking) < 0
        ):
            raise ValueError(
                "Keep at least one message and nonnegative image and thinking counts"
            )


R1_CONTEXT = R1Context()
IMAGE_OMITTED = "[image omitted]"


def estimate_logical_tokens(
    messages: Sequence[LogicalMessage],
    tools: Sequence[dict[str, Any]] | None = None,
) -> int:
    """Estimate the Qwen prompt, counting merged image patches separately."""
    text = [json.dumps(tools, ensure_ascii=False)] if tools else []
    for msg in messages:
        for item in msg.wire:
            content = item.get("content")
            if isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):
                text.extend(
                    str(p.get("text", "")) for p in content if p.get("type") == "text"
                )
            if item.get("reasoning_content"):
                text.append(item["reasoning_content"])
            if item.get("tool_calls"):
                text.append(json.dumps(item["tool_calls"], ensure_ascii=False))
    tokens = math.ceil(sum(map(len, text)) / 4)
    return tokens + sum(m.image_tokens for m in messages)


def next_prompt_tokens(
    messages: Sequence[LogicalMessage],
    tools: Sequence[dict[str, Any]],
    last_usage: int = 0,
) -> int:
    """Add the new observations to the last completed turn's measured length."""
    estimate = estimate_logical_tokens(messages, tools)
    if last_usage:
        for end in range(len(messages), 0, -1):
            if messages[end - 1].kind == "assistant":
                previous = estimate_logical_tokens(messages[:end], tools)
                return last_usage + max(0, estimate - previous)
    return estimate


def _prune(messages: list[LogicalMessage], cfg: R1Context) -> bool:
    """Keep recent image observations and reasoning independently, newest first."""
    images, thinking = cfg.keep_recent_images, cfg.keep_recent_thinking
    changed = False
    for i in range(len(messages) - 1, 0, -1):
        msg = messages[i]
        if msg.images:
            if images:
                images -= 1
                continue
            wire = []
            for item in msg.wire:
                if isinstance(item.get("content"), list):
                    content = [
                        {"type": "text", "text": IMAGE_OMITTED}
                        if part.get("type") == "image_url"
                        else part
                        for part in item["content"]
                    ]
                    item = {**item, "content": content}
                wire.append(item)
            messages[i] = replace(msg, wire=tuple(wire), images=(), image_tokens=0)
            changed = True
        elif msg.kind == "assistant" and any(
            w.get("reasoning_content") for w in msg.wire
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
    cfg: R1Context,
    *,
    current_tokens: int,
    tools: Sequence[dict[str, Any]],
    force: bool = False,
) -> list[LogicalMessage] | None:
    """Drop old images and reasoning first, then cut at a whole turn if needed."""
    if not force and current_tokens <= cfg.max_tokens:
        return None

    kept = list(messages)
    changed = _prune(kept, cfg)
    if changed:
        before = estimate_logical_tokens(messages, tools)
        saved = max(0, before - estimate_logical_tokens(kept, tools))
        if current_tokens - saved <= cfg.max_tokens and (not force or saved):
            return kept

    # The opening always survives. A response can own several consecutive
    # receipts, so extend the window back to the assistant that requested them.
    cutoff = max(1, len(kept) - cfg.keep_messages)
    while cutoff > 1 and kept[cutoff].kind == "tool":
        cutoff -= 1
    if cutoff > 1:
        return [kept[0], *kept[cutoff:]]
    return kept if changed else None
