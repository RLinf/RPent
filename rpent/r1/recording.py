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


"""Collect one R1 episode from an OpenAI-compatible endpoint and save its chains."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx

from rpent.r1.client import EpisodeClient
from rpent.r1.compaction import CompactionConfig, context_overflow, next_prompt_tokens
from rpent.r1.episode import Episode


def split_inline_thinking(
    content: str | None, reasoning_content: str | None
) -> tuple[str | None, str | None]:
    """Extract inline ``<think>...</think>`` when a server omits ``reasoning_content``."""
    clean_rc = (
        reasoning_content.strip()
        if isinstance(reasoning_content, str) and reasoning_content.strip()
        else None
    )
    if clean_rc is not None:
        clean_c = (
            content.strip() if isinstance(content, str) and content.strip() else None
        )
        return clean_c, clean_rc
    if not isinstance(content, str):
        return None, None
    if "</think>" not in content:
        clean_c = content.strip() or None
        return clean_c, None
    before, _, after = content.partition("</think>")
    if "<think>" in before:
        reasoning = before.rsplit("<think>", 1)[-1].strip()
    else:
        reasoning = before.strip()
    rest = after.strip()
    return (rest or None), (reasoning or None)


def save_episode(
    destination: Path,
    episode: Episode,
    *,
    task: dict[str, Any],
    outcome: dict[str, Any],
    model: str,
    config: dict[str, Any],
    usage: dict[str, int],
) -> None:
    """Publish the outcome and its exact training inputs together in a new directory."""
    conv = episode.conversation
    if not conv.record_history:
        raise ValueError("Recording requires the complete message history")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".r1-") as tmp:
        root = Path(tmp)
        (root / "images").mkdir()
        images = {}
        for key, data in conv.all_images_by_id().items():
            images[key] = f"images/{key}.png"
            (root / images[key]).write_bytes(data)
        trajectory = {
            "schema_version": 3,
            "episode_key": destination.name,
            "query_id": task.get("query_id", destination.name),
            "task": task,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "environment": conv.environment,
            "model": {"name": model},
            "rollout_config": config,
            "usage": usage,
            "tools": conv.tools,
            "images": images,
            "compaction_events": conv.compaction_events,
            "chains": conv.export_chains(),
            "full_messages": conv.full_wire_messages(),
            "compacted_messages": conv.wire_messages(),
            "outcome": outcome,
        }
        for name, data in [("trajectory", trajectory), ("outcome", outcome)]:
            (root / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        root.rename(destination)


async def collect_episode(
    http: httpx.AsyncClient,
    *,
    endpoint: str,
    model_url: str,
    model: str,
    task: dict[str, Any],
    output: Path,
    max_turns: int,
    max_tokens: int = 8192,
    temperature: float = 1.0,
    api_key: str | None = None,
    compaction: CompactionConfig | None = None,
    max_output_retries: int = 1,
    tokenizer: Any = None,
    top_p: float = 0.95,
    sampling_seed: int | None = None,
    sglang: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Collect one specified task without selecting hosts or changing failed seeds."""
    if output.exists():
        raise FileExistsError(output)
    if max_turns <= 0 or max_tokens <= 0:
        raise ValueError("max_turns and max_tokens must be positive")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sampling = {
        "temperature": temperature,
        "top_p": top_p,
        "parallel_tool_calls": options.get("max_parallel_read_calls", 8) > 1,
    }
    if sampling_seed is not None:
        sampling["seed"] = sampling_seed
    if sglang:
        sampling.update(
            top_k=20,
            chat_template_kwargs={
                "enable_thinking": options.get("reasoning", True),
                "preserve_thinking": True,
            },
        )
    started = time.monotonic()
    usage = Counter()
    client = EpisodeClient(http)
    async with client.session(endpoint, task, **options) as opened:
        episode = Episode(
            client,
            endpoint,
            *opened,
            compaction=compaction,
            max_output_retries=max_output_retries,
            max_parallel_read_calls=options.get("max_parallel_read_calls", 8),
        )
        conv = episode.conversation

        def count():
            return (
                conv.prompt_tokens(tokenizer)
                if tokenizer is not None
                else conv.estimate_tokens()
            )

        window = compaction.context_window if compaction else None
        last_usage = 0
        while not episode.reason and episode.turns < max_turns:
            tokens = (
                next_prompt_tokens(conv.messages, conv.tools, last_usage)
                if last_usage and tokenizer is None
                else count()
            )
            if conv.maybe_compact(current_tokens=tokens):
                tokens = count()
            for attempt in range(2):
                if window is None or tokens + max_tokens <= window:
                    response = await http.post(
                        f"{model_url.rstrip('/')}/chat/completions",
                        headers=headers,
                        json={
                            "model": model,
                            "messages": conv.wire_messages(inline_base64=True),
                            "tools": conv.tools,
                            "max_tokens": max_tokens,
                            **sampling,
                        },
                    )
                    if not (
                        response.status_code == 400
                        and compaction
                        and context_overflow(response.text)
                    ):
                        response.raise_for_status()
                        break
                # A local overflow and a rejected request share one retry budget.
                if attempt or not conv.maybe_compact(current_tokens=window, force=True):
                    episode.reason = "context_length_exceeded"
                    break
                tokens = count()
            if episode.reason:
                break
            reply = response.json()
            turn_usage = {
                k: v for k, v in (reply.get("usage") or {}).items() if type(v) is int
            }
            usage.update(turn_usage)
            if compaction and compaction.strategy == "dynamic":
                last_usage = turn_usage.get("total_tokens", 0)
                if not last_usage and turn_usage.get("prompt_tokens"):
                    last_usage = turn_usage["prompt_tokens"] + turn_usage.get(
                        "completion_tokens", 0
                    )
            choice = reply["choices"][0]
            message = choice["message"]
            message["content"], message["reasoning_content"] = split_inline_thinking(
                message.get("content"),
                message.get("reasoning_content") or message.get("reasoning"),
            )
            if choice.get("finish_reason") == "content_filter":
                episode.reason = "content_filter"
                break
            await episode.step(message, finish_reason=choice.get("finish_reason"))
        outcome = await episode.finish()
    outcome.update(
        episode_key=output.name,
        query_id=task.get("query_id", output.name),
        environment=conv.environment,
        task=task,
        init_state_id=opened[0].get("init_state_id"),
        num_chains=len(conv.export_chains()),
        compaction_count=len(conv.compaction_events),
        num_images=len(conv.all_images_by_id()),
        elapsed_s=time.monotonic() - started,
    )

    save_episode(
        output,
        episode,
        task=task,
        outcome=outcome,
        model=model,
        usage=dict(usage),
        config={
            "max_turns": max_turns,
            "max_tokens": max_tokens,
            **sampling,
            "max_output_retries": max_output_retries,
            "compaction": asdict(compaction) if compaction else None,
            **options,
        },
    )
    return outcome
