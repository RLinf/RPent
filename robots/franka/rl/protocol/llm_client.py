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

"""OpenAI/SGLang HTTP client, sticky endpoint pool, and exact token counter."""

from __future__ import annotations

import asyncio
import json
import random
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx

from robots.franka.rl.protocol.conversation import EpisodeConversation
from rpent.utils.logging import get_logger

logger = get_logger("rl_rollout")

RETRYABLE_LLM_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
FAILOVER_LLM_STATUS = frozenset({500, 502, 503, 504})
ProviderMode = Literal["auto", "sglang", "openai"]


def parse_model_urls(
    model_url: str | None = None, model_urls_file: Path | None = None
) -> list[str]:
    """Parse one or more OpenAI-compatible ``/v1`` base URLs."""
    urls: list[str] = []
    if model_url:
        for item in model_url.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned:
                urls.append(cleaned)
    if model_urls_file is not None:
        for line in model_urls_file.read_text(encoding="utf-8").splitlines():
            cleaned = line.strip().rstrip("/")
            if cleaned and not cleaned.startswith("#"):
                urls.append(cleaned)
    deduped = list(dict.fromkeys(urls))
    if not deduped:
        raise ValueError(
            "Provide at least one URL via --model-url or --model-urls-file"
        )
    return deduped


def detect_provider(
    provider: ProviderMode,
    *,
    model_name: str,
    model_urls: Sequence[str],
    api_key: str | None,
) -> Literal["sglang", "openai"]:
    """Select wire protocol flavor (``sglang`` vs pure ``openai``)."""
    if provider in {"sglang", "openai"}:
        return provider
    lower_model = model_name.lower()
    lower_urls = " ".join(u.lower() for u in model_urls)
    if (
        api_key
        or "deepseek" in lower_model
        or any(
            hint in lower_urls
            for hint in ("infini-ai", "deepseek", "openai.com", "openrouter", "maas")
        )
    ):
        return "openai"
    return "sglang"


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


class EndpointPool:
    """Sticky least-loaded endpoint router maximizing SGLang RadixCache hits."""

    def __init__(self, urls: Sequence[str]) -> None:
        self.urls = [u.rstrip("/") for u in urls]
        self._inflight: dict[str, int] = dict.fromkeys(self.urls, 0)

    def acquire(self) -> str:
        min_load = min(self._inflight.values())
        candidates = [u for u, load in self._inflight.items() if load == min_load]
        chosen = random.choice(candidates) if len(candidates) > 1 else candidates[0]
        self._inflight[chosen] += 1
        return chosen

    def release(self, url: str) -> None:
        if url in self._inflight:
            self._inflight[url] = max(0, self._inflight[url] - 1)

    def failover(self, current_url: str) -> str:
        """Atomically move one in-flight slot from ``current_url`` to a least-loaded peer."""
        others = [u for u in self.urls if u != current_url]
        if not others:
            return current_url
        min_load = min(self._inflight[u] for u in others)
        candidates = [u for u in others if self._inflight[u] == min_load]
        next_url = random.choice(candidates) if len(candidates) > 1 else candidates[0]
        self.release(current_url)
        self._inflight[next_url] += 1
        return next_url


def _normalize_for_hf_template(raw: dict[str, Any]) -> dict[str, Any]:
    """Mirror RLinf ``history._normalize_message`` for exact Qwen3.5 token counting."""
    msg = dict(raw)
    if msg.get("role") == "assistant" and not msg.get("reasoning_content"):
        msg.pop("reasoning_content", None)
    if msg.get("content") is None:
        msg["content"] = ""
    if isinstance(msg["content"], list) or not msg.get("tool_calls"):
        return msg
    calls, malformed = [], []
    for call in msg["tool_calls"]:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        if isinstance(args, dict):
            calls.append({**call, "function": {**fn, "arguments": args}})
        else:
            malformed.append(json.dumps(call, ensure_ascii=False))
    if malformed:
        msg["content"] = msg["content"] + "\n" + "\n".join(malformed)
    msg["tool_calls"] = calls
    return msg


class CompactionTokenCounter:
    """Exact Qwen3.5 multimodal prompt token counter (text + smart_resize vision tokens)."""

    def __init__(self, tokenizer_path: Path) -> None:
        from transformers import AutoTokenizer

        self.tokenizer_path = Path(tokenizer_path)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.tokenizer_path), trust_remote_code=True
        )
        self._lock = threading.Lock()

    def count_prompt_tokens(self, conv: EpisodeConversation) -> int:
        wire_msgs = [
            _normalize_for_hf_template(m)
            for m in conv.wire_messages(inline_base64=False)
        ]
        with self._lock:
            text = self._tokenizer.apply_chat_template(
                wire_msgs,
                tools=conv.tools,
                tokenize=False,
                add_generation_prompt=True,
            )
            text_ids = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        # Each <|image_pad|> placeholder occupies 1 token in text_ids and expands to
        # msg.image_tokens merged visual tokens in SGLang/HF Qwen3VLProcessor.
        num_images = len(conv.images())
        return len(text_ids) + conv.total_image_tokens() - num_images


def _retry_delay_s(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return max(0.5, min(90.0, float(retry_after)))
        except ValueError:
            pass
    base = min(60.0, 2.0 * (2**attempt))
    return base + random.uniform(0.0, 1.5)


class ContextLengthExceededError(RuntimeError):
    """Raised when an OpenAI/SGLang endpoint rejects a prompt+max_tokens > context."""

    def __init__(
        self,
        message: str,
        *,
        input_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.input_tokens = input_tokens
        self.max_context_tokens = max_context_tokens


def _parse_context_length_error(body: str) -> ContextLengthExceededError | None:
    lower = body.lower()
    if not any(
        hint in lower
        for hint in (
            "maximum context length",
            "context_length",
            "exceeds the model",
            "too many tokens",
            "prompt is too long",
            "input length",
        )
    ):
        return None
    max_ctx: int | None = None
    in_toks: int | None = None
    m_max = re.search(r"maximum context length of (\d+)", body)
    if m_max:
        max_ctx = int(m_max.group(1))
    m_in = re.search(r"(\d+) tokens from the input", body)
    if m_in:
        in_toks = int(m_in.group(1))
    return ContextLengthExceededError(
        body[:400], input_tokens=in_toks, max_context_tokens=max_ctx
    )


async def _post_llm_with_retry(
    client: httpx.AsyncClient,
    *,
    model_url: str,
    endpoint_pool: EndpointPool | None,
    payload: dict[str, Any],
    headers: dict[str, str],
    max_retries: int,
    active_url_holder: list[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Call ``/chat/completions`` with exponential backoff and multi-replica failover.

    Updates ``active_url_holder[0]`` synchronously upon every failover so callers
    always release the currently held ``EndpointPool`` slot even if a subsequent
    attempt raises an exception.
    """
    active_url = model_url.rstrip("/")
    if active_url_holder is not None:
        active_url_holder[0] = active_url
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(
                f"{active_url}/chat/completions", json=payload, headers=headers
            )
            if resp.status_code in RETRYABLE_LLM_STATUS and attempt < max_retries:
                delay = _retry_delay_s(attempt, resp.headers.get("Retry-After"))
                if (
                    resp.status_code in FAILOVER_LLM_STATUS
                    and endpoint_pool is not None
                    and len(endpoint_pool.urls) > 1
                ):
                    next_url = endpoint_pool.failover(active_url)
                    if next_url != active_url:
                        logger.warning(
                            "LLM HTTP %d on %s; failing over to %s",
                            resp.status_code,
                            active_url,
                            next_url,
                        )
                        active_url = next_url
                        if active_url_holder is not None:
                            active_url_holder[0] = active_url
                logger.warning(
                    "LLM HTTP %d from %s (attempt %d/%d); retrying in %.1fs",
                    resp.status_code,
                    active_url,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            if resp.status_code == 400:
                ctx_err = _parse_context_length_error(resp.text)
                if ctx_err is not None:
                    raise ctx_err
                raise httpx.HTTPStatusError(
                    f"HTTP 400 from {active_url}: {resp.text[:300]}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            if not data.get("choices"):
                raise ValueError(f"Empty choices in LLM response: {data}")
            return data, active_url
        except (httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = _retry_delay_s(attempt)
            if (
                endpoint_pool is not None
                and attempt >= 1
                and len(endpoint_pool.urls) > 1
            ):
                next_url = endpoint_pool.failover(active_url)
                if next_url != active_url:
                    logger.warning(
                        "LLM transport error on %s (%s); failing over to %s",
                        active_url,
                        type(exc).__name__,
                        next_url,
                    )
                    active_url = next_url
                    if active_url_holder is not None:
                        active_url_holder[0] = active_url
            logger.warning(
                "LLM error from %s (%s: %s; attempt %d/%d); retrying in %.1fs",
                active_url,
                type(exc).__name__,
                exc,
                attempt + 1,
                max_retries + 1,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _normalize_tool_calls_for_turn(
    raw_tool_calls: Sequence[dict[str, Any]], turn_idx: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize tool calls to deterministic ``call_{turn_idx}_{idx}`` IDs (RLinf parity)."""
    wire_calls: list[dict[str, Any]] = []
    parsed_calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        cid = f"call_{turn_idx}_{idx}"
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            name = ""
            arguments: Any = ""
        else:
            name = str(fn.get("name") or "")
            arguments = fn.get("arguments", "")
        wire_calls.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
        parsed_calls.append({"id": cid, "name": name, "arguments": arguments})
    return wire_calls, parsed_calls
