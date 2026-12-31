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

"""Transient-error classification and bounded turn retries for Codex Lento."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from rpent.utils.logging import get_logger

logger = get_logger("codex_lento.retry")

DEFAULT_TURN_RETRIES = 3
DEFAULT_RETRY_BACKOFFS_S: tuple[float, ...] = (2.0, 5.0, 10.0)
DEFAULT_TURN_TIMEOUT_S = 300.0
DEFAULT_MIN_ATTEMPT_BUDGET_S = 30.0

_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_NON_RETRYABLE_HTTP_STATUSES = frozenset({400, 401, 402, 403, 404, 422})

_HTTP_STATUS_RE = re.compile(
    r"(?:\b|['\"])(?:(?:http[_\s-]?)?status(?:[_\s-]*code)?['\"]?\s*[:=]\s*|http(?:/\d(?:\.\d)?)?\s+)(?P<code>[45]\d\d)\b",
    re.IGNORECASE,
)

_CONTEXT_WINDOW_TOKENS = (
    "context_length_exceeded",
    "context_window_exceeded",
    "contextwindowexceeded",
    "context window",
    "maximum context length",
    "prompt is too long",
    "input is too long",
)

_NON_RETRYABLE_TOKENS = (
    "invalid api key",
    "incorrect api key",
    "authentication",
    "unauthorized",
    "forbidden",
    "permission denied",
    "insufficient_quota",
    "billing",
    "invalid_request",
    "bad request",
    "model not found",
    "usage_limit_reached",
    *_CONTEXT_WINDOW_TOKENS,
)

_TRANSIENT_TOKENS = (
    "rate limit",
    "too many requests",
    "overloaded",
    "at capacity",
    "server error",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "connection aborted",
    "connection error",
    "temporarily unavailable",
    "broken pipe",
    "remote protocol error",
    "stream closed",
    "unexpected eof",
    "try again later",
    "server_is_overloaded",
)


@dataclass(frozen=True)
class CodexTurnResult:
    """Structured transport outcome of a single Codex Lento turn."""

    code: str | None = None
    status: str = "completed"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    error: str | None = None
    retryable: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def is_context_window_error(error: Any) -> bool:
    """Return True when ``error`` indicates a provider context-window overflow."""
    if error is None:
        return False
    text = str(error).lower()
    return any(token in text for token in _CONTEXT_WINDOW_TOKENS)


def retry_backoff_seconds(
    retry_index: int,
    *,
    backoffs_s: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS_S,
) -> float:
    """Return the backoff delay in seconds for 0-based ``retry_index``."""
    if not backoffs_s:
        return 0.0
    return float(backoffs_s[min(max(0, retry_index), len(backoffs_s) - 1)])


_STATUS_KEYS = (
    "status_code",
    "http_status_code",
    "http_status",
    "httpStatusCode",
    "status",
)


def _extract_status_from_data(obj: Any, seen: set[int]) -> int | None:
    if isinstance(obj, Mapping):
        if id(obj) in seen:
            return None
        seen.add(id(obj))
        for key in _STATUS_KEYS:
            code = obj.get(key)
            if type(code) is int and 400 <= code <= 599:
                return code
        for value in obj.values():
            found = _extract_status_from_data(value, seen)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        if id(obj) in seen:
            return None
        seen.add(id(obj))
        for item in obj:
            found = _extract_status_from_data(item, seen)
            if found is not None:
                return found
    return None


def _extract_http_status(error: Any, text: str) -> int | None:
    found = _extract_status_from_data(error, set())
    if found is not None:
        return found
    if isinstance(error, BaseException):
        cur: BaseException | None = error
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            for attr in ("status_code", "http_status", "status"):
                code = getattr(cur, attr, None)
                if type(code) is int and 400 <= code <= 599:
                    return code
            resp = getattr(cur, "response", None)
            code = getattr(resp, "status_code", None) if resp is not None else None
            if type(code) is int and 400 <= code <= 599:
                return code
            cur = cur.__cause__ or (
                None if cur.__suppress_context__ else cur.__context__
            )
    match = _HTTP_STATUS_RE.search(text)
    return int(match.group("code")) if match is not None else None


def _is_timeout_error(error: Any, text_lower: str) -> bool:
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return True
    if isinstance(error, BaseException):
        name = type(error).__name__.lower()
        if "timeout" in name:
            return True
    return "timed out" in text_lower or "timeout" in text_lower


def is_non_retryable_error(error: Any) -> bool:
    """Return True when ``error`` is explicitly classified as permanent/non-retryable."""
    if error is None:
        return False
    text = str(error)
    status = _extract_http_status(error, text)
    if status in _NON_RETRYABLE_HTTP_STATUSES:
        return True
    text_lower = text.lower()
    return any(token in text_lower for token in _NON_RETRYABLE_TOKENS)


def classify_error(error: Any) -> bool:
    """Return True when ``error`` is a transient transport/provider error worth retrying."""
    if error is None or is_non_retryable_error(error):
        return False
    if isinstance(error, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True

    text = str(error)
    text_lower = text.lower()
    status = _extract_http_status(error, text)
    if status in _TRANSIENT_HTTP_STATUSES:
        return True
    if any(token in text_lower for token in _TRANSIENT_TOKENS):
        return True
    if isinstance(error, BaseException):
        name = type(error).__name__.lower()
        if any(
            hint in name
            for hint in ("timeout", "ratelimit", "connection", "apiconnection")
        ):
            return True
    return False


@dataclass(frozen=True)
class _RetryBudget:
    """Run-level wall/turn timeout, backoff, and cancellation inputs."""

    turn_timeout_s: float | None = DEFAULT_TURN_TIMEOUT_S
    wall_timeout_s: float | None = None
    started: float = field(default_factory=time.monotonic)
    max_retries: int = DEFAULT_TURN_RETRIES
    backoffs_s: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS_S
    stop_event: threading.Event | None = None

    def __post_init__(self) -> None:
        for v in self.backoffs_s:
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
            ):
                raise ValueError("backoffs_s values must be finite and non-negative")

    @property
    def min_attempt_budget_s(self) -> float:
        if self.wall_timeout_s is None:
            return 0.0
        return min(DEFAULT_MIN_ATTEMPT_BUDGET_S, self.wall_timeout_s * 0.1)

    def remaining_wall_s(self) -> float | None:
        if self.wall_timeout_s is None:
            return None
        return self.wall_timeout_s - (time.monotonic() - self.started)

    def is_stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def compute_backoff_s(self, retry_index: int) -> float:
        return retry_backoff_seconds(retry_index, backoffs_s=self.backoffs_s)

    def _compute_attempt_timeout(
        self, *, turn: int | None = None, attempt_index: int = 1
    ) -> tuple[float | None, str | None, bool]:
        remaining = self.remaining_wall_s()
        if remaining is None:
            return self.turn_timeout_s, None, False
        if remaining <= self.min_attempt_budget_s:
            assert self.wall_timeout_s is not None
            prefix = f"turn {turn} " if turn is not None else ""
            return (
                None,
                f"episode wall budget {self.wall_timeout_s:g}s exhausted before "
                f"{prefix}attempt {attempt_index} (remaining={max(0.0, remaining):.1f}s)",
                False,
            )
        clamped_wall = self.turn_timeout_s is None or remaining <= self.turn_timeout_s
        timeout_s = (
            remaining
            if self.turn_timeout_s is None
            else min(self.turn_timeout_s, remaining)
        )
        return timeout_s, None, clamped_wall

    def compute_attempt_timeout_s(
        self, *, turn: int | None = None, attempt_index: int = 1
    ) -> tuple[float | None, str | None]:
        timeout_s, detail, _ = self._compute_attempt_timeout(
            turn=turn, attempt_index=attempt_index
        )
        return timeout_s, detail

    def check_retry_wall_budget(
        self, backoff_s: float, *, turn: int | None = None
    ) -> str | None:
        remaining = self.remaining_wall_s()
        if (
            remaining is not None
            and (remaining - backoff_s) <= self.min_attempt_budget_s
        ):
            suffix = f" on turn {turn}" if turn is not None else ""
            return (
                f"insufficient episode wall budget for retry{suffix} "
                f"(remaining={max(0.0, remaining):.1f}s, backoff={backoff_s:.1f}s, "
                f"min_attempt={self.min_attempt_budget_s:.1f}s)"
            )
        return None


async def wait_with_stop(
    delay_s: float, stop_event: threading.Event | None = None
) -> bool:
    """Sleep up to ``delay_s`` seconds, waking early if ``stop_event`` is set."""
    if stop_event is not None and stop_event.is_set():
        return True
    if delay_s <= 0.0:
        return False
    if stop_event is None:
        await asyncio.sleep(delay_s)
        return False
    deadline = time.monotonic() + delay_s
    while not stop_event.is_set():
        if (remaining := deadline - time.monotonic()) <= 0.0:
            return False
        await asyncio.sleep(min(remaining, 0.05))
    return True


async def run_turn_with_retries(
    submit_attempt: Callable[[float | None], Awaitable[CodexTurnResult]],
    *,
    budget: _RetryBudget,
    turn: int,
    has_executed_cells: bool = False,
) -> tuple[CodexTurnResult | None, str | None, str | None, int]:
    """Run ``submit_attempt(attempt_timeout_s)`` with bounded transient-error retries."""
    retries_used = 0
    attempt = 0
    while True:
        if budget.is_stopped():
            return None, "cancelled", "cancelled", retries_used
        attempt += 1
        attempt_timeout_s, wall_detail, clamped_wall = budget._compute_attempt_timeout(
            turn=turn, attempt_index=attempt
        )
        if wall_detail is not None:
            logger.warning("Codex Lento turn stopping cleanly: %s", wall_detail)
            reason = (
                "retry_wall_budget_exhausted"
                if attempt > 1
                else "wall_budget_exhausted"
            )
            return None, reason, wall_detail, retries_used

        res = await submit_attempt(attempt_timeout_s)
        if res.status != "error" or not res.retryable:
            return res, None, None, retries_used
        if budget.is_stopped():
            return None, "cancelled", "cancelled", retries_used

        is_timeout = _is_timeout_error(res.error, str(res.error or "").lower())
        if (
            clamped_wall
            and is_timeout
            and (rem_after := budget.remaining_wall_s()) is not None
            and rem_after <= budget.min_attempt_budget_s
        ):
            assert budget.wall_timeout_s is not None
            detail = (
                f"episode wall budget {budget.wall_timeout_s:g}s exhausted during "
                f"turn {turn} attempt {attempt} (remaining={max(0.0, rem_after):.1f}s)"
            )
            logger.warning("Codex Lento turn stopping cleanly: %s", detail)
            reason = (
                "retry_wall_budget_exhausted"
                if (attempt > 1 or not has_executed_cells)
                else "wall_budget_exhausted"
            )
            return None, reason, detail, retries_used

        if retries_used >= budget.max_retries:
            return res, None, None, retries_used

        backoff_s = budget.compute_backoff_s(retries_used)
        if (
            wall_retry_detail := budget.check_retry_wall_budget(backoff_s, turn=turn)
        ) is not None:
            logger.warning("Codex Lento turn stopping cleanly: %s", wall_retry_detail)
            return None, "retry_wall_budget_exhausted", wall_retry_detail, retries_used

        retries_used += 1
        logger.warning(
            "Codex Lento turn %d transient failure on attempt %d (%s); retrying in %.2fs",
            turn,
            attempt,
            res.error or "error",
            backoff_s,
        )
        if await wait_with_stop(backoff_s, budget.stop_event):
            return None, "cancelled", "cancelled", retries_used
