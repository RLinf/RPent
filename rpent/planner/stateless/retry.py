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

"""Error classification, backoff, and submission retry loop for stateless API turns."""

from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from rpent.planner.stateless.contracts import (
    BackendTurnResult,
    InputTokenBudgetExceeded,
    StatelessBackend,
    TurnImage,
)
from rpent.utils.logging import get_logger

logger = get_logger("stateless")

DEFAULT_TURN_RETRIES = 3
DEFAULT_CAPACITY_FAST_RETRIES: int | None = None
DEFAULT_TURN_RETRY_BACKOFF_S = 30.0
DEFAULT_TURN_RETRY_MAX_BACKOFF_S = 240.0
DEFAULT_MIN_ATTEMPT_BUDGET_S = 30.0

_STATUS_FIELD_KEYS = ("http_status_code", "httpStatusCode", "status_code", "statusCode")
_TEXT_FIELD_KEYS = (
    "additional_details",
    "additionalDetails",
    "message",
    "error",
    "detail",
    "details",
)
_TRANSIENT_ERROR_TOKENS = (
    "at capacity",
    "stream disconnected",
    "response_stream_disconnected",
    "stream closed before",
    "reconnecting",
    "rate limit",
    "rate_limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "overloaded",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "serveroverloaded",
    "server_overloaded",
    "http_connection_failed",
    "workspace routing",
    "connection reset",
    "connection closed",
    "connection aborted",
    "broken pipe",
    "timed out",
    "timeout",
)
_NON_RETRYABLE_ERROR_TOKENS = (
    "usagelimitexceeded",
    "usage_limit_exceeded",
    "usage limit exceeded",
    "hit your usage limit",
    "apikeyspendlimitexceeded",
    "api_key_spend_limit_exceeded",
    "projectspendlimitexceeded",
    "project_spend_limit_exceeded",
    "organizationspendlimitexceeded",
    "organization_spend_limit_exceeded",
    "sessionbudgetexceeded",
    "session_budget_exceeded",
    "spend limit exceeded",
    "insufficient_quota",
    "quota exceeded",
    "unauthorized",
    "forbidden",
    "invalid_api_key",
    "invalid api key",
    "authentication failed",
    "authentication_failed",
    "modelnotfound",
    "model_not_found",
)
_NON_RETRYABLE_HTTP_RE = re.compile(
    r"(?:^\s*(401|403)\s*$"
    r"|(?:http(?:\s+status)?|status(?:\s+code)?|unexpected\s+status"
    r"|http_status_code|httpstatuscode|error\s+code|code)\s*[:=]?\s*(401|403)\b"
    r"|\b(401|403)\s+(?:unauthorized|forbidden)\b)",
    re.IGNORECASE,
)
_TRANSIENT_HTTP_RE = re.compile(
    r"(?:^\s*(408|429|500|502|503|504)\s*$"
    r"|(?:http(?:\s+status)?|status(?:\s+code)?|unexpected\s+status"
    r"|http_status_code|httpstatuscode|error\s+code|code)\s*[:=]?\s*"
    r"(408|429|500|502|503|504)\b"
    r"|\b(408|429|500|502|503|504)\s+(?:request\s+timeout|too\s+many\s+requests"
    r"|internal\s+server\s+error|bad\s+gateway|service\s+unavailable"
    r"|gateway\s+timeout)\b)",
    re.IGNORECASE,
)

ErrorKind = Literal["non_retryable", "transient", "unknown"]


def _extract_error_signals(
    value: Any, *, http_statuses: set[int], texts: list[str], depth: int = 0
) -> None:
    if value is None or depth > 6:
        return
    if isinstance(value, str):
        texts.append(value)
        return
    if isinstance(value, BaseException):
        texts.append(str(value))
        for key in ("status_code", "http_status_code", "httpStatusCode"):
            if type(raw := getattr(value, key, None)) is int:
                http_statuses.add(raw)
        resp = getattr(value, "response", None)
        if resp is not None and type(raw := getattr(resp, "status_code", None)) is int:
            http_statuses.add(raw)
        return
    if not isinstance(value, Mapping):
        return
    for key in _STATUS_FIELD_KEYS:
        if type(raw := value.get(key)) is int:
            http_statuses.add(raw)
    for key in _TEXT_FIELD_KEYS:
        if (nested := value.get(key)) is not None:
            _extract_error_signals(
                nested, http_statuses=http_statuses, texts=texts, depth=depth + 1
            )


def classify_error(*payloads_or_texts: Any) -> ErrorKind:
    """Classify an API error as ``non_retryable``, ``transient``, or ``unknown``.

    Non-retryable 4xx HTTP statuses and permanent error tokens always take
    precedence over transient hints.
    """
    http_statuses: set[int] = set()
    texts: list[str] = []
    for item in payloads_or_texts:
        _extract_error_signals(item, http_statuses=http_statuses, texts=texts)

    if any(400 <= s < 500 and s not in {408, 429} for s in http_statuses):
        return "non_retryable"
    for text in texts:
        lower = text.lower()
        if any(
            t in lower for t in _NON_RETRYABLE_ERROR_TOKENS
        ) or _NON_RETRYABLE_HTTP_RE.search(text):
            return "non_retryable"

    if any(s in {408, 429} or 500 <= s < 600 for s in http_statuses):
        return "transient"
    for text in texts:
        lower = text.lower()
        if any(
            t in lower for t in _TRANSIENT_ERROR_TOKENS
        ) or _TRANSIENT_HTTP_RE.search(text):
            return "transient"
    return "unknown"


def _is_transient_turn_error(result: BackendTurnResult) -> bool:
    """Return True when a failed turn has no accepted code and is safe to retry."""
    if (
        result.status != "error"
        or result.accepted_cell is not None
        or result.code is not None
    ):
        return False
    if (result.metadata or {}).get("non_retryable"):
        return False
    kind = classify_error(result.error)
    return kind != "non_retryable" and (bool(result.retryable) or kind == "transient")


def retry_backoff_seconds(retry_index: int = 0) -> float:
    """Compute bounded exponential retry delay with up to 5 s jitter."""
    exponent = min(max(0, retry_index), 4)
    base_delay = min(
        DEFAULT_TURN_RETRY_BACKOFF_S * (2**exponent), DEFAULT_TURN_RETRY_MAX_BACKOFF_S
    )
    return base_delay + random.uniform(0.0, min(5.0, base_delay * 0.25))


@dataclass(frozen=True)
class RetryBudget:
    """Run-level wall/turn timeout and cancellation inputs for turn submission."""

    turn_timeout_s: float | None
    wall_timeout_s: float | None
    started: float
    stop_event: threading.Event
    backoff_fn: Callable[[int], float] = retry_backoff_seconds

    @property
    def min_attempt_budget_s(self) -> float:
        return (
            0.0
            if self.wall_timeout_s is None
            else min(DEFAULT_MIN_ATTEMPT_BUDGET_S, self.wall_timeout_s * 0.1)
        )

    def remaining_wall_s(self) -> float | None:
        return (
            None
            if self.wall_timeout_s is None
            else self.wall_timeout_s - (time.monotonic() - self.started)
        )


@dataclass(frozen=True)
class TurnRequest:
    """Immutable inputs submitted for one stateless turn."""

    turn: int
    cells_executed: int
    system_prompt: str
    user_text: str
    images: list[TurnImage]


@dataclass
class TurnSubmission:
    """Aggregated result of submitting one turn with transient-error retries."""

    turn_result: BackendTurnResult = field(
        default_factory=lambda: BackendTurnResult(
            code=None, status="error", error="no submission attempt executed"
        )
    )
    attempts: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    retries_used: int = 0
    capacity_retries_used: int = 0
    exhausted_detail: str | None = None
    wall_exhausted_detail: str | None = None
    retry_blocked_by_wall: bool = False
    budget_exceeded: InputTokenBudgetExceeded | None = None
    cancelled_at_attempt: bool = False
    fatal_error: Exception | None = None

    def _add_usage(self, res: BackendTurnResult) -> None:
        self.input_tokens += res.input_tokens
        self.cached_input_tokens += res.cached_input_tokens
        self.output_tokens += res.output_tokens
        self.reasoning_output_tokens += res.reasoning_output_tokens
        self.requests += res.requests


def _attempt_entry(
    attempt: int,
    status: str,
    *,
    error: str | None = None,
    elapsed_s: float = 0.0,
    retryable: bool = False,
    retry_kind: str | None = None,
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "status": status,
        "retryable": retryable,
        "retry_kind": (retry_kind or "timeout_or_other") if retryable else None,
        "error": error,
        "elapsed_s": elapsed_s,
        "requests": 0,
        "backend_retries": 0,
    }


def _compute_attempt_timeout(
    sub: TurnSubmission, budget: RetryBudget, *, turn: int, attempt_index: int
) -> tuple[float | None, bool]:
    remaining_wall = budget.remaining_wall_s()
    if remaining_wall is None:
        return budget.turn_timeout_s, True
    if remaining_wall <= budget.min_attempt_budget_s:
        assert budget.wall_timeout_s is not None
        sub.wall_exhausted_detail = (
            f"episode wall budget {budget.wall_timeout_s:g}s exhausted "
            f"before turn {turn} attempt {attempt_index} "
            f"(remaining={max(0.0, remaining_wall):.1f}s)"
        )
        if sub.attempts and sub.turn_result.status == "error":
            sub.retry_blocked_by_wall = True
        logger.warning(
            "Stateless turn %d stopping cleanly: %s", turn, sub.wall_exhausted_detail
        )
        return None, False
    if budget.turn_timeout_s is None:
        return remaining_wall, True
    return min(budget.turn_timeout_s, remaining_wall), True


def _decide_retry_backoff(
    sub: TurnSubmission,
    budget: RetryBudget,
    request: TurnRequest,
    attempt_record: dict[str, Any],
    *,
    attempt_timeout_s: float | None,
) -> float | None:
    retry_kind = attempt_record.get("retry_kind") or "timeout_or_other"
    is_capacity = retry_kind == "capacity_fast_retry"
    if is_capacity:
        if (
            DEFAULT_CAPACITY_FAST_RETRIES is not None
            and sub.capacity_retries_used >= DEFAULT_CAPACITY_FAST_RETRIES
        ):
            sub.exhausted_detail = "capacity_fast_retries_exhausted"
            return None
        retry_index, limit_for_kind = (
            sub.capacity_retries_used,
            DEFAULT_CAPACITY_FAST_RETRIES,
        )
    else:
        other_used = sub.retries_used - sub.capacity_retries_used
        if other_used >= DEFAULT_TURN_RETRIES:
            sub.exhausted_detail = "transient_retries_exhausted"
            return None
        retry_index, limit_for_kind = other_used, DEFAULT_TURN_RETRIES

    backoff_s = budget.backoff_fn(retry_index)
    remaining = budget.remaining_wall_s()
    min_budget = budget.min_attempt_budget_s
    if remaining is not None and (remaining - backoff_s) <= min_budget:
        sub.wall_exhausted_detail = (
            f"insufficient episode wall budget for retry on turn {request.turn} "
            f"(remaining={max(0.0, remaining):.1f}s, backoff={backoff_s:.1f}s, "
            f"min_attempt={min_budget:.1f}s)"
        )
        clamped_wall = (
            request.cells_executed > 0
            and remaining <= min_budget
            and not is_capacity
            and "timed out" in (sub.turn_result.error or "").lower()
            and attempt_timeout_s is not None
            and (
                budget.turn_timeout_s is None
                or attempt_timeout_s < budget.turn_timeout_s
            )
            and float(attempt_record["elapsed_s"]) >= attempt_timeout_s * 0.8
        )
        sub.retry_blocked_by_wall = not clamped_wall
        logger.warning(
            "Stateless turn %d stopping cleanly: %s",
            request.turn,
            sub.wall_exhausted_detail,
        )
        return None

    sub.retries_used += 1
    attempt_record["backoff_s"] = round(backoff_s, 3)
    if is_capacity:
        sub.capacity_retries_used += 1
        limit_label = "inf" if limit_for_kind is None else str(limit_for_kind)
        logger.warning(
            "Stateless turn %d transient failure (%s) on attempt %d (%s); "
            "retrying in %.1fs (%d/%s retries)",
            request.turn,
            retry_kind,
            attempt_record["attempt"],
            sub.turn_result.error,
            backoff_s,
            sub.capacity_retries_used,
            limit_label,
        )
    else:
        logger.warning(
            "Stateless turn %d transient failure on attempt %d (%s); retrying in %.1fs (%d/%d retries)",
            request.turn,
            attempt_record["attempt"],
            sub.turn_result.error,
            backoff_s,
            sub.retries_used - sub.capacity_retries_used,
            DEFAULT_TURN_RETRIES,
        )
    return backoff_s


def submit_turn_with_retries(
    backend: StatelessBackend, budget: RetryBudget, request: TurnRequest
) -> TurnSubmission:
    """Submit one turn to ``backend``, retrying only transient unaccepted errors."""
    sub = TurnSubmission()
    attempt_index = 0
    while True:
        attempt_index += 1
        attempt_timeout_s, ok = _compute_attempt_timeout(
            sub, budget, turn=request.turn, attempt_index=attempt_index
        )
        if not ok:
            break

        attempt_started = time.monotonic()
        try:
            sub.turn_result = backend.submit_turn(
                turn=request.turn,
                next_cell_index=request.cells_executed + 1,
                system_prompt=request.system_prompt,
                user_text=request.user_text,
                images=request.images,
                timeout_s=attempt_timeout_s,
            )
            sub.cancelled_at_attempt = budget.stop_event.is_set()
        except InputTokenBudgetExceeded as exc:
            sub.budget_exceeded = exc
            if (pr := exc.partial_result) is not None:
                sub.turn_result = pr
                sub._add_usage(pr)
                elapsed = round(pr.elapsed_s or (time.monotonic() - attempt_started), 4)
                entry = _attempt_entry(
                    attempt_index,
                    "token_window_exceeded",
                    error=str(exc),
                    elapsed_s=elapsed,
                )
                entry["requests"] = pr.requests
                sub.attempts.append(entry)
            break
        except Exception as exc:
            if not budget.stop_event.is_set():
                sub.fatal_error = exc
                break
            sub.cancelled_at_attempt = True
            exc_detail = f"{type(exc).__name__}: {exc}"
            elapsed = round(time.monotonic() - attempt_started, 4)
            sub.turn_result = BackendTurnResult(
                code=None, status="cancelled", error=exc_detail, elapsed_s=elapsed
            )
            sub.attempts.append(
                _attempt_entry(
                    attempt_index, "cancelled", error=exc_detail, elapsed_s=elapsed
                )
            )
            break

        tr = sub.turn_result
        sub._add_usage(tr)
        is_retryable = (
            tr.status == "error"
            and not budget.stop_event.is_set()
            and _is_transient_turn_error(tr)
        )
        record = _attempt_entry(
            attempt_index,
            tr.status,
            retryable=is_retryable,
            retry_kind=(tr.metadata or {}).get("retry_kind"),
            error=tr.error,
            elapsed_s=round(tr.elapsed_s or (time.monotonic() - attempt_started), 4),
        )
        record["requests"] = tr.requests
        record["backend_retries"] = int((tr.metadata or {}).get("retries", 0))
        sub.attempts.append(record)
        if not is_retryable:
            break
        backoff_s = _decide_retry_backoff(
            sub, budget, request, record, attempt_timeout_s=attempt_timeout_s
        )
        if backoff_s is None:
            break
        if backoff_s > 0 and budget.stop_event.wait(backoff_s):
            sub.cancelled_at_attempt = True
            sub.turn_result = BackendTurnResult(
                code=None, status="cancelled", error="cancelled", elapsed_s=0.0
            )
            break
    return sub
