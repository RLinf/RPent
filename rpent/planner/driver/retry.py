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

"""Error classification, backoff, wall-budget gating, and async retry loop for stateless turns."""

from __future__ import annotations

import asyncio
import math
import random
import re
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from rpent.planner.utils.sdk import get_field, unwrap
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.driver.driver import BackendTurnResult

logger = get_logger("stateless")
DEFAULT_TURN_TIMEOUT_S, DEFAULT_TURN_RETRIES, DEFAULT_UNBOUNDED_CAPACITY_RETRIES = (
    600.0,
    3,
    6,
)
DEFAULT_RETRY_BACKOFFS_S: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0)
DEFAULT_MIN_ATTEMPT_BUDGET_S = 30.0
_STATUS_FIELD_KEYS = ("http_status_code", "httpStatusCode", "status_code", "statusCode")
_STATUS_KEYS_LOWER = frozenset(k.lower() for k in _STATUS_FIELD_KEYS)
_TEXT_FIELD_KEYS = (
    "additional_details",
    "additionalDetails",
    "message",
    "error",
    "detail",
    "details",
    "body",
)
_CAPACITY_ERROR_TOKENS = (
    "atcapacity",
    "capacityexceeded",
    "overcapacity",
    "serverisoverloaded",
)
_CONTEXT_WINDOW_CODEX_CODES = frozenset(
    {"contextwindowexceeded", "contextlengthexceeded"}
)
_CONTEXT_WINDOW_ERROR_TOKENS = (
    "contextlengthexceeded",
    "contextwindowexceeded",
    "maximumcontextlength",
    "promptistoolong",
    "prompttoolong",
    "inputistoolong",
    "inputtoolong",
    "exceedsthecontextwindow",
    "exceedscontextwindow",
)
_CAPACITY_CODEX_CODES = frozenset({"policycapacityunavailable", "serveroverloaded"})
_NON_RETRYABLE_CODEX_CODES = frozenset(
    {
        "contextwindowexceeded",
        "sessionbudgetexceeded",
        "usagelimitexceeded",
        "apikeyspendlimitexceeded",
        "projectspendlimitexceeded",
        "organizationspendlimitexceeded",
        "modelnotfound",
        "cyberpolicy",
        "biopolicy",
        "misalignmentpolicyviolation",
        "toomanydenials",
        "unauthorized",
        "badrequest",
        "sandboxerror",
        "inferencehookdenied",
    }
)
_TRANSIENT_CODEX_CODES = frozenset(
    {
        "ratelimitexceeded",
        "flexunavailable",
        "serveroverloaded",
        "policycapacityunavailable",
        "internalservererror",
        "responsestreamdisconnected",
        "responsetoomanyfailedattempts",
        "httpconnectionfailed",
        "responsestreamconnectionfailed",
    }
)
_NON_RETRYABLE_ERROR_TOKENS = (
    "usagelimitexceeded",
    "hityourusagelimit",
    "apikeyspendlimitexceeded",
    "projectspendlimitexceeded",
    "organizationspendlimitexceeded",
    "sessionbudgetexceeded",
    "spendlimitexceeded",
    "insufficientquota",
    "quotaexceeded",
    "unauthorized",
    "forbidden",
    "invalidapikey",
    "authenticationfailed",
    "modelnotfound",
    "lackedconfirmedterminalstate",
    "postacceptinterrupttimedout",
    "endedwithunexpectedstatus",
    "incorrectapikey",
    "contextlengthexceeded",
    "contextwindowexceeded",
    "permissiondenied",
    "accessdenied",
    "invalidrequesterror",
    "billinghardlimit",
)
_TRANSIENT_ERROR_TOKENS = (
    "atcapacity",
    "streamdisconnected",
    "responsestreamdisconnected",
    "streamclosedbefore",
    "reconnecting",
    "ratelimit",
    "toomanyrequests",
    "temporarilyunavailable",
    "serviceunavailable",
    "overloaded",
    "badgateway",
    "gatewaytimeout",
    "internalservererror",
    "serveroverloaded",
    "httpconnectionfailed",
    "workspacerouting",
    "connectionreset",
    "connectionclosed",
    "connectionaborted",
    "brokenpipe",
    "timedout",
    "timeout",
    "connectionrefused",
    "eofoccurred",
    "tryagain",
)


def _http_status_re(codes: str, phrases: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:^\s*({codes})\s*$|(?:http(?:\s+status)?|status(?:\s+code)?|unexpected\s+status|http_status_code|httpstatuscode|error\s+code|code)\s*[:=]?\s*({codes})\b|\b({codes})\s+(?:{phrases})\b)",
        re.IGNORECASE,
    )


_NON_RETRYABLE_HTTP_RE = _http_status_re(
    "400|401|403|404|405|422",
    r"bad\s+request|unauthorized|forbidden|not\s+found|method\s+not\s+allowed|unprocessable\s+entity",
)
_TRANSIENT_HTTP_RE = _http_status_re(
    "408|429|500|502|503|504",
    r"request\s+timeout|too\s+many\s+requests|internal\s+server\s+error|bad\s+gateway|service\s+unavailable|gateway\s+timeout",
)
ErrorKind = Literal["non_retryable", "transient", "unknown"]


@dataclass
class _ErrorSignals:
    codes: set[str] = field(default_factory=set)
    statuses: set[int] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    is_timeout: bool = False
    is_transient_exc: bool = False


def _norm_token(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value.lower())


def _read_statuses(obj: Any, dest: set[int]) -> None:
    is_map = isinstance(obj, Mapping)
    for key in _STATUS_FIELD_KEYS:
        if type(raw := obj.get(key) if is_map else get_field(obj, key)) is int:
            dest.add(raw)


def _collect_codex_info(
    info: Any, codes: set[str], statuses: set[int], depth: int = 0
) -> None:
    if info is None or depth > 6:
        return
    if isinstance(info, Enum):
        info = info.value
    if isinstance(info, str):
        codes.add(_norm_token(info))
        return
    if isinstance(info, Mapping):
        items = list(info.items())
    elif (unwrapped := unwrap(info)) is not info:
        _collect_codex_info(unwrapped, codes, statuses, depth + 1)
        return
    elif isinstance(fields := getattr(type(info), "model_fields", None), Mapping):
        items = [(n, v) for n in fields if (v := get_field(info, n)) is not None]
    else:
        _read_statuses(info, statuses)
        return
    for key, val in items:
        low = str(key).strip().lower()
        if low in _STATUS_KEYS_LOWER:
            if type(val) is int:
                statuses.add(val)
        else:
            codes.add(_norm_token(low))
            _collect_codex_info(val, codes, statuses, depth + 1)


def _extract_error_signals(
    value: Any, signals: _ErrorSignals, *, depth: int = 0, seen: set[int] | None = None
) -> None:
    if value is None or depth > 6:
        return
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, str):
        signals.texts.append(value)
        if any(t in _norm_token(value) for t in ("timedout", "timeout")):
            signals.is_timeout = True
        return
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if (
        not isinstance(value, (BaseException, Mapping))
        and (unwrapped := unwrap(value)) is not value
    ):
        _extract_error_signals(unwrapped, signals, depth=depth + 1, seen=seen)
        return
    read = value.get if isinstance(value, Mapping) else lambda k: get_field(value, k)
    for k in ("codex_error_info", "codexErrorInfo"):
        if (info := read(k)) is not None:
            _collect_codex_info(info, signals.codes, signals.statuses, depth + 1)
    for k in ("code", "type"):
        if (raw_tag := read(k)) is not None:
            if isinstance(raw_tag, Enum):
                raw_tag = raw_tag.value
            if isinstance(raw_tag, str) and raw_tag.strip():
                signals.codes.add(_norm_token(raw_tag))
                signals.texts.append(raw_tag)
                if any(t in _norm_token(raw_tag) for t in ("timedout", "timeout")):
                    signals.is_timeout = True
            elif (
                k == "code"
                and isinstance(raw_tag, int)
                and not isinstance(raw_tag, bool)
                and 100 <= raw_tag < 600
            ):
                signals.statuses.add(raw_tag)
            elif not isinstance(raw_tag, (str, int, bool)):
                _extract_error_signals(raw_tag, signals, depth=depth + 1, seen=seen)
    _read_statuses(value, signals.statuses)
    if isinstance(value, BaseException):
        msg = str(value)
        signals.texts.append(msg)
        if (
            isinstance(value, (TimeoutError, asyncio.TimeoutError))
            or "timeout" in type(value).__name__.lower()
            or any(t in _norm_token(msg) for t in ("timedout", "timeout"))
        ):
            signals.is_timeout = True
        if (
            isinstance(
                value,
                (
                    ConnectionError,
                    asyncio.TimeoutError,
                    TimeoutError,
                    BrokenPipeError,
                    EOFError,
                ),
            )
            or any(c.__name__ == "TransportClosedError" for c in type(value).__mro__)
            or getattr(value, "retryable", None) is True
            or getattr(value, "will_retry", None) is True
        ):
            signals.is_transient_exc = True
        if (resp := getattr(value, "response", None)) is not None:
            _read_statuses(resp, signals.statuses)
        cause = getattr(value, "__cause__", None)
        ctx = (
            None
            if getattr(value, "__suppress_context__", False)
            else getattr(value, "__context__", None)
        )
        for nested in (
            getattr(value, "body", None),
            cause,
            None if ctx is cause else ctx,
        ):
            if nested is not None and nested is not value:
                _extract_error_signals(nested, signals, depth=depth + 1, seen=seen)
    else:
        for k in _TEXT_FIELD_KEYS:
            if (nested := read(k)) is not None:
                _extract_error_signals(nested, signals, depth=depth + 1, seen=seen)


def _collect_signals(*items: Any) -> _ErrorSignals:
    signals = _ErrorSignals()
    for item in items:
        before = len(signals.texts)
        _extract_error_signals(item, signals)
        if len(signals.texts) == before and item is not None:
            signals.fallbacks.append(str(item))
    return signals


def is_response_truncation(exc: Any) -> bool:
    """Match the SDK's token-limit-without-usable-output failure."""
    message = str(exc).lower()
    return "token limit" in message and "before any response was generated" in message


def is_context_window_error(exc_or_error: Any, *, code: str | None = None) -> bool:
    """Return True when ``exc_or_error`` indicates a provider context-window overflow."""
    signals = _collect_signals(exc_or_error)
    if code:
        signals.codes.add(_norm_token(code))
        signals.texts.append(code)
    if signals.codes & _CONTEXT_WINDOW_CODEX_CODES:
        return True
    all_texts = (*signals.texts, *signals.fallbacks)
    norm_texts = [_norm_token(txt) for txt in all_texts if txt]
    return any(t in norm for norm in norm_texts for t in _CONTEXT_WINDOW_ERROR_TOKENS)


def classify_error(
    exc_or_error: Any, *, code: str | None = None
) -> tuple[ErrorKind, bool]:
    """Classify an API/Codex error payload, exception, or text into ``(kind, is_capacity)``."""
    signals = _collect_signals(exc_or_error)
    if code:
        signals.codes.add(_norm_token(code))
        signals.texts.append(code)
    all_texts = (*signals.texts, *signals.fallbacks)
    norm_texts = [_norm_token(txt) for txt in all_texts if txt]
    if (
        any(400 <= s < 500 and s not in {408, 429} for s in signals.statuses)
        or (signals.codes & _NON_RETRYABLE_CODEX_CODES)
        or any(_NON_RETRYABLE_HTTP_RE.search(txt) for txt in all_texts)
        or any(t in norm for norm in norm_texts for t in _NON_RETRYABLE_ERROR_TOKENS)
    ):
        return "non_retryable", False
    haystack = "".join(norm_texts)
    capacity = bool(signals.codes & _CAPACITY_CODEX_CODES) or any(
        t in haystack for t in _CAPACITY_ERROR_TOKENS
    )
    if (
        capacity
        or signals.is_transient_exc
        or signals.is_timeout
        or (signals.codes & _TRANSIENT_CODEX_CODES)
        or any(s in {408, 429} or 500 <= s < 600 for s in signals.statuses)
        or any(_TRANSIENT_HTTP_RE.search(txt) for txt in all_texts)
        or any(t in norm for norm in norm_texts for t in _TRANSIENT_ERROR_TOKENS)
    ):
        return "transient", capacity
    return "unknown", False


def retry_backoff_seconds(
    retry_index: int = 0, *, backoffs_s: Sequence[float] = DEFAULT_RETRY_BACKOFFS_S
) -> float:
    """Compute bounded exponential retry delay with optional jitter (up to 5 s)."""
    idx = max(0, retry_index)
    seq = backoffs_s or DEFAULT_RETRY_BACKOFFS_S
    base = float(seq[min(idx, len(seq) - 1)])
    return (
        max(0.0, base)
        if base <= 0.0
        else base + random.uniform(0.0, min(5.0, base * 0.25))
    )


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

    def is_stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def effective_max_capacity_retries(self) -> int | None:
        return (
            None
            if self.wall_timeout_s is not None
            else DEFAULT_UNBOUNDED_CAPACITY_RETRIES
        )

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
            return (
                None,
                f"episode wall budget {self.wall_timeout_s:g}s exhausted before {f'turn {turn} ' if turn is not None else ''}attempt {attempt_index} (remaining={max(0.0, remaining):.1f}s)",
                False,
            )
        clamped_wall = self.turn_timeout_s is None or remaining <= self.turn_timeout_s
        return (
            (
                remaining
                if self.turn_timeout_s is None
                else min(self.turn_timeout_s, remaining)
            ),
            None,
            clamped_wall,
        )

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
            return f"insufficient episode wall budget for retry{f' on turn {turn}' if turn is not None else ''} (remaining={max(0.0, remaining):.1f}s, backoff={backoff_s:.1f}s, min_attempt={self.min_attempt_budget_s:.1f}s)"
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
    submit_attempt: Callable[[float | None], Awaitable[BackendTurnResult]],
    *,
    budget: _RetryBudget,
    turn: int,
    has_executed_cells: bool = False,
    can_retry: Callable[[], bool] | None = None,
) -> tuple[BackendTurnResult | None, str | None, str | None, int, int]:
    """Run ``submit_attempt(attempt_timeout_s)`` with bounded transient-error retries."""
    turn_retries = cap_retries = retries_used = attempt = 0
    while True:
        if budget.is_stopped():
            return None, "cancelled", "cancelled", retries_used, cap_retries
        attempt += 1
        attempt_timeout_s, wall_detail, clamped_wall = budget._compute_attempt_timeout(
            turn=turn, attempt_index=attempt
        )
        if wall_detail is not None:
            logger.warning("Stateless turn stopping cleanly: %s", wall_detail)
            return (
                None,
                "retry_wall_budget_exhausted"
                if attempt > 1
                else "wall_budget_exhausted",
                wall_detail,
                retries_used,
                cap_retries,
            )
        res = await submit_attempt(attempt_timeout_s)
        if res.status != "error" or not res.retryable:
            return res, None, None, retries_used, cap_retries

        is_timeout = _collect_signals(res.error).is_timeout
        if budget.is_stopped():
            return None, "cancelled", "cancelled", retries_used, cap_retries
        if can_retry is not None and not can_retry():
            return res, None, None, retries_used, cap_retries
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
            logger.warning("Stateless turn stopping cleanly: %s", detail)
            return (
                None,
                "retry_wall_budget_exhausted"
                if ((attempt > 1) or (not has_executed_cells))
                else "wall_budget_exhausted",
                detail,
                retries_used,
                cap_retries,
            )

        limit = (
            budget.effective_max_capacity_retries()
            if res.is_capacity
            else budget.max_retries
        )
        count = cap_retries if res.is_capacity else turn_retries
        if limit is not None and count >= limit:
            return res, None, None, retries_used, cap_retries

        backoff_s = budget.compute_backoff_s(count)
        if (
            wall_retry_detail := budget.check_retry_wall_budget(backoff_s, turn=turn)
        ) is not None:
            logger.warning("Stateless turn stopping cleanly: %s", wall_retry_detail)
            return (
                None,
                "retry_wall_budget_exhausted",
                wall_retry_detail,
                retries_used,
                cap_retries,
            )

        retries_used += 1
        if res.is_capacity:
            cap_retries += 1
        else:
            turn_retries += 1
        logger.warning(
            "Stateless turn %d %s failure on attempt %d (%s); retrying in %.2fs",
            turn,
            "capacity" if res.is_capacity else "transient",
            attempt,
            res.error or "error",
            backoff_s,
        )
        if await wait_with_stop(backoff_s, budget.stop_event):
            return None, "cancelled", "cancelled", retries_used, cap_retries


async def maybe_retry_after_side_effect(
    res: BackendTurnResult,
    *,
    budget: _RetryBudget,
    turn: int,
    turn_retries: int,
    cap_retries: int,
) -> tuple[bool, str | None, str | None, int, int]:
    """Decide whether to retry a turn that failed after operator side effects.

    Maintains separate ``turn_retries`` and ``cap_retries`` counters so
    capacity-limit retries do not consume the transient-error retry budget.

    Returns ``(should_retry, stop_reason, stop_detail, next_turn_retries, next_cap_retries)``.
    """
    if res.status != "error" or not res.retryable:
        return False, None, None, turn_retries, cap_retries
    limit = (
        budget.effective_max_capacity_retries()
        if res.is_capacity
        else budget.max_retries
    )
    count = cap_retries if res.is_capacity else turn_retries
    if limit is not None and count >= limit:
        return False, None, None, turn_retries, cap_retries
    backoff_s = budget.compute_backoff_s(count)
    if (
        wall_retry_detail := budget.check_retry_wall_budget(backoff_s, turn=turn)
    ) is not None:
        return (
            False,
            "retry_wall_budget_exhausted",
            wall_retry_detail,
            turn_retries,
            cap_retries,
        )
    if res.is_capacity:
        cap_retries += 1
    else:
        turn_retries += 1
    logger.warning(
        "Stateless turn %d %s failure after operator side effects (%s); retrying in %.2fs",
        turn,
        "capacity" if res.is_capacity else "transient",
        res.error or "error",
        backoff_s,
    )
    if await wait_with_stop(backoff_s, budget.stop_event):
        return False, "cancelled", "cancelled", turn_retries, cap_retries
    return True, None, None, turn_retries, cap_retries
