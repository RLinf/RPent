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

"""Unit tests for transient-error classification and bounded turn retries."""

from __future__ import annotations

import asyncio
import threading
import types

import pytest

from rpent.planner.stateless._types import BackendTurnResult
from rpent.planner.stateless.retry import (
    _RetryBudget,
    classify_error,
    is_context_window_error,
    is_response_truncation,
    retry_backoff_seconds,
    run_turn_with_retries,
    wait_with_stop,
)


def _http_err(status_code: int, message: str = "http failure") -> Exception:
    exc = RuntimeError(message)
    exc.status_code = status_code  # type: ignore[attr-defined]
    return exc


def test_classify_error_and_special_predicates() -> None:
    # Transient HTTP, network, and text errors.
    for err in (
        _http_err(429, "rate limited"),
        _http_err(503, "unavailable"),
        TimeoutError("timed out"),
        ConnectionResetError("reset"),
        "HTTP 502 Bad Gateway",
        "Service temporarily unavailable, try again later",
        "server_is_overloaded",
    ):
        assert classify_error(err) is True, f"expected retryable: {err!r}"

    # Non-retryable HTTP, auth, quota, context-window, and truncation errors.
    trunc = RuntimeError("Reached token limit before any response was generated")
    assert is_response_truncation(trunc) is True
    assert is_context_window_error("maximum context length exceeded") is True
    assert is_context_window_error("rate limit exceeded") is False

    for err in (
        None,
        _http_err(400, "bad request"),
        _http_err(401, "unauthorized"),
        _http_err(403, "forbidden"),
        _http_err(404, "model not found"),
        trunc,
        "invalid api key provided",
        "context_length_exceeded",
        "usage_limit_reached",
    ):
        assert classify_error(err) is False, f"expected non-retryable: {err!r}"

    # Exception cause chain status extraction.
    inner = RuntimeError("upstream")
    inner.response = types.SimpleNamespace(status_code=503)  # type: ignore[attr-defined]
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = inner
    assert classify_error(wrapped) is True


def test_retry_backoff_and_budget_wall_clamping() -> None:
    assert retry_backoff_seconds(0, backoffs_s=(1.0, 3.0)) == 1.0
    assert retry_backoff_seconds(5, backoffs_s=(1.0, 3.0)) == 3.0
    assert retry_backoff_seconds(0, backoffs_s=()) == 0.0

    with pytest.raises(ValueError, match="finite and non-negative"):
        _RetryBudget(backoffs_s=(-1.0,))

    budget = _RetryBudget(turn_timeout_s=180.0, wall_timeout_s=60.0)
    timeout_s, detail = budget.compute_attempt_timeout_s(turn=1, attempt_index=1)
    assert detail is None and timeout_s is not None and timeout_s <= 60.0
    assert budget.check_retry_wall_budget(58.0, turn=1) is not None


def test_run_turn_with_retries_succeeds_then_exhausts_and_honors_stop() -> None:
    async def _run() -> None:
        # 1. Transient failures succeed on attempt 3.
        attempts = 0

        async def _flaky(timeout_s: float | None) -> BackendTurnResult:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return BackendTurnResult(status="error", error="503", retryable=True)
            return BackendTurnResult(status="completed", code="x = 1")

        res, reason, detail, retries = await run_turn_with_retries(
            _flaky,
            budget=_RetryBudget(max_retries=3, backoffs_s=(0.0,)),
            turn=1,
        )
        assert reason is None and detail is None
        assert res is not None and res.code == "x = 1" and retries == 2

        # 2. Non-retryable error returns immediately without retrying.
        calls = 0

        async def _fatal(timeout_s: float | None) -> BackendTurnResult:
            nonlocal calls
            calls += 1
            return BackendTurnResult(status="error", error="401", retryable=False)

        res2, reason2, _, retries2 = await run_turn_with_retries(
            _fatal,
            budget=_RetryBudget(max_retries=3, backoffs_s=(0.0,)),
            turn=1,
        )
        assert reason2 is None and calls == 1 and retries2 == 0 and res2 is not None

        # 3. Max retries exhausted returns last error result.
        async def _always_transient(timeout_s: float | None) -> BackendTurnResult:
            return BackendTurnResult(status="error", error="429", retryable=True)

        res3, reason3, _, retries3 = await run_turn_with_retries(
            _always_transient,
            budget=_RetryBudget(max_retries=2, backoffs_s=(0.0,)),
            turn=1,
        )
        assert (
            reason3 is None
            and retries3 == 2
            and res3 is not None
            and res3.status == "error"
        )

        # 4. Stop event cancels cleanly.
        stop = threading.Event()
        stop.set()
        assert await wait_with_stop(1.0, stop) is True
        res4, reason4, _, _ = await run_turn_with_retries(
            _always_transient,
            budget=_RetryBudget(stop_event=stop),
            turn=1,
        )
        assert res4 is None and reason4 == "cancelled"

    asyncio.run(_run())


def test_classify_error_429_quota_and_dict_payloads() -> None:
    class _StatusErr(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.status_code = code

    assert classify_error(_StatusErr(429, "rate limit exceeded")) is True
    assert classify_error(_StatusErr(429, "insufficient_quota: billing limit")) is False
    assert classify_error({"status_code": 503, "message": "upstream down"}) is True
    assert (
        classify_error({"httpStatusCode": 429, "message": "insufficient_quota"})
        is False
    )
    assert classify_error({"status_code": 401, "message": "unauthorized"}) is False


def test_run_turn_with_retries_wall_budget_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.stateless.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        budget = _RetryBudget(
            turn_timeout_s=180.0,
            wall_timeout_s=50.0,
            started=100.0,
            max_retries=3,
            backoffs_s=(2.0,),
        )

        # Clamped wall timeout expires during attempt 1 -> wall_budget_exhausted
        # when prior cells exist, retry_wall_budget_exhausted when none executed.
        async def _slow_timeout(timeout_s: float | None) -> BackendTurnResult:
            now[0] = 148.0  # remaining=2s <= min_attempt_budget_s=5s
            return BackendTurnResult(
                status="error", error="TimeoutError: timed out", retryable=True
            )

        res, reason, detail, _ = await run_turn_with_retries(
            _slow_timeout, budget=budget, turn=2, has_executed_cells=True
        )
        assert res is None and reason == "wall_budget_exhausted" and detail is not None

        now[0] = 100.0
        res2, reason2, _, _ = await run_turn_with_retries(
            _slow_timeout, budget=budget, turn=1, has_executed_cells=False
        )
        assert res2 is None and reason2 == "retry_wall_budget_exhausted"

    asyncio.run(_run())
