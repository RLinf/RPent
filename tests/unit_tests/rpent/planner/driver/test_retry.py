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

"""Unit tests for stateless error classification, backoff, _RetryBudget, and async retries."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.planner.driver.driver import BackendTurnResult, build_stop_info
from rpent.planner.driver.retry import (
    DEFAULT_RETRY_BACKOFFS_S,
    DEFAULT_UNBOUNDED_CAPACITY_RETRIES,
    _RetryBudget,
    classify_error,
    is_context_window_error,
    is_response_truncation,
    retry_backoff_seconds,
    run_turn_with_retries,
    wait_with_stop,
)


class _StatusError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_status: int | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if response_status is not None:
            self.response = SimpleNamespace(status_code=response_status)
        if body is not None:
            self.body = body


def test_classify_error_precedence_http_statuses_and_tokens() -> None:
    # Non-retryable 4xx (excluding 408/429) vs transient 408/429/5xx.
    for status in (400, 401, 403, 404, 422):
        assert classify_error({"status_code": status}) == ("non_retryable", False)
        assert classify_error(_StatusError("err", status_code=status)) == (
            "non_retryable",
            False,
        )

    for status in (408, 429, 500, 502, 503, 504):
        assert classify_error({"http_status_code": status}) == ("transient", False)
        assert classify_error(_StatusError("err", response_status=status)) == (
            "transient",
            False,
        )

    # Non-retryable ALWAYS takes precedence over transient hints.
    assert classify_error(
        {"status_code": 401, "message": "server overloaded, stream disconnected"}
    ) == ("non_retryable", False)
    assert classify_error(
        {"status_code": 429, "message": "insufficient_quota: billing limit reached"}
    ) == ("non_retryable", False)
    assert classify_error(
        {
            "status_code": 503,
            "message": "UsageLimitExceeded: you hit your usage limit; reconnecting",
        }
    ) == ("non_retryable", False)
    assert classify_error(
        _StatusError(
            "stream disconnected",
            status_code=403,
            body={"detail": "forbidden"},
        )
    ) == ("non_retryable", False)

    # Permanent auth / quota / model tokens.
    for msg in (
        "invalid_api_key provided",
        "Authentication failed for bearer token",
        "API key spend limit exceeded",
        "Quota exceeded for organization",
        "model_not_found: gpt-99",
        "HTTP status: 401",
        "403 Forbidden",
    ):
        assert classify_error(msg) == ("non_retryable", False)

    # Transient tokens & HTTP status text patterns.
    for msg in (
        "model is overloaded right now",
        "Server at capacity, please retry",
        "response_stream_disconnected unexpectedly",
        "stream disconnected before completion",
        "429 Too Many Requests",
        "HTTP status code: 503",
        "502 Bad Gateway",
        "connection reset by peer",
        "request timed out",
    ):
        assert classify_error(msg)[0] == "transient"

    # Unknown errors.
    assert classify_error("ValueError: bad schema field") == ("unknown", False)


def test_classify_error_handles_causes_and_builtins() -> None:
    # Built-in timeout / connection errors classify as transient.
    assert classify_error(TimeoutError("slow")) == ("transient", False)
    assert classify_error(asyncio.TimeoutError()) == ("transient", False)
    assert classify_error(ConnectionResetError("reset")) == ("transient", False)
    assert classify_error(ValueError("bad arg")) == ("unknown", False)

    # Chained __cause__ signals are inspected.
    wrapper = RuntimeError("request failed")
    wrapper.__cause__ = _StatusError("upstream failure", status_code=503)
    assert classify_error(wrapper) == ("transient", False)

    # Non-retryable cause overrides transient outer message.
    auth_wrapper = RuntimeError("stream disconnected")
    auth_wrapper.__cause__ = _StatusError("bad key", status_code=401)
    assert classify_error(auth_wrapper) == ("non_retryable", False)


def test_retry_backoff_seconds_bounds_and_jitter() -> None:
    for idx, base in enumerate(DEFAULT_RETRY_BACKOFFS_S):
        d = retry_backoff_seconds(idx)
        assert base <= d <= base + min(5.0, base * 0.25)

    # Clamps at last element when retry_index exceeds length.
    d_last = retry_backoff_seconds(10)
    last_base = DEFAULT_RETRY_BACKOFFS_S[-1]
    assert last_base <= d_last <= last_base + min(5.0, last_base * 0.25)

    # Negative retry_index clamps to 0.
    d_neg = retry_backoff_seconds(-3)
    first_base = DEFAULT_RETRY_BACKOFFS_S[0]
    assert first_base <= d_neg <= first_base + min(5.0, first_base * 0.25)

    # Empty backoffs_s falls back to DEFAULT_RETRY_BACKOFFS_S.
    d_empty_0 = retry_backoff_seconds(0, backoffs_s=())
    assert 30.0 <= d_empty_0 <= 35.0
    d_empty_2 = retry_backoff_seconds(2, backoffs_s=())
    assert 120.0 <= d_empty_2 <= 125.0
    d_empty_5 = retry_backoff_seconds(5, backoffs_s=())
    assert 240.0 <= d_empty_5 <= 245.0

    # Non-positive delay returns 0.0.
    assert retry_backoff_seconds(0, backoffs_s=(0.0,)) == 0.0

    # Jitter stays within [base, base + min(5.0, base * 0.25)].
    for _ in range(20):
        d_small = retry_backoff_seconds(0, backoffs_s=(4.0,))
        assert 4.0 <= d_small <= 5.0
        d_large = retry_backoff_seconds(0, backoffs_s=(60.0,))
        assert 60.0 <= d_large <= 65.0


def test_retry_budget_wall_gating_and_turn_timeout_clamping() -> None:
    # Unlimited wall budget returns turn_timeout_s directly.
    unlimited = _RetryBudget(turn_timeout_s=120.0, wall_timeout_s=None)
    assert unlimited.min_attempt_budget_s == 0.0
    assert unlimited.remaining_wall_s() is None
    assert unlimited.compute_attempt_timeout_s(turn=1, attempt_index=1) == (120.0, None)
    assert unlimited.check_retry_wall_budget(60.0, turn=1) is None

    # Wall timeout clamps per-turn timeout when remaining_wall < turn_timeout_s.
    now = time.monotonic()
    clamped = _RetryBudget(
        turn_timeout_s=600.0,
        wall_timeout_s=100.0,
        started=now - 20.0,  # ~80s remaining, min_attempt_budget_s=10s
    )
    assert clamped.min_attempt_budget_s == 10.0
    timeout_s, detail = clamped.compute_attempt_timeout_s(turn=2, attempt_index=1)
    assert detail is None
    assert timeout_s is not None
    assert 75.0 <= timeout_s <= 81.0

    # Retry check passes when remaining - backoff > min_attempt_budget_s, fails otherwise.
    assert clamped.check_retry_wall_budget(30.0, turn=2) is None
    retry_detail = clamped.check_retry_wall_budget(75.0, turn=2)
    assert retry_detail is not None
    assert "insufficient episode wall budget for retry on turn 2" in retry_detail

    # Wall budget at or below min_attempt_budget_s blocks new attempts.
    exhausted = _RetryBudget(
        turn_timeout_s=600.0,
        wall_timeout_s=100.0,
        started=now - 95.0,  # ~5s remaining <= 10s min_attempt_budget_s
    )
    timeout_none, exhausted_detail = exhausted.compute_attempt_timeout_s(
        turn=3, attempt_index=2
    )
    assert timeout_none is None
    assert exhausted_detail is not None
    assert "exhausted before turn 3 attempt 2" in exhausted_detail


def test_run_turn_with_retries_succeeds_after_retries_and_tracks_counts() -> None:
    async def _run() -> None:
        calls = 0
        seen_timeouts: list[float | None] = []

        async def _op(attempt_timeout_s: float | None) -> BackendTurnResult:
            nonlocal calls
            calls += 1
            seen_timeouts.append(attempt_timeout_s)
            if calls == 1:
                return BackendTurnResult(
                    status="error", error="503 overloaded", retryable=True
                )
            if calls == 2:
                return BackendTurnResult(
                    status="error", error="stream disconnected", retryable=True
                )
            return BackendTurnResult(code="x = 1", status="completed")

        budget = _RetryBudget(
            turn_timeout_s=10.0,
            max_retries=3,
            backoffs_s=(0.0, 0.0),
        )
        (
            result,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(_op, budget=budget, turn=1)
        assert result is not None and result.code == "x = 1"
        assert halt_reason is None
        assert halt_detail is None
        assert calls == 3
        assert seen_timeouts == [10.0, 10.0, 10.0]
        assert retries_used == 2
        assert cap_retries == 0

    asyncio.run(_run())


def test_run_turn_with_retries_non_retryable_and_exhaustion() -> None:
    async def _run() -> None:
        # Non-retryable error returns immediately on first attempt.
        calls_auth = 0

        async def _auth_fail(_: float | None) -> BackendTurnResult:
            nonlocal calls_auth
            calls_auth += 1
            return BackendTurnResult(
                status="error", error="unauthorized", retryable=False
            )

        (
            res_auth,
            halt_auth,
            detail_auth,
            retries_auth,
            cap_auth,
        ) = await run_turn_with_retries(
            _auth_fail,
            budget=_RetryBudget(max_retries=3, backoffs_s=(0.0,)),
            turn=0,
        )
        assert res_auth is not None
        assert res_auth.status == "error"
        assert res_auth.error == "unauthorized"
        assert halt_auth is None
        assert detail_auth is None
        assert calls_auth == 1
        assert retries_auth == 0
        assert cap_auth == 0

        # Transient error exhausting max_retries returns error result after retries.
        calls_exhaust = 0

        async def _always_503(_: float | None) -> BackendTurnResult:
            nonlocal calls_exhaust
            calls_exhaust += 1
            return BackendTurnResult(
                status="error", error="service unavailable", retryable=True
            )

        res_ex, halt_ex, detail_ex, retries_ex, cap_ex = await run_turn_with_retries(
            _always_503,
            budget=_RetryBudget(max_retries=2, backoffs_s=(0.0,)),
            turn=2,
        )
        assert res_ex is not None
        assert res_ex.status == "error"
        assert res_ex.error == "service unavailable"
        assert halt_ex is None
        assert detail_ex is None
        assert calls_exhaust == 3
        assert retries_ex == 2
        assert cap_ex == 0

    asyncio.run(_run())


def test_run_turn_with_retries_wall_budget_exhaustion() -> None:
    async def _run() -> None:
        now = time.monotonic()

        # Wall budget exhausted before first attempt -> wall_budget_exhausted.
        budget_before = _RetryBudget(
            turn_timeout_s=60.0,
            wall_timeout_s=100.0,
            started=now - 95.0,
            max_retries=2,
        )

        async def _noop(_: float | None) -> BackendTurnResult:
            return BackendTurnResult(code="x = 1", status="completed")

        (
            res_before,
            halt_before,
            detail_before,
            retries_before,
            cap_before,
        ) = await run_turn_with_retries(_noop, budget=budget_before, turn=0)
        assert res_before is None
        assert halt_before == "wall_budget_exhausted"
        assert detail_before is not None
        assert "exhausted before turn 0 attempt 1" in detail_before
        assert retries_before == 0
        assert cap_before == 0

        # Wall budget insufficient for retry backoff -> retry_wall_budget_exhausted.
        budget_retry = _RetryBudget(
            turn_timeout_s=60.0,
            wall_timeout_s=100.0,
            started=now - 70.0,  # ~30s remaining, min_attempt=10s
            max_retries=2,
            backoffs_s=(25.0,),  # 30 - 25 = 5 <= 10 -> blocked
        )

        async def _fail_once(_: float | None) -> BackendTurnResult:
            return BackendTurnResult(status="error", error="overloaded", retryable=True)

        (
            res_retry,
            halt_retry,
            detail_retry,
            retries_retry,
            cap_retry,
        ) = await run_turn_with_retries(_fail_once, budget=budget_retry, turn=1)
        assert res_retry is None
        assert halt_retry == "retry_wall_budget_exhausted"
        assert detail_retry is not None
        assert "insufficient episode wall budget" in detail_retry
        assert retries_retry == 0
        assert cap_retry == 0

    asyncio.run(_run())


def test_stop_event_interrupts_wait_and_cancels_retry_loop() -> None:
    async def _run() -> None:
        # 1. Pre-set threading.Event cancels before attempt.
        pre_stop = threading.Event()
        pre_stop.set()
        called = False

        async def _should_not_run(_: float | None) -> BackendTurnResult:
            nonlocal called
            called = True
            return BackendTurnResult(code="nope", status="completed")

        (
            res_pre,
            halt_pre,
            detail_pre,
            retries_pre,
            cap_pre,
        ) = await run_turn_with_retries(
            _should_not_run,
            budget=_RetryBudget(stop_event=pre_stop),
            turn=0,
        )
        assert res_pre is None
        assert halt_pre == "cancelled"
        assert detail_pre == "cancelled"
        assert retries_pre == 0
        assert cap_pre == 0
        assert called is False

        # 2. threading.Event set during backoff wakes wait_with_stop promptly.
        thread_stop_retry = threading.Event()

        async def _fail_transient(_: float | None) -> BackendTurnResult:
            return BackendTurnResult(status="error", error="overloaded", retryable=True)

        started = time.monotonic()
        retry_timer = threading.Timer(0.03, thread_stop_retry.set)
        retry_timer.start()
        try:
            (
                res_wait,
                halt_wait,
                detail_wait,
                retries_wait,
                cap_wait,
            ) = await run_turn_with_retries(
                _fail_transient,
                budget=_RetryBudget(
                    max_retries=3,
                    backoffs_s=(10.0,),
                    stop_event=thread_stop_retry,
                ),
                turn=0,
            )
        finally:
            retry_timer.cancel()
        assert res_wait is None
        assert halt_wait == "cancelled"
        assert detail_wait == "cancelled"
        assert retries_wait == 1
        assert cap_wait == 0
        assert time.monotonic() - started < 3.0

        # 3. threading.Event also interrupts wait_with_stop promptly.
        thread_stop = threading.Event()
        timer = threading.Timer(0.03, thread_stop.set)
        timer.start()
        try:
            t0 = time.monotonic()
            interrupted = await wait_with_stop(10.0, thread_stop)
            assert interrupted is True
            assert time.monotonic() - t0 < 3.0
        finally:
            timer.cancel()

    asyncio.run(_run())


def test_capacity_retries_track_cap_retries() -> None:
    default_budget = _RetryBudget()
    assert default_budget.backoffs_s == DEFAULT_RETRY_BACKOFFS_S
    assert 30.0 <= default_budget.compute_backoff_s(0) <= 35.0

    async def _run() -> None:
        calls = 0

        async def _op(_: float | None) -> BackendTurnResult:
            nonlocal calls
            calls += 1
            if calls < 3:
                return BackendTurnResult(
                    status="error",
                    error="server at capacity",
                    retryable=True,
                    is_capacity=True,
                )
            return BackendTurnResult(code="ok", status="completed")

        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(
            _op,
            budget=_RetryBudget(backoffs_s=(0.0,)),
            turn=0,
        )
        assert res is not None and res.code == "ok"
        assert halt_reason is None
        assert halt_detail is None
        assert retries_used == 2
        assert cap_retries == 2

    asyncio.run(_run())


def test_clamped_wall_timeout_reports_wall_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )

        async def _slow(attempt_timeout_s: float | None) -> BackendTurnResult:
            now[0] += (attempt_timeout_s or 1.0) + 0.1
            return BackendTurnResult(
                status="error", error="request timed out", retryable=True
            )

        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(
            _slow, budget=budget, turn=1, has_executed_cells=True
        )
        assert res is None
        assert halt_reason == "wall_budget_exhausted"
        assert halt_detail is not None
        assert "exhausted during turn 1 attempt 1" in halt_detail
        assert retries_used == 0
        assert cap_retries == 0

    asyncio.run(_run())


def test_build_stop_info_categories_and_handoff_defaults() -> None:
    from rpent.planner.base import PlannerResult, exploration_handoff
    from rpent.planner.stop import STOP_CATEGORIES

    for reason, expected_cat, expected_delivery, expected_certain in (
        ("finish", "finish", True, True),
        ("native_task_success", "finish", True, True),
        ("operator_finished", "finish", True, True),
        ("model_output", "completed", True, True),
        ("model_returned_without_code", "error", False, True),
        ("wall_budget_exhausted", "timeout", True, True),
        ("timeout", "timeout", True, True),
        ("response_truncated", "budget", True, True),
        ("act_call_limit", "budget", True, True),
        ("no_code_budget", "budget", True, True),
        ("request_limit", "budget", True, True),
        ("retry_wall_budget_exhausted", "error", False, True),
        ("host_error", "error", False, True),
        ("planner_error", "error", False, True),
        ("execution_state_unknown", "error", False, False),
        ("cancelled", "cancelled", True, True),
        ("token_window_exceeded", "budget", True, True),
        ("tool_limit", "budget", True, True),
    ):
        info = build_stop_info(reason=reason)
        assert info["category"] in STOP_CATEGORIES
        assert info["category"] == expected_cat
        assert info["result_delivery_complete"] is expected_delivery
        assert info["execution_certain"] is expected_certain
        assert info["allow_new_session"] is False
        assert info["cleanup_complete"] is True
        assert info["process_interrupted"] is False
        assert "error_preceded_cancel" not in info

        handoff = exploration_handoff(PlannerResult(stop_info=info))
        assert handoff == "stop"

    # Explicit allow_new_session=True is still honored when caller requests it.
    explicit_allow = build_stop_info(
        reason="wall_budget_exhausted", allow_new_session=True
    )
    assert explicit_allow["allow_new_session"] is True
    assert exploration_handoff(PlannerResult(stop_info=explicit_allow)) == "recover"

    # execution_state_unknown forces execution_certain=False even if True is passed.
    unknown_state = build_stop_info(
        reason="execution_state_unknown", execution_certain=True
    )
    assert unknown_state["execution_certain"] is False

    # process_interrupted=True forces result_delivery_complete=False.
    flagged = build_stop_info(
        reason="cancelled",
        process_interrupted=True,
    )
    assert flagged["process_interrupted"] is True
    assert flagged["result_delivery_complete"] is False


def test_run_turn_with_retries_non_retryable_precedence_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )
        seen_timeouts: list[float | None] = []

        async def _post_accept_op(attempt_timeout_s: float | None) -> BackendTurnResult:
            seen_timeouts.append(attempt_timeout_s)
            now[0] += 1.5
            return BackendTurnResult(
                status="error",
                error="post-accept timeout with incomplete cleanup",
                retryable=False,
            )

        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(_post_accept_op, budget=budget, turn=1)
        assert res is not None
        assert res.status == "error"
        assert res.error == "post-accept timeout with incomplete cleanup"
        assert halt_reason is None
        assert halt_detail is None
        assert retries_used == 0
        assert cap_retries == 0
        assert len(seen_timeouts) == 1
        assert seen_timeouts[0] is not None and seen_timeouts[0] > 0

    asyncio.run(_run())


def test_clamped_wall_timeout_respects_has_executed_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        # 0 cells executed -> retry_wall_budget_exhausted.
        budget_zero = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )

        async def _slow(attempt_timeout_s: float | None) -> BackendTurnResult:
            now[0] += (attempt_timeout_s or 1.0) + 0.1
            return BackendTurnResult(
                status="error", error="request timed out", retryable=True
            )

        res_zero, halt_zero, _, _, _ = await run_turn_with_retries(
            _slow,
            budget=budget_zero,
            turn=0,
            has_executed_cells=False,
        )
        assert res_zero is None
        assert halt_zero == "retry_wall_budget_exhausted"

        # >=1 cells executed -> wall_budget_exhausted.
        budget_nonzero = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )
        res_nonzero, halt_nonzero, _, _, _ = await run_turn_with_retries(
            _slow,
            budget=budget_nonzero,
            turn=1,
            has_executed_cells=True,
        )
        assert res_nonzero is None
        assert halt_nonzero == "wall_budget_exhausted"

    asyncio.run(_run())


def test_clamped_wall_timeout_on_retry_attempt_sets_retry_wall_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        calls = 0

        async def _transient_then_timeout(
            attempt_timeout_s: float | None,
        ) -> BackendTurnResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                return BackendTurnResult(
                    status="error", error="overloaded", retryable=True
                )
            now[0] += (attempt_timeout_s or 1.0) + 0.1
            return BackendTurnResult(
                status="error", error="request timed out", retryable=True
            )

        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )
        res, halt_reason, _, retries_used, cap_retries = await run_turn_with_retries(
            _transient_then_timeout,
            budget=budget,
            turn=1,
            has_executed_cells=True,
        )
        assert calls == 2
        assert res is None
        assert halt_reason == "retry_wall_budget_exhausted"
        assert retries_used == 1
        assert cap_retries == 0

    asyncio.run(_run())


def test_unbounded_capacity_retries_capped_when_wall_timeout_is_none() -> None:
    unbounded_budget = _RetryBudget(
        wall_timeout_s=None,
        backoffs_s=(0.0,),
    )
    assert (
        unbounded_budget.effective_max_capacity_retries()
        == DEFAULT_UNBOUNDED_CAPACITY_RETRIES
    )

    wall_bounded_budget = _RetryBudget(
        wall_timeout_s=60.0,
        backoffs_s=(0.0,),
    )
    assert wall_bounded_budget.effective_max_capacity_retries() is None

    async def _run() -> None:
        calls = 0

        async def _always_at_capacity(_: float | None) -> BackendTurnResult:
            nonlocal calls
            calls += 1
            return BackendTurnResult(
                status="error",
                error="503 server at capacity",
                retryable=True,
                is_capacity=True,
            )

        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(
            _always_at_capacity,
            budget=unbounded_budget,
            turn=1,
        )
        assert res is not None
        assert res.status == "error"
        assert "at capacity" in (res.error or "")
        assert halt_reason is None
        assert halt_detail is None
        assert calls == DEFAULT_UNBOUNDED_CAPACITY_RETRIES + 1
        assert retries_used == DEFAULT_UNBOUNDED_CAPACITY_RETRIES
        assert cap_retries == DEFAULT_UNBOUNDED_CAPACITY_RETRIES

    asyncio.run(_run())


def test_clamped_wall_detects_wrapped_sdk_timeout_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        async def _wrapped_timeout(_: float | None) -> BackendTurnResult:
            now[0] += 0.95
            return BackendTurnResult(
                status="error",
                error="upstream error: ReadTimeout",
                retryable=True,
            )

        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )
        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(
            _wrapped_timeout,
            budget=budget,
            turn=1,
            has_executed_cells=True,
        )
        assert res is None
        assert halt_reason == "wall_budget_exhausted"
        assert halt_detail is not None
        assert retries_used == 0
        assert cap_retries == 0

    asyncio.run(_run())


def test_extract_error_signals_tracks_context_suppress_and_cycles() -> None:
    # Implicit __context__ (not suppressed) is inspected for error classification.
    try:
        try:
            raise _StatusError("rate limited", status_code=429)
        except _StatusError:
            raise RuntimeError("wrapper without explicit cause")
    except RuntimeError as exc:
        assert exc.__cause__ is None
        assert exc.__context__ is not None
        assert classify_error(exc) == ("transient", False)

    # Non-retryable __context__ takes precedence over transient outer message.
    try:
        try:
            raise _StatusError("invalid key", status_code=401)
        except _StatusError:
            raise RuntimeError("stream disconnected")
    except RuntimeError as exc:
        assert classify_error(exc) == ("non_retryable", False)

    # Suppressed __context__ (`raise ... from None`) is NOT inspected.
    try:
        try:
            raise _StatusError("upstream 503", status_code=503)
        except _StatusError:
            raise ValueError("local validation error") from None
    except ValueError as exc:
        assert exc.__suppress_context__ is True
        assert classify_error(exc) == ("unknown", False)

    # Cyclic __cause__ / __context__ references terminate safely without recursion error.
    a = RuntimeError("outer")
    b = RuntimeError("inner")
    a.__cause__ = b
    b.__context__ = a
    assert classify_error(a) == ("unknown", False)


def test_is_capacity_error_traverses_context_and_respects_non_retryable() -> None:
    """classify_error capacity flag walks __context__ (unless suppressed) and respects non_retryable."""
    # Implicit __context__ (raised inside except without `from`) carries capacity message.
    try:
        try:
            raise _StatusError("503 server is at capacity", status_code=503)
        except _StatusError:
            raise RuntimeError("outer wrapper without explicit cause")
    except RuntimeError as exc:
        assert exc.__cause__ is None
        assert exc.__context__ is not None
        assert classify_error(exc) == ("transient", True)

    # Suppressed __context__ (`raise ... from None`) is not treated as capacity error.
    try:
        try:
            raise _StatusError("server is at capacity", status_code=503)
        except _StatusError:
            raise ValueError("local error") from None
    except ValueError as exc:
        assert classify_error(exc)[1] is False

    # Non-retryable error takes precedence over capacity tokens.
    try:
        try:
            raise _StatusError("server is at capacity", status_code=401)
        except _StatusError:
            raise RuntimeError("auth failure")
    except RuntimeError as exc:
        assert classify_error(exc) == ("non_retryable", False)

    # Supported capacity phrases.
    for msg in (
        "Model is at capacity, retry later",
        "Capacity exceeded for region",
        "Service over capacity",
        "The server is overloaded right now",
    ):
        assert classify_error(RuntimeError(msg)) == ("transient", True)


def test_classify_error_400_404_405_422_text_with_timeout_is_non_retryable() -> None:
    """Text-only 400/404/405/422 errors mentioning 'timeout' are non_retryable."""
    for msg in (
        "HTTP 400 Bad Request: invalid timeout parameter",
        "status code: 404 not found while fetching timeout config",
        "405 Method Not Allowed (timeout)",
        "HTTP 422 Unprocessable Entity: timeout must be positive",
    ):
        assert classify_error(msg) == ("non_retryable", False), msg


def test_run_turn_with_retries_timeout_while_stopped_returns_cancelled() -> None:
    """Timeout racing with stop_event returns cancelled halt reason."""

    async def _run() -> None:
        stop_event = threading.Event()
        budget = _RetryBudget(
            turn_timeout_s=0.05,
            wall_timeout_s=None,
            max_retries=2,
            backoffs_s=(0.0,),
            stop_event=stop_event,
        )

        async def _timeout_and_stop(_timeout: float | None) -> BackendTurnResult:
            stop_event.set()
            return BackendTurnResult(
                status="error", error="same-tick timeout", retryable=True
            )

        (
            res,
            halt_reason,
            halt_detail,
            retries_used,
            cap_retries,
        ) = await run_turn_with_retries(
            _timeout_and_stop,
            budget=budget,
            turn=1,
        )

        assert res is None
        assert halt_reason == "cancelled"
        assert halt_detail == "cancelled"
        assert retries_used == 0
        assert cap_retries == 0

    asyncio.run(_run())


def test_retry_budget_rejects_invalid_backoff_values() -> None:
    """_RetryBudget validates backoffs_s."""
    for bad in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "1.0"):
        with pytest.raises(ValueError, match="backoffs_s"):
            _RetryBudget(backoffs_s=(bad,))  # type: ignore[arg-type]


def test_retry_module_has_no_openai_codex_dependency_and_classifies_capacity_generically() -> (
    None
):
    """retry.py does not import openai_codex and classify_error works generically."""
    import ast
    from pathlib import Path

    from rpent.planner.driver import retry as retry_mod

    source_path = Path(retry_mod.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("openai_codex"), (
                    f"retry.py must not import {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("openai_codex"), (
                f"retry.py must not import from {module}"
            )

    # Generic capacity classification works across strings, dicts, and exceptions.
    assert classify_error("502 bad gateway from upstream") == ("transient", False)
    assert classify_error("upstream server is overloaded") == ("transient", True)
    assert classify_error({"codex_error_info": "serverOverloaded"}) == (
        "transient",
        True,
    )
    assert classify_error({"codex_error_info": {"policyCapacityUnavailable": {}}}) == (
        "transient",
        True,
    )
    assert classify_error(RuntimeError("503 service over capacity")) == (
        "transient",
        True,
    )

    # Non-retryable statuses/codes still take precedence over capacity text.
    assert classify_error(
        {"status_code": 401, "message": "server is overloaded, at capacity"}
    ) == ("non_retryable", False)
    assert classify_error("ValueError: invalid schema") == ("unknown", False)


def test_run_turn_with_retries_stops_when_can_retry_returns_false() -> None:
    """run_turn_with_retries does not retry in-place when can_retry() returns False."""
    attempts = 0
    side_effect_happened = False

    async def _submit(timeout_s: float | None) -> BackendTurnResult:
        del timeout_s
        nonlocal attempts, side_effect_happened
        attempts += 1
        side_effect_happened = True
        return BackendTurnResult(
            status="error", error="503 unavailable", retryable=True
        )

    budget = _RetryBudget(max_retries=3, backoffs_s=(0.0,))
    res, stop_reason, stop_detail, retries_used, cap_retries = asyncio.run(
        run_turn_with_retries(
            _submit,
            budget=budget,
            turn=1,
            can_retry=lambda: not side_effect_happened,
        )
    )
    assert attempts == 1
    assert res is not None and res.status == "error"
    assert stop_reason is None
    assert stop_detail is None
    assert retries_used == 0
    assert cap_retries == 0


def test_is_context_window_error_and_truncation() -> None:
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    assert is_context_window_error(RuntimeError("context_length_exceeded")) is True
    assert is_context_window_error("maximum context length exceeded") is True
    assert is_context_window_error({"code": "prompt_too_long"}) is True
    assert is_context_window_error(RuntimeError("rate limit exceeded")) is False

    trunc_exc = UnexpectedModelBehavior(
        "Exceeded token limit before any response was generated"
    )
    assert is_response_truncation(trunc_exc) is True
    assert is_response_truncation(UnexpectedModelBehavior("bad output")) is False


def test_can_retry_checked_before_clamped_wall_halt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("rpent.planner.driver.retry.time.monotonic", lambda: now[0])

    async def _run() -> None:
        async def _timeout_attempt(_: float | None) -> BackendTurnResult:
            now[0] += 0.95
            return BackendTurnResult(
                status="error",
                error="TimeoutError: timed out",
                retryable=True,
            )

        budget = _RetryBudget(
            turn_timeout_s=10.0,
            wall_timeout_s=1.0,
            started=now[0],
            max_retries=3,
            backoffs_s=(0.0,),
        )
        res, halt_reason, halt_detail, _, _ = await run_turn_with_retries(
            _timeout_attempt,
            budget=budget,
            turn=1,
            can_retry=lambda: False,
        )
        assert res is not None
        assert halt_reason is None
        assert halt_detail is None

    asyncio.run(_run())
