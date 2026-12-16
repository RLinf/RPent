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

"""Unit tests for structured Codex error classification in codex_errors.py."""

from __future__ import annotations

from enum import Enum
from types import SimpleNamespace
from typing import Any

import openai_codex
import pytest

from rpent.planner.driver.retry import (
    _NON_RETRYABLE_CODEX_CODES,
    _TRANSIENT_CODEX_CODES,
    classify_error,
)

NON_RETRYABLE_CODES: tuple[str, ...] = (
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
)

TRANSIENT_CODES: tuple[str, ...] = (
    "ratelimitexceeded",
    "flexunavailable",
    "serveroverloaded",
    "policycapacityunavailable",
    "internalservererror",
    "responsestreamdisconnected",
    "responsetoomanyfailedattempts",
    "httpconnectionfailed",
    "responsestreamconnectionfailed",
)


class _CodeEnum(Enum):
    RATE_LIMIT = "rate_limit_exceeded"
    UNAUTHORIZED = "Unauthorized"


class _FakeModelPayload:
    """Mimic a Pydantic model with ``model_fields`` for ``_collect_codex_info``."""

    model_fields = {"httpStatusCode": object(), "rateLimitExceeded": object()}

    def __init__(
        self,
        *,
        httpStatusCode: int | None = None,
        rateLimitExceeded: Any = None,
    ) -> None:
        self.httpStatusCode = httpStatusCode
        self.rateLimitExceeded = rateLimitExceeded


class _FakeRootWrapper:
    """Mimic a Pydantic RootModel unwrapped by ``rpent.planner.utils.sdk.unwrap``."""

    def __init__(self, root: Any) -> None:
        self.root = root


def test_codex_code_table_sizes() -> None:
    """Guard against accidental drops in the 15 non-retryable and 9 transient codes."""
    assert len(_NON_RETRYABLE_CODEX_CODES) == 15
    assert set(NON_RETRYABLE_CODES) == set(_NON_RETRYABLE_CODEX_CODES)
    assert len(_TRANSIENT_CODEX_CODES) == 9
    assert set(TRANSIENT_CODES) == set(_TRANSIENT_CODEX_CODES)


@pytest.mark.parametrize("code", NON_RETRYABLE_CODES)
def test_all_15_non_retryable_codex_codes(code: str) -> None:
    """Every non-retryable Codex error code classifies as non_retryable."""
    payload = {"codex_error_info": code}
    assert classify_error(payload) == ("non_retryable", False)


@pytest.mark.parametrize("code", TRANSIENT_CODES)
def test_all_9_transient_codex_codes(code: str) -> None:
    """Every transient Codex error code classifies as transient, with capacity codes flagged."""
    payload = {"codex_error_info": code}
    expected_capacity = code in {"policycapacityunavailable", "serveroverloaded"}
    assert classify_error(payload) == ("transient", expected_capacity)


def test_nested_codex_error_info_and_camelcase_normalization() -> None:
    """Support nested codex_error_info, camelCase keys, snake_case values, and Enums."""
    # camelCase codexErrorInfo + snake_case string
    assert classify_error({"codexErrorInfo": "rate_limit_exceeded"}) == (
        "transient",
        False,
    )

    # Nested dict key inside codexErrorInfo (e.g. {"httpConnectionFailed": {"httpStatusCode": 503}})
    assert classify_error(
        {"codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 503}}}
    ) == ("transient", False)

    # Nested under "error" -> "codexErrorInfo" -> "context_window_exceeded"
    assert classify_error(
        {"error": {"codexErrorInfo": {"context_window_exceeded": {"limit": 128000}}}}
    ) == ("non_retryable", False)

    # Enum values inside codex_error_info
    assert classify_error({"codex_error_info": _CodeEnum.RATE_LIMIT}) == (
        "transient",
        False,
    )
    assert classify_error({"codex_error_info": _CodeEnum.UNAUTHORIZED}) == (
        "non_retryable",
        False,
    )

    # Unwrapped root model + model_fields object
    wrapped = _FakeRootWrapper(
        SimpleNamespace(
            codexErrorInfo=_FakeModelPayload(
                httpStatusCode=503, rateLimitExceeded={"retryAfter": 1}
            )
        )
    )
    assert classify_error(wrapped) == ("transient", False)

    # Exception carrying codexErrorInfo and httpStatusCode attributes
    exc = RuntimeError("upstream failed")
    exc.codexErrorInfo = "organization_spend_limit_exceeded"  # type: ignore[attr-defined]
    assert classify_error(exc) == ("non_retryable", False)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422, 451])
@pytest.mark.parametrize(
    "key", ["http_status_code", "httpStatusCode", "status_code", "statusCode"]
)
def test_http_4xx_non_retryable_statuses(status: int, key: str) -> None:
    """4xx statuses other than 408 and 429 are classified as non_retryable."""
    assert classify_error({key: status}) == ("non_retryable", False)
    assert classify_error({"codex_error_info": {key: status}}) == (
        "non_retryable",
        False,
    )


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
@pytest.mark.parametrize(
    "key", ["http_status_code", "httpStatusCode", "status_code", "statusCode"]
)
def test_http_408_429_5xx_transient_statuses(status: int, key: str) -> None:
    """408, 429, and 5xx statuses are classified as transient."""
    assert classify_error({key: status}) == ("transient", False)
    assert classify_error({"codexErrorInfo": {key: status}}) == (
        "transient",
        False,
    )


def test_non_retryable_takes_precedence_over_transient_and_capacity() -> None:
    """Permanent 4xx or non-retryable codes override transient/capacity hints."""
    mixed_status = {
        "codex_error_info": "ratelimitexceeded",
        "http_status_code": 401,
        "message": "Server at capacity, try again",
    }
    assert classify_error(mixed_status) == ("non_retryable", False)

    mixed_code = {
        "codex_error_info": "bad_request",
        "httpStatusCode": 503,
        "message": "at capacity",
    }
    assert classify_error(mixed_code) == ("non_retryable", False)


def test_capacity_pattern_detection() -> None:
    """Capacity error text triggers is_capacity=True."""
    payload = {
        "message": "The selected model is currently AT CAPACITY. Please retry.",
        "will_retry": True,
    }
    assert classify_error(payload) == ("transient", True)

    # Nested additionalDetails text also triggers capacity detection.
    nested = {"error": {"additionalDetails": "Upstream pool at capacity"}}
    assert classify_error(nested) == ("transient", True)


def test_exception_types_and_text_patterns() -> None:
    """Transport/network exceptions and known text patterns classify accurately."""
    for exc in (
        openai_codex.TransportClosedError("eof"),
        ConnectionResetError("reset"),
        TimeoutError("timed out"),
        BrokenPipeError("broken"),
        EOFError("unexpected eof"),
    ):
        assert classify_error(exc) == ("transient", False)

    assert classify_error("Invalid API key provided") == ("non_retryable", False)
    assert classify_error("Codex post-accept interrupt timed out after 15s") == (
        "non_retryable",
        False,
    )
    assert classify_error("Codex turn ended with unexpected status 'weird'") == (
        "non_retryable",
        False,
    )
    assert classify_error("502 bad gateway from upstream") == (
        "transient",
        False,
    )


def test_unknown_error_classification() -> None:
    """Unrecognized errors classify as unknown without capacity flag."""
    assert classify_error("some unrecognized failure") == ("unknown", False)


@pytest.mark.parametrize(
    "text",
    [
        "401",
        "403",
        "HTTP 401",
        "HTTP status 403",
        "status code: 403",
        "unexpected status 401",
        "403 Forbidden",
        "401 Unauthorized",
    ],
)
def test_plain_text_non_retryable_http_status_regex(text: str) -> None:
    """Plain-text HTTP 401/403 messages classify as non_retryable."""
    assert classify_error(text) == ("non_retryable", False)


@pytest.mark.parametrize(
    "text",
    [
        "408",
        "429",
        "500",
        "502",
        "503",
        "504",
        "HTTP 503",
        "status_code=429",
        "status code: 504",
        "503 Service Unavailable",
        "429 Too Many Requests",
    ],
)
def test_plain_text_transient_http_status_regex(text: str) -> None:
    """Plain-text HTTP 408/429/5xx messages classify as transient."""
    assert classify_error(text) == ("transient", False)


def test_exception_response_status_code_extraction() -> None:
    """httpx/requests-style exceptions carrying exc.response.status_code are classified."""

    class _WrappedHttpError(RuntimeError):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.response = SimpleNamespace(status_code=status_code)

    assert classify_error(_WrappedHttpError("request failed", 403)) == (
        "non_retryable",
        False,
    )
    assert classify_error(_WrappedHttpError("request failed", 401)) == (
        "non_retryable",
        False,
    )
    assert classify_error(_WrappedHttpError("request failed", 503)) == (
        "transient",
        False,
    )
    assert classify_error(_WrappedHttpError("request failed", 429)) == (
        "transient",
        False,
    )


@pytest.mark.parametrize(
    "text",
    [
        "Request unauthorized for workspace",
        "403 access forbidden by policy",
        "Monthly quota exceeded for account",
        "Account usage limit exceeded",
        "You have hit your usage limit for today",
        "Organization spend limit exceeded",
        "error: usage_limit_exceeded for workspace",
        "api_key_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "organization_spend_limit_exceeded",
        "session_budget_exceeded while running turn",
        "authentication_failed: bad token",
    ],
)
def test_non_retryable_text_tokens(text: str) -> None:
    """Quota, usage/spend limit, unauthorized, and forbidden texts are non_retryable."""
    assert classify_error(text) == ("non_retryable", False)


@pytest.mark.parametrize(
    "text",
    [
        "server_overloaded: please retry later",
        "response_stream_disconnected while reading events",
        "http_connection_failed to upstream endpoint",
        "stream closed before response completed",
        "reconnecting after dropped socket",
        "workspace routing failure",
    ],
)
def test_delegated_retry_transient_text_tokens(text: str) -> None:
    """Transient tokens from retry.classify_error are inherited by codex_errors."""
    assert classify_error(text) == ("transient", False)


def test_walk_codex_error_follows_context_respects_suppress_and_guards_cycles() -> None:
    """_walk_codex_error walks __context__ unless suppressed and avoids cycles."""
    # Implicit exception chaining (__context__) carries transient signal.
    try:
        try:
            inner = RuntimeError("upstream unavailable")
            inner.http_status_code = 503  # type: ignore[attr-defined]
            raise inner
        except RuntimeError:
            raise RuntimeError("outer wrapper without explicit from")
    except RuntimeError as outer:
        assert outer.__cause__ is None
        assert outer.__context__ is not None
        assert classify_error(outer) == ("transient", False)

    # Implicit chaining with non_retryable inner code propagates non_retryable.
    try:
        try:
            inner_nr = RuntimeError("quota hit")
            inner_nr.codex_error_info = "usage_limit_exceeded"  # type: ignore[attr-defined]
            raise inner_nr
        except RuntimeError:
            raise RuntimeError("wrapped failure")
    except RuntimeError as outer_nr:
        assert classify_error(outer_nr) == ("non_retryable", False)

    # `raise ... from None` sets __suppress_context__ = True; inner context is ignored.
    try:
        try:
            inner_suppressed = RuntimeError("server at capacity")
            inner_suppressed.http_status_code = 503  # type: ignore[attr-defined]
            raise inner_suppressed
        except RuntimeError:
            raise RuntimeError("opaque suppressed error") from None
    except RuntimeError as suppressed:
        assert suppressed.__suppress_context__ is True
        assert classify_error(suppressed) == ("unknown", False)

    # Cyclic __context__ / __cause__ references terminate cleanly without RecursionError.
    cyc_a = RuntimeError("cycle a")
    cyc_b = RuntimeError("cycle b")
    cyc_a.__context__ = cyc_b
    cyc_b.__context__ = cyc_a
    cyc_a.__cause__ = cyc_b
    assert classify_error(cyc_a) == ("unknown", False)


@pytest.mark.parametrize(
    "payload",
    [
        {"codex_error_info": "policy_capacity_unavailable"},
        {"codexErrorInfo": "server_overloaded"},
        "upstream capacity exceeded; please retry",
        "backend is over capacity right now",
        "503 server is overloaded",
    ],
)
def test_capacity_detection_aligned_with_retry_tokens_and_codex_codes(
    payload: Any,
) -> None:
    """Structured capacity codes and retry capacity phrases trigger capacity=True."""
    kind, is_capacity = classify_error(payload)
    assert kind == "transient"
    assert is_capacity is True
