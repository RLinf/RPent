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

"""Offline unit tests for stateless API error classification and retry gating."""

from __future__ import annotations

from typing import Any

import pytest

from rpent.planner.stateless.contracts import BackendTurnResult
from rpent.planner.stateless.retry import _is_transient_turn_error, classify_error


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        (
            ({"http_status_code": 403, "message": "503 Service Unavailable"},),
            "non_retryable",
        ),
        (({"status_code": 503, "message": "503 Service Unavailable"},), "transient"),
        (("HTTP status 408 Request Timeout",), "transient"),
        (("order_id=429001 failed",), "unknown"),
        (("request_id=401999 timed out",), "transient"),
        (("invalid_api_key: 503 Service Unavailable",), "non_retryable"),
    ],
)
def test_classify_error_precedence(inputs: tuple[Any, ...], expected: str) -> None:
    assert classify_error(*inputs) == expected


@pytest.mark.parametrize(
    "result",
    [
        BackendTurnResult(
            code="x = 1",
            accepted_cell={"accepted": True, "cell_id": "cell_000001"},
            status="error",
            error="503 Service Unavailable",
            retryable=True,
        ),
        BackendTurnResult(
            code=None,
            status="error",
            error="503 Service Unavailable",
            retryable=True,
            metadata={"non_retryable": True},
        ),
        BackendTurnResult(
            code=None, status="error", error="usageLimitExceeded", retryable=True
        ),
    ],
)
def test_is_transient_turn_error_vetoes_accepted_or_permanent(
    result: BackendTurnResult,
) -> None:
    assert _is_transient_turn_error(result) is False


def test_is_transient_turn_error_classifies_http_timeout_as_transient() -> None:
    res = BackendTurnResult(
        code=None, status="error", error="HTTP 408 Request Timeout", retryable=False
    )
    assert _is_transient_turn_error(res) is True
