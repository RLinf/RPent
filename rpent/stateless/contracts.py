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

"""Contracts, validation, submission gate, and budgets for stateless code policy."""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.planner.capabilities import InputTokenBudgetExceeded

PYTHON_TOOL_NAME = "python"
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_MAX_CELLS = 120
DEFAULT_MAX_DATA_BYTES = 256 * 1024 * 1024
DEFAULT_STATELESS_CODE_TIMEOUT_S = 600.0
DEFAULT_STATELESS_CODE_MAX_CALLS = 32
DEFAULT_MAX_SUBMISSION_RETRIES = 3
DEFAULT_TURN_RETRIES = 3
DEFAULT_CAPACITY_FAST_RETRIES: int | None = None
DEFAULT_TURN_RETRY_BACKOFF_S = 30.0
DEFAULT_TURN_RETRY_MAX_BACKOFF_S = 240.0
DEFAULT_MIN_ATTEMPT_BUDGET_S = 30.0
DEFAULT_CODEX_STREAM_MAX_RETRIES = 0
DEFAULT_CODEX_REQUEST_MAX_RETRIES = 0
DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S = 0.8
CAPACITY_FAST_RETRY_PATTERNS: tuple[str, ...] = ("at capacity",)

PYTHON_TOOL_DESCRIPTION = (
    "Submit exactly one complete Python cell. This only validates and queues "
    "code; accepted is NOT an execution result. The host ends this model turn, "
    "then executes the cell. Results and current images arrive in the next "
    "decision. Do not resubmit accepted code."
)

# Enforce the 64 KiB byte limit host-side (validate_program / CodePolicySession);
# emitting a large JSON Schema maxLength causes severe constrained-decoding overhead.
PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "minLength": 1,
        }
    },
    "required": ["code"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class StatelessLimits:
    """Task-level and per-cell execution limits reported in every turn's JSON input."""

    timeout_s: float = DEFAULT_STATELESS_CODE_TIMEOUT_S
    max_act_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS
    max_cells: int = DEFAULT_MAX_CELLS
    max_data_bytes: int = DEFAULT_MAX_DATA_BYTES

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if type(self.max_act_calls) is not int or self.max_act_calls <= 0:
            raise ValueError("max_act_calls must be a positive integer")
        if type(self.max_cells) is not int or self.max_cells <= 0:
            raise ValueError("max_cells must be a positive integer")
        if type(self.max_data_bytes) is not int or self.max_data_bytes <= 0:
            raise ValueError("max_data_bytes must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_s": float(self.timeout_s),
            "max_act_calls": self.max_act_calls,
            "max_cells": self.max_cells,
            "max_data_bytes": self.max_data_bytes,
        }


def estimate_text_tokens(*text_parts: str) -> int:
    """Estimate text input tokens using lento's ``sum(utf8_bytes) // 3`` rule."""
    return sum(len(part.encode("utf-8")) for part in text_parts if part) // 3


def check_input_budget(max_input_tokens: int, *text_parts: str) -> int:
    """Fail closed when estimated text input tokens exceed ``max_input_tokens``."""
    if type(max_input_tokens) is not int or max_input_tokens < 1:
        raise ValueError("max_input_tokens must be a positive integer")
    estimated = estimate_text_tokens(*text_parts)
    if estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated


def validate_program(value: Any) -> str:
    """Validate one ``python(code=...)`` submission payload without executing it.

    Checks:
    1. ``value`` is a dict with strictly one key ``"code"`` (no extra fields).
    2. ``code`` is a non-empty ``str`` whose UTF-8 encoding is at most 64 KiB.
    3. ``compile(code, "<python_cell>", "exec")`` succeeds cleanly.
    """
    if not isinstance(value, dict):
        raise ValueError("python tool arguments must be a JSON object")
    keys = set(value.keys())
    if "code" not in keys:
        raise ValueError("missing required field: code")
    extra = sorted(keys - {"code"})
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(extra)}")
    code = value["code"]
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if len(code) < 1:
        raise ValueError("code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be no larger than 64 KiB")
    compile(code, "<python_cell>", "exec")
    return code


class CodeSubmission:
    """Thread-safe single-cell validator and acceptance gate for one model turn."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self._output_dir = Path(output_dir) if output_dir is not None else None
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._open = False
        self._turn = 0
        self._next_cell_index = 1
        self.value: dict[str, Any] | None = None
        self.accepted: dict[str, Any] | None = None
        self.attempts: list[dict[str, Any]] = []

    def begin(self, *, turn: int, next_cell_index: int) -> None:
        with self._lock:
            self._open = True
            self._turn = turn
            self._next_cell_index = next_cell_index
            self.value = None
            self.accepted = None
            self.attempts = []

    def close(self) -> None:
        with self._lock:
            self._open = False

    def submit(self, name: str, value: Any) -> dict[str, Any]:
        """Validate and accept at most one ``python(code=...)`` cell for this turn."""
        with self._lock:
            if name != PYTHON_TOOL_NAME or not self._open or self.accepted is not None:
                return {
                    "accepted": False,
                    "error": "submission closed; only one cell may be accepted per decision",
                    "motion_attempted": False,
                }
            try:
                code = validate_program(value)
            except (ValueError, TypeError, SyntaxError) as exc:
                receipt = {
                    "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "motion_attempted": False,
                }
                self.attempts.append(
                    {"arguments": deepcopy(value), "result": deepcopy(receipt)}
                )
                return receipt

            cell_id = f"cell_{self._next_cell_index:06d}"
            accepted = {
                "accepted": True,
                "cell_id": cell_id,
                "planner_turn": self._turn,
                "motion_attempted": False,
                "execution": "pending_host_execution",
            }
            if self._output_dir is not None:
                (self._output_dir / f"turn_{self._turn:04d}.py").write_text(
                    code, encoding="utf-8"
                )
                (self._output_dir / f"turn_{self._turn:04d}.json").write_text(
                    json.dumps(
                        {"arguments": value, "receipt": accepted},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self.value = deepcopy(value)
            self.accepted = accepted
            self._open = False
            return deepcopy(accepted)


@dataclass(frozen=True)
class TurnImage:
    """One labeled camera image sent to the model on a stateless turn."""

    label: str
    png_bytes: bytes
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendTurnResult:
    """Structured outcome of a single stateless model submission turn."""

    code: str | None
    accepted_cell: dict[str, Any] | None = None
    tool_call_id: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    submission_attempts: tuple[dict[str, Any], ...] = ()
    status: str = "completed"
    error: str | None = None
    retryable: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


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
    "lacked confirmed terminal state",
    "post-accept interrupt timed out",
    "ended with unexpected status",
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

_NON_RETRYABLE_CODEX_ERROR_CODES = frozenset(
    {
        "contextwindowexceeded",
        "context_window_exceeded",
        "sessionbudgetexceeded",
        "session_budget_exceeded",
        "usagelimitexceeded",
        "usage_limit_exceeded",
        "apikeyspendlimitexceeded",
        "api_key_spend_limit_exceeded",
        "projectspendlimitexceeded",
        "project_spend_limit_exceeded",
        "organizationspendlimitexceeded",
        "organization_spend_limit_exceeded",
        "modelnotfound",
        "model_not_found",
        "cyberpolicy",
        "cyber_policy",
        "biopolicy",
        "bio_policy",
        "misalignmentpolicyviolation",
        "misalignment_policy_violation",
        "toomanydenials",
        "too_many_denials",
        "unauthorized",
        "badrequest",
        "bad_request",
        "sandboxerror",
        "sandbox_error",
        "inferencehookdenied",
        "inference_hook_denied",
    }
)

_TRANSIENT_CODEX_ERROR_CODES = frozenset(
    {
        "ratelimitexceeded",
        "rate_limit_exceeded",
        "flexunavailable",
        "flex_unavailable",
        "serveroverloaded",
        "server_overloaded",
        "policycapacityunavailable",
        "policy_capacity_unavailable",
        "internalservererror",
        "internal_server_error",
        "responsestreamdisconnected",
        "response_stream_disconnected",
        "responsetoomanyfailedattempts",
        "response_too_many_failed_attempts",
    }
)

_CONNECTION_CODEX_ERROR_CODES = frozenset(
    {
        "httpconnectionfailed",
        "http_connection_failed",
        "responsestreamconnectionfailed",
        "response_stream_connection_failed",
    }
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


def _normalize_error_code(value: str) -> str:
    return value.strip().lower()


def _extract_codex_error_signals(
    value: Any,
    *,
    codes: set[str],
    http_statuses: set[int],
    texts: list[str],
    depth: int = 0,
) -> None:
    if value is None or depth > 6:
        return
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, str):
        texts.append(value)
        return
    if isinstance(value, BaseException):
        texts.append(str(value))
        for attr in ("status_code", "http_status_code", "httpStatusCode"):
            raw = getattr(value, attr, None)
            if type(raw) is int:
                http_statuses.add(raw)
        resp = getattr(value, "response", None)
        if resp is not None:
            raw = getattr(resp, "status_code", None)
            if type(raw) is int:
                http_statuses.add(raw)
        return

    if hasattr(value, "root") and not isinstance(value, Mapping):
        _extract_codex_error_signals(
            getattr(value, "root"),
            codes=codes,
            http_statuses=http_statuses,
            texts=texts,
            depth=depth + 1,
        )
        return

    def _collect_info(info: Any, cur_depth: int) -> None:
        if info is None or cur_depth > 6:
            return
        if isinstance(info, Enum):
            info = info.value
        if isinstance(info, str):
            codes.add(_normalize_error_code(info))
            return
        if hasattr(info, "root") and not isinstance(info, Mapping):
            _collect_info(getattr(info, "root"), cur_depth + 1)
            return
        if isinstance(info, Mapping):
            for key, item in info.items():
                key_str = str(key)
                lower_key = _normalize_error_code(key_str)
                if lower_key in {
                    "http_status_code",
                    "httpstatuscode",
                    "status_code",
                    "statuscode",
                }:
                    if type(item) is int:
                        http_statuses.add(item)
                else:
                    codes.add(lower_key)
                    _collect_info(item, cur_depth + 1)
            return
        # Pydantic / dataclass variant model (e.g. HttpConnectionFailedCodexErrorInfo)
        fields = getattr(type(info), "model_fields", None)
        if isinstance(fields, Mapping):
            for field_name in fields:
                attr_val = getattr(info, field_name, None)
                if attr_val is None:
                    continue
                lower_field = _normalize_error_code(field_name)
                if lower_field in {
                    "http_status_code",
                    "httpstatuscode",
                    "status_code",
                    "statuscode",
                }:
                    if type(attr_val) is int:
                        http_statuses.add(attr_val)
                else:
                    codes.add(lower_field)
                    _collect_info(attr_val, cur_depth + 1)
            return
        for attr in ("http_status_code", "httpStatusCode", "status_code", "statusCode"):
            raw = getattr(info, attr, None)
            if type(raw) is int:
                http_statuses.add(raw)

    if isinstance(value, Mapping):
        for key in ("codex_error_info", "codexErrorInfo"):
            if key in value:
                _collect_info(value[key], depth + 1)
        for key in ("http_status_code", "httpStatusCode", "status_code", "statusCode"):
            raw = value.get(key)
            if type(raw) is int:
                http_statuses.add(raw)
        for key in (
            "additional_details",
            "additionalDetails",
            "message",
            "error",
            "detail",
            "details",
        ):
            if key in value:
                _extract_codex_error_signals(
                    value[key],
                    codes=codes,
                    http_statuses=http_statuses,
                    texts=texts,
                    depth=depth + 1,
                )
        return

    for attr in ("codex_error_info", "codexErrorInfo"):
        if hasattr(value, attr):
            _collect_info(getattr(value, attr), depth + 1)
    for attr in ("http_status_code", "httpStatusCode", "status_code", "statusCode"):
        raw = getattr(value, attr, None)
        if type(raw) is int:
            http_statuses.add(raw)
    for attr in (
        "additional_details",
        "additionalDetails",
        "message",
        "error",
        "detail",
        "details",
    ):
        if hasattr(value, attr):
            _extract_codex_error_signals(
                getattr(value, attr),
                codes=codes,
                http_statuses=http_statuses,
                texts=texts,
                depth=depth + 1,
            )


def is_non_retryable_error(*payloads_or_texts: Any) -> bool:
    """Return True if any payload/text carries a hard non-retryable terminal error.

    Structured ``codexErrorInfo`` codes and HTTP status fields take precedence
    over text heuristics, vetoing retries for auth, quota, spend-limit,
    policy, bad-request, and model-not-found failures.
    """
    codes: set[str] = set()
    http_statuses: set[int] = set()
    texts: list[str] = []
    for item in payloads_or_texts:
        _extract_codex_error_signals(
            item, codes=codes, http_statuses=http_statuses, texts=texts
        )
    if codes & _NON_RETRYABLE_CODEX_ERROR_CODES:
        return True
    if any(
        400 <= status < 500 and status not in {408, 429} for status in http_statuses
    ):
        return True
    for text in texts:
        lower = text.lower()
        if any(token in lower for token in _NON_RETRYABLE_ERROR_TOKENS):
            return True
        if _NON_RETRYABLE_HTTP_RE.search(text):
            return True
    return False


def is_transient_error(*payloads_or_texts: Any) -> bool:
    """Return True if payloads/texts represent a retryable transient fault.

    Hard non-retryable errors always win over transient phrases or status codes.
    """
    codes: set[str] = set()
    http_statuses: set[int] = set()
    texts: list[str] = []
    for item in payloads_or_texts:
        _extract_codex_error_signals(
            item, codes=codes, http_statuses=http_statuses, texts=texts
        )
    if codes & _NON_RETRYABLE_CODEX_ERROR_CODES:
        return False
    if any(
        400 <= status < 500 and status not in {408, 429} for status in http_statuses
    ):
        return False
    for text in texts:
        lower = text.lower()
        if any(token in lower for token in _NON_RETRYABLE_ERROR_TOKENS):
            return False
        if _NON_RETRYABLE_HTTP_RE.search(text):
            return False

    if any(status in {408, 429} or 500 <= status < 600 for status in http_statuses):
        return True
    if codes & (_TRANSIENT_CODEX_ERROR_CODES | _CONNECTION_CODEX_ERROR_CODES):
        return True
    for text in texts:
        lower = text.lower()
        if any(token in lower for token in _TRANSIENT_ERROR_TOKENS):
            return True
        if _TRANSIENT_HTTP_RE.search(text):
            return True
    return False


def is_transient_error_text(text: str | None) -> bool:
    """Return True if an error message indicates a transient transport/capacity fault."""
    if not text:
        return False
    return is_transient_error(text)


def _extract_error_strings(value: Any, *, depth: int = 0) -> list[str]:
    if value is None or depth > 4:
        return []
    if isinstance(value, str):
        return [value]
    out: list[str] = []
    if isinstance(value, Mapping):
        for key in (
            "additional_details",
            "additionalDetails",
            "message",
            "error",
            "detail",
            "details",
        ):
            if key in value:
                out.extend(_extract_error_strings(value[key], depth=depth + 1))
        return out
    for attr in (
        "additional_details",
        "additionalDetails",
        "message",
        "error",
        "detail",
        "details",
    ):
        if hasattr(value, attr):
            out.extend(_extract_error_strings(getattr(value, attr), depth=depth + 1))
    return out


def is_capacity_retry_error(
    payload_or_text: Any,
    *,
    patterns: Sequence[str] = CAPACITY_FAST_RETRY_PATTERNS,
) -> bool:
    """Return True when a Codex retry payload matches a capacity-throttling pattern."""
    if not patterns:
        return False
    if is_non_retryable_error(payload_or_text):
        return False
    parts = _extract_error_strings(payload_or_text)
    if not parts and payload_or_text is not None:
        parts = [str(payload_or_text)]
    combined = " ".join(parts).lower()
    return any(pattern.lower() in combined for pattern in patterns if pattern)


def is_transient_turn_error(result: BackendTurnResult) -> bool:
    """Classify whether a failed ``BackendTurnResult`` is safe to retry for the same turn."""
    if result.status != "error":
        return False
    if result.accepted_cell is not None or result.code is not None:
        return False
    meta = result.metadata or {}
    if meta.get("non_retryable"):
        return False
    if is_non_retryable_error(result.error):
        return False
    if result.retryable:
        return True
    return is_transient_error(result.error)


@runtime_checkable
class VisualDiffSummarizerBackend(Protocol):
    """Optional stateless backend capability for hybrid visual-diff compaction."""

    def summarize_visual_diff(
        self,
        *,
        system_prompt: str,
        user_text: str,
        before_png_bytes: bytes | None = None,
        after_png_bytes: bytes | None = None,
        image_camera: str = "overview",
        timeout_s: float | None = None,
    ) -> tuple[str | None, str | None]:
        """Summarize physical changes between epoch start and current images."""
        ...


class StatelessBackend(Protocol):
    """Protocol implemented by model transports driving ``StatelessCodeLoop``."""

    transport_name: str
    model_name: str

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Run one fresh model turn and return at most one validated Python cell."""
        ...

    def cancel(self) -> None:
        """Cancel an in-flight model submission turn, if any."""
        ...

    def close(self) -> None:
        """Release any persistent client or transport resources."""
        ...
