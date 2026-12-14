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

"""Runtime error classification for ``CodexStatelessBackend``."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from rpent.planner.stateless.retry import ErrorKind, classify_error
from rpent.planner.utils.sdk import get_field, unwrap

_CAPACITY_PATTERNS = ("at capacity",)
_CODEX_NON_RETRYABLE_TOKENS = (
    "lacked confirmed terminal state",
    "post-accept interrupt timed out",
    "ended with unexpected status",
)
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
_STATUS_KEYS = ("http_status_code", "httpStatusCode", "status_code", "statusCode")
_STATUS_KEYS_LOWER = frozenset(k.lower() for k in _STATUS_KEYS)
_TEXT_KEYS = (
    "additional_details",
    "additionalDetails",
    "message",
    "error",
    "detail",
    "details",
)


def _norm_code(value: str) -> str:
    return value.strip().lower().replace("_", "")


def _collect_codex_info(
    info: Any, codes: set[str], statuses: set[int], depth: int = 0
) -> None:
    if info is None or depth > 6:
        return
    if isinstance(info, Enum):
        info = info.value
    if isinstance(info, str):
        codes.add(_norm_code(info))
        return
    if not isinstance(info, Mapping):
        if (unwrapped := unwrap(info)) is not info:
            _collect_codex_info(unwrapped, codes, statuses, depth + 1)
            return
        fields = getattr(type(info), "model_fields", None)
        if not isinstance(fields, Mapping):
            for k in _STATUS_KEYS:
                if type(raw := get_field(info, k)) is int:
                    statuses.add(raw)
            return
        items = [(n, v) for n in fields if (v := get_field(info, n)) is not None]
    else:
        items = list(info.items())
    for k, v in items:
        low = str(k).strip().lower()
        if low in _STATUS_KEYS_LOWER:
            if type(v) is int:
                statuses.add(v)
        else:
            codes.add(_norm_code(low))
            _collect_codex_info(v, codes, statuses, depth + 1)


def _walk_codex_error(
    val: Any, codes: set[str], statuses: set[int], texts: list[str], depth: int = 0
) -> None:
    if val is None or depth > 6:
        return
    if isinstance(val, Enum):
        val = val.value
    if isinstance(val, str):
        texts.append(val)
        return
    if isinstance(val, BaseException):
        texts.append(str(val))
        return
    if not isinstance(val, Mapping) and (unwrapped := unwrap(val)) is not val:
        _walk_codex_error(unwrapped, codes, statuses, texts, depth + 1)
        return
    read = val.get if isinstance(val, Mapping) else lambda k: get_field(val, k)
    for k in ("codex_error_info", "codexErrorInfo"):
        if (info := read(k)) is not None:
            _collect_codex_info(info, codes, statuses, depth + 1)
    for k in _STATUS_KEYS:
        if type(raw := read(k)) is int:
            statuses.add(raw)
    for k in _TEXT_KEYS:
        if (nested := read(k)) is not None:
            _walk_codex_error(nested, codes, statuses, texts, depth + 1)


def classify_codex_error(*items: Any) -> tuple[ErrorKind, bool]:
    """Classify Codex error payloads/texts into ``(kind, is_capacity)``."""
    codes: set[str] = set()
    statuses: set[int] = set()
    texts: list[str] = []
    fallbacks: list[str] = []
    for item in items:
        before = len(texts)
        _walk_codex_error(item, codes, statuses, texts)
        if len(texts) == before and item is not None:
            fallbacks.append(str(item))
    base_kind = classify_error(*items, *texts)
    if (
        base_kind == "non_retryable"
        or (codes & _NON_RETRYABLE_CODEX_CODES)
        or any(400 <= s < 500 and s not in {408, 429} for s in statuses)
        or any(t in txt.lower() for txt in texts for t in _CODEX_NON_RETRYABLE_TOKENS)
    ):
        return "non_retryable", False
    haystack = " ".join((*texts, *fallbacks)).lower()
    capacity = any(p in haystack for p in _CAPACITY_PATTERNS)
    if (
        base_kind == "transient"
        or (codes & _TRANSIENT_CODEX_CODES)
        or any(s in {408, 429} or 500 <= s < 600 for s in statuses)
    ):
        return "transient", capacity
    return "unknown", capacity
