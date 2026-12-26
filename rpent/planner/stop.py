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

"""Shared stop evidence without importing planner runtimes or toolkits."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

STOP_CATEGORIES = frozenset(
    {"finish", "completed", "budget", "timeout", "cancelled", "error", "unknown"}
)

STOP_REASON_CATEGORIES: dict[str, str] = {
    "finish": "finish",
    "native_task_success": "finish",
    "operator_finished": "finish",
    "already_finished": "finish",
    "success": "finish",
    "completed": "completed",
    "model_output": "completed",
    "planner_completed": "completed",
    "terminated": "completed",
    "budget": "budget",
    "request_limit": "budget",
    "response_truncated": "budget",
    "tool_limit": "budget",
    "token_window_exceeded": "budget",
    "act_call_limit": "budget",
    "no_code_budget": "budget",
    "environment_step_limit": "budget",
    "context_length_exceeded": "budget",
    "timeout": "timeout",
    "wall_budget_exhausted": "timeout",
    "episode_timeout": "timeout",
    "interrupted": "cancelled",
    "cancelled": "cancelled",
    "error": "error",
    "planner_error": "error",
    "retry_wall_budget_exhausted": "error",
    "host_error": "error",
    "execution_state_unknown": "error",
    "model_returned_without_code": "error",
    "content_filter": "error",
    "tool_name": "error",
    "tool_arguments": "error",
    "tool_parallel_violation": "error",
    "tool_infrastructure": "error",
    "service_error": "error",
    "stopped": "unknown",
}

ERROR_DETAIL_REASONS = frozenset(
    {
        "host_error",
        "planner_error",
        "execution_state_unknown",
        "model_returned_without_code",
        "retry_wall_budget_exhausted",
    }
)
NO_NEW_SESSION_REASONS = ERROR_DETAIL_REASONS | {"cancelled"}
CLEAR_ERROR_REASONS = frozenset(
    {
        "token_window_exceeded",
        "no_code_budget",
    }
)
_INCOMPLETE_DELIVERY_REASONS = frozenset(
    {
        "retry_wall_budget_exhausted",
        "host_error",
        "planner_error",
        "execution_state_unknown",
        "tool_infrastructure",
        "service_error",
    }
)


def build_stop_info(
    *,
    reason: str,
    category: str | None = None,
    detail: str | None = None,
    execution_certain: bool = True,
    cleanup_complete: bool = True,
    allow_new_session: bool = False,
    process_interrupted: bool = False,
    discard_scene: bool | None = None,
    retryable: bool | None = None,
) -> dict[str, Any]:
    """Build a uniform ``stop_info`` dictionary shared across planners."""
    cat = STOP_REASON_CATEGORIES.get(reason, "error") if category is None else category
    interrupted = bool(process_interrupted)
    delivery = (
        not interrupted
        and cat != "error"
        and reason not in _INCOMPLETE_DELIVERY_REASONS
    )
    info: dict[str, Any] = {
        "reason": reason,
        "category": cat,
        "detail": detail,
        "execution_certain": False
        if reason == "execution_state_unknown"
        else bool(execution_certain),
        "result_delivery_complete": delivery,
        "cleanup_complete": bool(cleanup_complete),
        "allow_new_session": bool(allow_new_session),
        "process_interrupted": interrupted,
    }
    if discard_scene is not None:
        info["discard_scene"] = bool(discard_scene)
    if retryable is not None:
        info["retryable"] = bool(retryable)
    return info


def normalize_stop_info(
    stop_info: Mapping[str, Any] | None,
    *,
    reason: str | None = None,
    error: str | None = None,
    finish_accepted: bool = False,
) -> dict[str, Any]:
    """Preserve a backend's reason alongside a common termination category.

    Args:
        stop_info: Optional backend evidence, including its raw reason/category.
        reason: Raw planner reason when absent from stop_info.
        error: Planner error used only when no reason was supplied.
        finish_accepted: Accepted finish used only when no reason was supplied.

    Returns:
        A copy with reason and category. Unknown reasons remain unknown even
        when a finish or error is present. A category never authorizes recovery;
        callers must also inspect the explicit execution and cleanup evidence.
    """
    normalized = dict(stop_info or {})
    raw_reason = normalized.get("reason")
    if not isinstance(raw_reason, str) or not raw_reason:
        raw_reason = reason if isinstance(reason, str) and reason else None
    if raw_reason is None:
        raw_reason = (
            "planner_error"
            if error is not None
            else "finish"
            if finish_accepted
            else "stopped"
        )
    category = normalized.get("category")
    if not isinstance(category, str) or category not in STOP_CATEGORIES:
        category = STOP_REASON_CATEGORIES.get(raw_reason, "unknown")
    normalized.update(reason=raw_reason, category=category)
    return normalized


def resolve_stop_info(
    stop_info: Mapping[str, Any] | None,
    *,
    reason: str | None = None,
    stats: Mapping[str, Any] | None = None,
    error: str | None = None,
    finish_result: Mapping[str, Any] | None = None,
    cancelled_reason: str | None = None,
) -> dict[str, Any]:
    """Resolve the effective outcome while retaining backend failure reasons.

    Args:
        stop_info: Optional backend reason, category, and boundary evidence.
        reason: Legacy reason used when the structured reason is absent.
        stats: Legacy stop fields used when the planner omits the corresponding fields.
        error: Diagnostic from the planner or runner. A planner deadline or
            a reply truncated at its output limit can carry a diagnostic.
        finish_result: Accepted finish or operator verdict, independently of
            native environment success.
        cancelled_reason: Actual runner cancellation, such as task replacement.

    Returns:
        A copy of the stop evidence with the effective reason and category.
        Errors take precedence over cancellation and operator verdicts. This
        classification never grants permission to resume execution.
    """
    finish = finish_result or {}
    if stats is not None:
        if stop_info is None:
            stop_info = stats.get("stop_info")
        reason = reason or stats.get("stop_reason")
    normalized = normalize_stop_info(
        stop_info if isinstance(stop_info, Mapping) else None,
        reason=reason,
        error=error,
        finish_accepted=finish.get("_finish") is True,
    )
    category = normalized["category"]
    expected_diagnostic = category == "timeout" or (
        category == "budget" and normalized["reason"] == "response_truncated"
    )
    if category == "error" or (error is not None and not expected_diagnostic):
        normalized["category"] = "error"
        return normalized
    if (
        cancelled_reason is not None
        or finish.get("operator_aborted") is True
        or (
            finish.get("operator_finished") is True
            and finish.get("operator_verdict") == "abort"
        )
    ):
        normalized.update(reason=cancelled_reason or "operator", category="cancelled")
    elif finish.get("operator_finished") is True:
        normalized.update(reason="operator_finished", category="finish")
    return normalized
