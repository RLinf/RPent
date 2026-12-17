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

"""Shared role-client connection and stop-eligibility helpers for robot specs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from components.infra.inference import InferenceConfig
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.evaluation import RunFinalizationContext
from rpent.planner.stop import resolve_stop_info

_BOOLS = (
    "execution_certain",
    "result_delivery_complete",
    "cleanup_complete",
    "allow_new_session",
    "process_interrupted",
)


def inference_config_from_args(args: argparse.Namespace) -> InferenceConfig:
    """Return an injected ``InferenceConfig`` or derive one from CLI ``args``."""
    cfg = getattr(args, "inference_config", None)
    return cfg if isinstance(cfg, InferenceConfig) else InferenceConfig.from_args(args)


def connect_role_client(
    dashboard_events: DashboardEventSink,
    component: str,
    role_client: Any,
    *,
    expected_role: str,
    required_capability: str,
) -> None:
    """Verify a role service is ready and advertises ``required_capability``."""
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    try:
        role_client.wait_for_ready(timeout_s=30.0)
        info = role_client.describe()
        if not isinstance(info, Mapping) or not info or set(info) == {"raw"}:
            raise RuntimeError(
                f"{component}: invalid {expected_role}.describe: {info!r}"
            )
        role, caps = info.get("role"), info.get("capabilities")
        if role is not None and str(role) != expected_role:
            raise RuntimeError(
                f"{component}: reported role {role!r}, expected {expected_role!r}"
            )
        if role is None and caps is None:
            raise RuntimeError(f"{component}: missing role and capabilities: {info!r}")
        expected = {required_capability, f"{expected_role}.{required_capability}"}
        ok_caps = isinstance(caps, (list, tuple, set, frozenset)) and bool(
            expected & {str(c) for c in caps}
        )
        if caps is not None and not ok_caps:
            raise RuntimeError(
                f"{component}: invalid or incomplete capabilities {caps!r}"
            )
    except Exception as exc:
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(f"[{component}] wait / role connect failed: {exc}") from exc
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))


def connect_grounder(dashboard_events: DashboardEventSink, grounder: Any) -> None:
    """Verify the grounder role service is ready and advertises ``ground``."""
    connect_role_client(
        dashboard_events,
        "molmo",
        grounder,
        expected_role="grounder",
        required_capability="ground",
    )


def evaluate_stop_eligibility(
    context: RunFinalizationContext,
    *,
    reject_agent_error: bool = True,
) -> tuple[bool, str, str, dict[str, object] | None]:
    """Return clean stop evidence, reason, category and the public record."""
    b = (
        context.stop_info
        if context.stop_info is not None
        else context.stats.get("stop_info")
    )
    norm = resolve_stop_info(
        context.stop_info,
        reason=context.stop_reason,
        stats=context.stats,
        error=context.agent_error,
        finish_result=context.finish_result or {},
        cancelled_reason=context.cancelled_reason,
    )
    reason, cat = str(norm["reason"]), str(norm["category"])
    is_map = isinstance(b, Mapping)
    rec = (
        {
            "reason": reason,
            "category": cat,
            **{k: b[k] if isinstance(b.get(k), bool) else None for k in _BOOLS},
        }
        if is_map
        else None
    )
    clean = (
        is_map
        and cat not in {"error", "cancelled", "unknown"}
        and b.get("process_interrupted") is False
        and all(b.get(k) is True for k in _BOOLS[:3])
        and (not reject_agent_error or not context.agent_error)
        and not context.cancelled_reason
        and context.environment_metrics.get("execution_interrupted") is not True
    )
    return clean, reason, cat, rec
