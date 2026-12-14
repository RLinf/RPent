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

"""Shared RPC endpoint connection and stop-eligibility helpers for robot specs."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.evaluation import RunFinalizationContext
from rpent.planner.stop import resolve_stop_info
from rpent.utils.rpc import RpcClient, make_rpc_client, wait_for_ready

_BOOLS = (
    "execution_certain",
    "result_delivery_complete",
    "cleanup_complete",
    "allow_new_session",
    "process_interrupted",
)


def connect_rpc_endpoint(
    dashboard_events: DashboardEventSink,
    component: str,
    endpoint: str,
    *,
    timeout_s: float = 30.0,
) -> RpcClient:
    """Connect to an RPC endpoint, wait for readiness, and emit dashboard status."""
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    client: RpcClient | None = None
    try:
        client = make_rpc_client(endpoint)
        wait_for_ready(client, timeout_s=timeout_s)
    except Exception as exc:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(
            f"[{component}] wait / client connect failed: {exc}"
        ) from exc
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return client


def evaluate_stop_eligibility(
    context: RunFinalizationContext,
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
        and not context.agent_error
        and not context.cancelled_reason
        and context.environment_metrics.get("execution_interrupted") is not True
    )
    return clean, reason, cat, rec
