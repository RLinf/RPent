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

from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.evaluation import RunFinalizationContext
from rpent.inference import InferenceConfig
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


def connect_grounder(dashboard_events: DashboardEventSink, grounder: Any) -> None:
    """Verify the grounder role service is ready and advertises ``ground``."""
    dashboard_events.emit(RuntimeStatusEvent("molmo", "starting"))
    try:
        grounder.wait_for_ready(timeout_s=30.0)
        info = grounder.describe()
        if not isinstance(info, Mapping) or not info or set(info) == {"raw"}:
            raise RuntimeError(f"molmo: invalid grounder.describe: {info!r}")
        role, caps = info.get("role"), info.get("capabilities")
        if role is not None and str(role) != "grounder":
            raise RuntimeError(f"molmo: reported role {role!r}, expected 'grounder'")
        if role is None and caps is None:
            raise RuntimeError(f"molmo: missing role and capabilities: {info!r}")
        valid_caps = isinstance(caps, (list, tuple, set, frozenset)) and bool(
            {"ground", "grounder.ground"} & {str(c) for c in caps}
        )
        if caps is not None and not valid_caps:
            raise RuntimeError(f"molmo: invalid or incomplete capabilities {caps!r}")
    except Exception as exc:
        dashboard_events.emit(RuntimeStatusEvent("molmo", "failed", error=exc))
        raise RuntimeError(f"[molmo] wait / role connect failed: {exc}") from exc
    dashboard_events.emit(RuntimeStatusEvent("molmo", "ready"))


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
