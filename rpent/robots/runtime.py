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

"""Shared spawn/wait/stop helpers for robot runtime components.

These orchestrate the lifecycle of subprocess-backed servers (env, vla,
sam3) selected through the ``init_runtime`` contract on
:class:`~rpent.robots.robot_spec.RobotSpec`. Each helper reports state
transitions to a :class:`~rpent.dashboard.events.DashboardEventSink` so
the dashboard UI stays in sync with the actual processes.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import RuntimeComponentSpec
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.rpc import wait_for_ready

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


def select_runtime_components(
    args: Namespace,
    components: Sequence[RuntimeComponentSpec],
    requested: set[str] | None = None,
) -> tuple[RuntimeComponentSpec, ...]:
    """Select the same services for Dashboard and robot startup."""
    if requested is not None:
        unknown = requested - {component["name"] for component in components}
        if unknown:
            raise ValueError(f"unknown runtime components: {sorted(unknown)}")
    return tuple(
        component
        for component in components
        if (requested is None or component["name"] in requested)
        and (
            not component.get("planners")
            or getattr(args, "planner", None) in component["planners"]
        )
        and not (
            getattr(args, "no_am", False) and component.get("role") == "action_model"
        )
    )


def stop_owned_daemons(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
) -> None:
    """Stop owned daemons in reverse insertion order, marking each killed
    component ``pending`` on the dashboard so the UI doesn't keep showing
    ``ready``/``starting`` for processes that no longer exist.
    """
    for component, daemon in reversed(list(daemons.items())):
        try:
            daemon.stop()
        except Exception:
            pass
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


def try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]],
) -> tuple[ProcessDaemon | None, RpcClient]:
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    try:
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc
    except Exception as exc:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(f"[{component}] spawn failed: {exc}") from exc


def try_wait_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    rpc: RpcClient,
    daemon: ProcessDaemon | None,
    timeout_s: float,
    *,
    post_fn: Callable[[], Any] | None = None,
):
    try:
        wait_for_ready(rpc, daemon=daemon, timeout_s=timeout_s)
        result = None
        if post_fn is not None:
            result = post_fn()
    except Exception as exc:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(
            f"[{component}] wait / client connect failed: {exc}"
        ) from exc
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return result


def try_connect_role_client(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    role_client: Any,
    build_kwargs: Callable[[Any], dict[str, Any]],
    *,
    daemon: ProcessDaemon | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Wait for a Role-RPC client (and optional owned daemon) and build runtime kwargs."""
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    if daemon is not None:
        daemons[component] = daemon
        if hasattr(daemon, "add_cleanup") and callable(
            getattr(role_client, "close", None)
        ):
            daemon.add_cleanup(role_client.close)
    try:
        if daemon is not None:
            role_client.wait_for_ready(timeout_s=timeout_s, daemon=daemon)
        else:
            role_client.wait_for_ready(timeout_s=timeout_s)
        result = build_kwargs(role_client)
    except Exception as exc:
        if daemon is not None and callable(getattr(role_client, "close", None)):
            with suppress(Exception):
                role_client.close()
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(f"[{component}] wait / role connect failed: {exc}") from exc
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return result


def connect_or_spawn_role_client(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    *,
    existing_client: Any | None,
    spawn_fn: Callable[[], tuple[ProcessDaemon, Any]] | None,
    build_kwargs: Callable[[Any], dict[str, Any]],
    connect_fn: Callable[..., dict[str, Any]] | None = None,
    empty_kwargs: dict[str, Any] | None = None,
    spawn_timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Attach an existing Role-RPC client, spawn a local fallback, or emit ready=None."""
    connector = connect_fn or try_connect_role_client
    if existing_client is not None:
        return connector(
            daemons,
            dashboard_events,
            component,
            existing_client,
            build_kwargs,
        )
    if spawn_fn is not None:
        daemon, role_client = try_spawn_server(
            daemons, dashboard_events, component, spawn_fn
        )
        return try_connect_role_client(
            daemons,
            dashboard_events,
            component,
            role_client,
            build_kwargs,
            daemon=daemon,
            timeout_s=spawn_timeout_s,
        )
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return dict(empty_kwargs or {})
