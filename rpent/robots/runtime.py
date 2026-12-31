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
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import RuntimeComponentSpec
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.rpc import wait_for_ready

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


@runtime_checkable
class _ClosableClient(Protocol):
    def close(self) -> None: ...


def close_runtime_clients(runtime_kwargs: Mapping[str, Any]) -> list[str]:
    """Close closable non-env client sessions produced by ``init_runtime`` in reverse order.

    Skips :class:`~rpent.components.env.client.BaseEnvClient` instances because
    environment server shutdown is owned by ``ProcessDaemon.stop()``, never by
    client teardown on a potentially borrowed ``--env-endpoint`` (e.g. RoboDojo).
    """
    errors: list[str] = []
    seen_ids: set[int] = set()
    for name, value in reversed(list(runtime_kwargs.items())):
        if value is None or id(value) in seen_ids or isinstance(value, BaseEnvClient):
            continue
        if isinstance(value, _ClosableClient):
            seen_ids.add(id(value))
            try:
                value.close()
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return errors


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
