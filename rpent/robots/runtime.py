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
from rpent.utils.lifecycle import LifecycleScope
from rpent.utils.rpc import wait_for_ready

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


@runtime_checkable
class _ClosableClient(Protocol):
    def close(self) -> None: ...


def close_runtime_clients(runtime_kwargs: Mapping[str, Any]) -> list[str]:
    """Close closable client sessions produced by ``init_runtime`` in reverse order.

    For :class:`~rpent.components.env.client.BaseEnvClient` instances, closes
    only the local RPC/HTTP transport via :meth:`BaseEnvClient.close_transport`
    and never invokes ``close()`` (so borrowed ``--env-endpoint`` servers stay
    alive while local connection pools are released).
    """
    errors: list[str] = []
    seen_ids: set[int] = set()
    for name, value in reversed(list(runtime_kwargs.items())):
        if value is None or id(value) in seen_ids:
            continue
        if isinstance(value, BaseEnvClient):
            seen_ids.add(id(value))
            try:
                value.close_transport()
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if isinstance(value, _ClosableClient):
            seen_ids.add(id(value))
            try:
                value.close()
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return errors


def register_runtime_teardown(
    scope: LifecycleScope,
    daemons: Sequence[ProcessDaemon],
    runtime_kwargs: Mapping[str, Any],
) -> None:
    """Register owned daemons and runtime clients on ``scope`` for LIFO teardown.

    Daemons are registered before clients so that LIFO teardown closes client
    transports/sessions while subprocess servers are still alive, then stops
    owned daemons in reverse spawn order.
    """
    for idx, daemon in enumerate(daemons):
        label = getattr(daemon, "name", None) or f"daemon[{idx}]"
        scope.register(
            label,
            daemon.stop,
            critical=True,
            dedupe_key=(id(daemon), "stop"),
        )
    for name, value in runtime_kwargs.items():
        if value is None:
            continue
        if isinstance(value, BaseEnvClient):
            scope.register(
                f"{name}.close_transport",
                value.close_transport,
                critical=True,
                dedupe_key=(id(value), "close_transport"),
            )
            continue
        if isinstance(value, _ClosableClient):
            scope.register(
                name,
                value.close,
                critical=True,
                dedupe_key=(id(value), "close"),
            )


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

    Removes each stopped entry from ``daemons`` so repeated calls are
    idempotent and never double-stop a daemon.
    """
    while daemons:
        component, daemon = daemons.popitem()
        try:
            daemon.stop()
        except Exception:
            pass
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


def _close_rpc_quietly(rpc: Any) -> None:
    close_fn = getattr(rpc, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]],
) -> tuple[ProcessDaemon | None, RpcClient]:
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    rpc: RpcClient | None = None
    try:
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc
    except Exception as exc:
        _close_rpc_quietly(rpc)
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(f"[{component}] spawn failed: {exc}") from exc
    except BaseException as exc:
        _close_rpc_quietly(rpc)
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise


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
    except BaseException as exc:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return result
