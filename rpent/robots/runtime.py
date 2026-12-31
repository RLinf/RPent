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

"""Shared spawn/wait/stop helpers and context manager for robot runtimes."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import RuntimeComponentSpec
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.logging import get_logger
from rpent.utils.rpc import wait_for_ready

if TYPE_CHECKING:
    from rpent.robots.robot_spec import RobotSpec
    from rpent.utils.rpc import RpcClient

__all__ = [
    "RobotRuntime",
    "close_runtime_clients",
    "open_robot_runtime",
    "select_runtime_components",
    "startup_guard",
    "stop_owned_daemons",
    "try_spawn_server",
    "try_wait_server",
]

_TEARDOWN_LOGGER = get_logger("teardown")


@runtime_checkable
class _ClosableClient(Protocol):
    def close(self) -> None: ...


def _close_client_quietly(client: Any) -> None:
    try:
        if isinstance(client, BaseEnvClient):
            client.close_transport()
        elif isinstance(client, _ClosableClient):
            client.close()
    except Exception:
        _TEARDOWN_LOGGER.debug("Failed to close client %r.", client, exc_info=True)


def close_runtime_clients(
    runtime_kwargs: Mapping[str, Any], errors: list[str] | None = None
) -> list[str]:
    """Close client sessions in reverse order (``close_transport`` for env clients)."""
    out = [] if errors is None else errors
    seen: set[int] = set()
    first_base_exc: BaseException | None = None
    for name, value in reversed(list(runtime_kwargs.items())):
        if value is None or id(value) in seen:
            continue
        is_env = isinstance(value, BaseEnvClient)
        if not (is_env or isinstance(value, _ClosableClient)):
            continue
        seen.add(id(value))
        try:
            value.close_transport() if is_env else value.close()
        except Exception as exc:
            _TEARDOWN_LOGGER.warning("Failed to close runtime client %s: %s", name, exc)
            out.append(f"{name}: {type(exc).__name__}: {exc}")
        except BaseException as exc:
            if first_base_exc is None:
                first_base_exc = exc
    if first_base_exc is not None:
        raise first_base_exc
    return out


class RobotRuntime:
    """Context-managed owner for ``init_runtime`` daemons and client resources."""

    def __init__(
        self, daemons: Sequence[ProcessDaemon], resources: dict[str, Any]
    ) -> None:
        self.daemons = [
            d for i, d in enumerate(daemons) if all(d is not p for p in daemons[:i])
        ]
        self.resources, self.cleanup_errors, self._closed = resources, [], False

    def close(self) -> None:
        if self._closed:
            return
        first_base_exc: BaseException | None = None
        try:
            try:
                close_runtime_clients(self.resources, self.cleanup_errors)
            except BaseException as exc:
                first_base_exc = exc
            for daemon in reversed(self.daemons):
                try:
                    daemon.stop()
                except Exception as exc:
                    _TEARDOWN_LOGGER.warning(
                        "Failed to stop daemon %s: %s", daemon.name, exc
                    )
                    self.cleanup_errors.append(
                        f"{daemon.name}: {type(exc).__name__}: {exc}"
                    )
                except BaseException as exc:
                    if first_base_exc is None:
                        first_base_exc = exc
        finally:
            self._closed = True
        if first_base_exc is not None:
            raise first_base_exc

    def __enter__(self) -> RobotRuntime:
        return self

    def __exit__(self, *_: Any) -> Literal[False]:
        self.close()
        return False


def open_robot_runtime(
    robot_spec: RobotSpec,
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None = None,
) -> RobotRuntime:
    """Call ``robot_spec.init_runtime`` and wrap the result in :class:`RobotRuntime`."""
    return RobotRuntime(
        *robot_spec.init_runtime(args, output_dir, dashboard_events, components)
    )


def select_runtime_components(
    args: argparse.Namespace,
    components: Sequence[RuntimeComponentSpec],
    requested: set[str] | None = None,
) -> tuple[RuntimeComponentSpec, ...]:
    """Select the same services for Dashboard and robot startup."""
    if requested is not None and (
        unknown := requested - {c["name"] for c in components}
    ):
        raise ValueError(f"unknown runtime components: {sorted(unknown)}")
    return tuple(
        c
        for c in components
        if (requested is None or c["name"] in requested)
        and (not c.get("planners") or getattr(args, "planner", None) in c["planners"])
        and not (getattr(args, "no_am", False) and c.get("role") == "action_model")
    )


def stop_owned_daemons(
    daemons: dict[str, ProcessDaemon], dashboard_events: DashboardEventSink
) -> None:
    """Stop owned daemons in reverse insertion order and emit ``pending``."""
    while daemons:
        component, daemon = daemons.popitem()
        try:
            daemon.stop()
        except Exception:
            _TEARDOWN_LOGGER.debug(
                "Failed to stop daemon %s.", component, exc_info=True
            )
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


@contextmanager
def startup_guard(
    owned_daemons: dict[str, ProcessDaemon], dashboard_events: DashboardEventSink
) -> Iterator[list[Any]]:
    """Close registered clients and stop owned daemons if startup raises."""
    clients: list[Any] = []
    try:
        yield clients
    except BaseException:
        while clients:
            _close_client_quietly(clients.pop())
        stop_owned_daemons(owned_daemons, dashboard_events)
        raise


def _rollback_step(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    exc: BaseException,
    label: str,
    rpc: RpcClient | None = None,
    clients: list[Any] | None = None,
) -> BaseException:
    if rpc is not None:
        _close_client_quietly(rpc)
        if clients is not None:
            clients[:] = [c for c in clients if c is not rpc]
    stop_owned_daemons(daemons, dashboard_events)
    try:
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
    except Exception:
        _TEARDOWN_LOGGER.warning(
            "Failed to emit 'failed' status for %s during rollback",
            component,
            exc_info=True,
        )
    if isinstance(exc, Exception) and not isinstance(exc, RuntimeError):
        return RuntimeError(f"[{component}] {label}: {exc}")
    return exc


def try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]],
    *,
    clients: list[Any] | None = None,
) -> tuple[ProcessDaemon | None, RpcClient]:
    rpc: RpcClient | None = None
    try:
        dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        if clients is not None:
            clients.append(rpc)
        return daemon, rpc
    except BaseException as exc:
        err = _rollback_step(
            daemons, dashboard_events, component, exc, "spawn failed", rpc, clients
        )
        if err is not exc:
            raise err from exc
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
    clients: list[Any] | None = None,
):
    try:
        wait_for_ready(rpc, daemon=daemon, timeout_s=timeout_s)
        result = post_fn() if post_fn is not None else None
        dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
        return result
    except BaseException as exc:
        err = _rollback_step(
            daemons,
            dashboard_events,
            component,
            exc,
            "wait / client connect failed",
            rpc,
            clients,
        )
        if err is not exc:
            raise err from exc
        raise
