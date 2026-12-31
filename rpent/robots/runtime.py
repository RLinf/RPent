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

"""Declarative runtime service lifecycle with deterministic LIFO teardown.

Robots that define :attr:`~rpent.robots.robot_spec.RobotSpec.open_runtime`
compose :class:`ServiceSpec` entries and :class:`Owned` resource wrappers via
:func:`start_services`, returning a context-managed :class:`RobotRuntime` with
deterministic LIFO teardown backed by :class:`~rpent.utils.teardown.TeardownStack`.
Hosts call :func:`open_robot_runtime`, which invokes ``open_runtime`` when set
or wraps ``init_runtime`` via :meth:`RobotRuntime.from_init_runtime`.
"""

from __future__ import annotations

import logging
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import RuntimeComponentSpec
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.logging import get_logger
from rpent.utils.rpc import wait_for_ready
from rpent.utils.teardown import CleanupError, TeardownStack, merge_interrupt

if TYPE_CHECKING:
    from rpent.robots.robot_spec import RobotSpec
    from rpent.utils.rpc import RpcClient

__all__ = [
    "Owned",
    "RobotRuntime",
    "ServiceSpec",
    "close_runtime_clients",
    "open_robot_runtime",
    "select_runtime_components",
    "start_services",
    "stop_owned_daemons",
    "try_spawn_server",
    "try_wait_server",
]

logger = get_logger(__name__)
_TEARDOWN_LOGGER = get_logger("teardown")

T = TypeVar("T")


@runtime_checkable
class _ClosableClient(Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class Owned(Generic[T]):
    """Wrap a runtime resource whose lifecycle is owned by :class:`RobotRuntime`.

    Unwrapped resources returned from :class:`ServiceSpec` hooks are exposed in
    :attr:`RobotRuntime.resources` as borrowed handles and are never closed by
    reflection (preventing remote ``env.close()`` calls on ``BaseEnvClient``).
    """

    value: T
    close: Callable[[T], None] | None = None

    def close_resource(self) -> None:
        """Close the wrapped resource, preferring the explicit ``close`` callable."""
        if self.close is not None:
            self.close(self.value)
        else:
            self.value.close()


@dataclass(frozen=True)
class ServiceSpec:
    """Declarative specification for one named runtime service.

    A service uses exactly one mode:

    - **RPC-backed** (``start`` + ``connect``): ``start()`` spawns or borrows an
      ``(optional ProcessDaemon, RpcClient)`` pair whose transport and daemon
      are owned by :class:`RobotRuntime`; ``connect(rpc, daemon)``
      waits/validates and returns runtime resources (wrapping any separately
      owned clients in :class:`Owned`).
    - **Direct attach** (``attach``): ``attach()`` connects directly (e.g. an
      external HTTP/WAM client or in-process backend) and returns runtime
      resources (wrapping owned handles in :class:`Owned`).
    """

    name: str
    start: Callable[[], tuple[ProcessDaemon | None, RpcClient]] | None = None
    connect: Callable[[RpcClient, ProcessDaemon | None], Mapping[str, Any]] | None = (
        None
    )
    attach: Callable[[], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ServiceSpec.name must be a non-empty string")
        is_attach = (
            self.attach is not None and self.start is None and self.connect is None
        )
        is_rpc = (
            self.attach is None and self.start is not None and self.connect is not None
        )
        if not (is_attach or is_rpc):
            raise ValueError(
                f"ServiceSpec {self.name!r} must set either attach alone "
                "or both start and connect"
            )


class RobotRuntime:
    """Context-managed runtime resources and owned daemons with LIFO teardown."""

    def __init__(
        self,
        *,
        resources: Mapping[str, Any],
        daemons: Sequence[ProcessDaemon] = (),
        _stack: TeardownStack | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.resources: dict[str, Any] = dict(resources)
        self.daemons: tuple[ProcessDaemon, ...] = tuple(daemons)
        self._logger: logging.Logger = _TEARDOWN_LOGGER if logger is None else logger
        self._stack: TeardownStack = (
            TeardownStack("robot.runtime", logger=self._logger)
            if _stack is None
            else _stack
        )

    @property
    def cleanup_errors(self) -> tuple[CleanupError, ...]:
        """Errors captured during :meth:`close`."""
        return self._stack.errors

    @classmethod
    def empty(cls) -> RobotRuntime:
        """Return an empty runtime owning no resources or daemons."""
        return cls(
            resources={}, daemons=(), _stack=TeardownStack("robot.runtime.empty")
        )

    @classmethod
    def from_init_runtime(
        cls,
        daemons: Sequence[ProcessDaemon],
        runtime_kwargs: Mapping[str, Any],
        *,
        logger: logging.Logger | None = None,
    ) -> RobotRuntime:
        """Build a :class:`RobotRuntime` from an ``init_runtime`` result.

        Daemons are registered before client teardown so LIFO closes client
        transports/sessions first and then stops owned daemons in reverse spawn
        order.
        """
        stack = TeardownStack("runtime.init_runtime", logger=logger)
        seen_daemons: set[int] = set()
        unique_daemons: list[ProcessDaemon] = []
        for idx, daemon in enumerate(daemons):
            if id(daemon) in seen_daemons:
                continue
            seen_daemons.add(id(daemon))
            unique_daemons.append(daemon)
            label = daemon.name or f"daemon[{idx}]"
            stack.callback(f"{label}.stop", daemon.stop)

        def _close_clients() -> None:
            errors = close_runtime_clients(runtime_kwargs)
            if errors:
                raise RuntimeError("; ".join(errors))

        stack.callback("runtime.clients.close", _close_clients)
        return cls(
            resources=dict(runtime_kwargs),
            daemons=tuple(unique_daemons),
            _stack=stack,
            logger=logger,
        )

    def close(self) -> list[CleanupError]:
        """Idempotently tear down owned resources, RPC transports, and daemons (LIFO)."""
        return self._stack.close()

    def __enter__(self) -> RobotRuntime:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        del tb
        if exc_type is None:
            self.close()
            return False
        try:
            self.close()
        except BaseException as close_exc:
            preferred = merge_interrupt(exc, close_exc)
            if preferred is exc:
                self._logger.warning(
                    "Suppressed %s during %s teardown because %s is already active",
                    type(close_exc).__name__,
                    self._stack.name,
                    type(exc).__name__,
                )
                return False
            assert preferred is not None
            raise preferred
        return False


def _record_outputs(
    spec_name: str,
    outputs: Mapping[str, Any],
    resources: dict[str, Any],
    stack: TeardownStack,
) -> None:
    for key, value in outputs.items():
        if isinstance(value, Owned):
            stack.callback(f"{spec_name}.{key}.close", value.close_resource)
            resources[key] = value.value
        else:
            resources[key] = value


def _order_service_specs(
    specs: Sequence[ServiceSpec],
    wait_order: Sequence[str] | None,
) -> tuple[dict[str, ServiceSpec], list[str]]:
    spec_map: dict[str, ServiceSpec] = {}
    for spec in specs:
        if spec.name in spec_map:
            raise ValueError(f"duplicate service name: {spec.name!r}")
        spec_map[spec.name] = spec

    if wait_order is None:
        return spec_map, list(spec_map)

    unknown = [name for name in wait_order if name not in spec_map]
    if unknown:
        raise ValueError(f"wait_order references unknown services: {unknown}")
    return spec_map, list(dict.fromkeys([*wait_order, *spec_map]))


def _attach_service(
    spec: ServiceSpec,
    *,
    dashboard_events: DashboardEventSink,
    resources: dict[str, Any],
    stack: TeardownStack,
    failed_name_ref: list[str | None],
) -> None:
    if spec.attach is None:
        raise RuntimeError(
            f"[{spec.name}] expected attach hook on direct-attach ServiceSpec"
        )
    dashboard_events.emit(RuntimeStatusEvent(spec.name, "starting"))
    outputs = spec.attach()
    # Emit "pending" for every attached service except the failing one so
    # rolled-back services reset cleanly while the failing one keeps "failed".
    # Register "pending" before Owned resources so LIFO closes clients first.
    stack.callback(
        f"{spec.name}.pending",
        lambda n=spec.name: (
            dashboard_events.emit(RuntimeStatusEvent(n, "pending"))
            if n != failed_name_ref[0]
            else None
        ),
    )
    _record_outputs(spec.name, outputs, resources, stack)
    dashboard_events.emit(RuntimeStatusEvent(spec.name, "ready"))


def _spawn_rpc_service(
    spec: ServiceSpec,
    *,
    dashboard_events: DashboardEventSink,
    daemons: list[ProcessDaemon],
    rpc_services: dict[str, tuple[ProcessDaemon | None, RpcClient]],
    stack: TeardownStack,
    failed_name_ref: list[str | None],
) -> None:
    if spec.start is None:
        raise RuntimeError(f"[{spec.name}] expected start hook on RPC ServiceSpec")
    dashboard_events.emit(RuntimeStatusEvent(spec.name, "starting"))
    daemon, rpc = spec.start()
    rpc_services[spec.name] = (daemon, rpc)
    # Emit "pending" for every started service except the failing one so
    # rolled-back services reset cleanly while the failing one keeps "failed".
    stack.callback(
        f"{spec.name}.pending",
        lambda n=spec.name: (
            dashboard_events.emit(RuntimeStatusEvent(n, "pending"))
            if n != failed_name_ref[0]
            else None
        ),
    )
    if daemon is not None:
        daemons.append(daemon)
        stack.callback(f"{spec.name}.daemon.stop", daemon.stop)
    stack.callback(f"{spec.name}.rpc.close", rpc.close)


def _connect_rpc_service(
    spec: ServiceSpec,
    *,
    dashboard_events: DashboardEventSink,
    rpc_services: Mapping[str, tuple[ProcessDaemon | None, RpcClient]],
    resources: dict[str, Any],
    stack: TeardownStack,
) -> None:
    if spec.connect is None:
        raise RuntimeError(f"[{spec.name}] expected connect hook after spawn")
    daemon, rpc = rpc_services[spec.name]
    outputs = spec.connect(rpc, daemon)
    _record_outputs(spec.name, outputs, resources, stack)
    dashboard_events.emit(RuntimeStatusEvent(spec.name, "ready"))


def start_services(
    specs: Sequence[ServiceSpec],
    *,
    dashboard_events: DashboardEventSink,
    wait_order: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
) -> RobotRuntime:
    """Start and connect declarative runtime services with atomic rollback.

    Leading ``attach`` specs (according to ``wait_order`` or ``specs`` order)
    are validated before any local RPC daemon is spawned, so incompatible
    external endpoints fail fast. All RPC-backed services are spawned before
    their ``connect`` hooks run so local daemons boot in parallel.

    On any failure (including :class:`BaseException`), already-started RPC
    transports, daemons, and :class:`Owned` resources are torn down in LIFO
    order; previously started or ready services emit ``"pending"`` while the
    failing service ends in ``"failed"``.
    """
    if not specs:
        return RobotRuntime.empty()

    spec_map, ordered_names = _order_service_specs(specs, wait_order)
    stack = TeardownStack("robot.runtime", logger=logger)
    resources: dict[str, Any] = {}
    daemons: list[ProcessDaemon] = []
    rpc_services: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    active_name: str | None = None
    failed_name_ref: list[str | None] = [None]

    try:
        # Validate leading attach specs before spawning local daemons.
        remaining_names: list[str] = []
        seen_rpc = False
        for name in ordered_names:
            spec = spec_map[name]
            if not seen_rpc and spec.attach is not None:
                active_name = spec.name
                _attach_service(
                    spec,
                    dashboard_events=dashboard_events,
                    resources=resources,
                    stack=stack,
                    failed_name_ref=failed_name_ref,
                )
                active_name = None
            else:
                seen_rpc = True
                remaining_names.append(name)

        # Phase 1: spawn all RPC-backed services in ordered_names order so
        # daemons boot in parallel.
        for name in ordered_names:
            spec = spec_map[name]
            if spec.start is None:
                continue
            active_name = spec.name
            _spawn_rpc_service(
                spec,
                dashboard_events=dashboard_events,
                daemons=daemons,
                rpc_services=rpc_services,
                stack=stack,
                failed_name_ref=failed_name_ref,
            )
            active_name = None

        # Phase 2: connect remaining services in wait_order / spec order.
        for name in remaining_names:
            spec = spec_map[name]
            active_name = spec.name
            if spec.attach is not None:
                _attach_service(
                    spec,
                    dashboard_events=dashboard_events,
                    resources=resources,
                    stack=stack,
                    failed_name_ref=failed_name_ref,
                )
            else:
                _connect_rpc_service(
                    spec,
                    dashboard_events=dashboard_events,
                    rpc_services=rpc_services,
                    resources=resources,
                    stack=stack,
                )
            active_name = None
    except BaseException as exc:
        failed_name_ref[0] = active_name
        rollback_logger = _TEARDOWN_LOGGER if logger is None else logger
        primary_exc = (
            _emit_failed_status(
                dashboard_events,
                active_name,
                exc,
                rollback_logger=rollback_logger,
                context="rollback",
            )
            if active_name is not None
            else exc
        )
        try:
            stack.close()
        except BaseException as close_exc:
            preferred = merge_interrupt(primary_exc, close_exc)
            if preferred is not None and preferred is not primary_exc:
                raise preferred from None
            rollback_logger.warning(
                "Suppressed %s during %s rollback because %s is already active",
                type(close_exc).__name__,
                stack.name,
                type(primary_exc).__name__,
            )
        if primary_exc is not exc:
            raise primary_exc from None
        if isinstance(exc, Exception) and not isinstance(exc, RuntimeError):
            label = active_name or "runtime"
            raise RuntimeError(f"[{label}] {exc}") from exc
        raise

    return RobotRuntime(
        resources=resources, daemons=daemons, _stack=stack, logger=logger
    )


def open_robot_runtime(
    spec: RobotSpec,
    args: Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None = None,
) -> RobotRuntime:
    """Open a robot's runtime via ``open_runtime`` or its ``init_runtime`` hook."""
    if spec.open_runtime is not None:
        return spec.open_runtime(args, output_dir, dashboard_events, components)
    if spec.init_runtime is None:
        raise RuntimeError(
            f"[{spec.name}] robot defines neither open_runtime nor init_runtime"
        )
    daemons, runtime_kwargs = spec.init_runtime(
        args, output_dir, dashboard_events, components
    )
    return RobotRuntime.from_init_runtime(daemons, runtime_kwargs)


def close_runtime_clients(runtime_kwargs: Mapping[str, Any]) -> list[str]:
    """Close closable client sessions from ``init_runtime`` in reverse order.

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
            logger.debug(
                "Failed to stop daemon %s during cleanup.", component, exc_info=True
            )
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


def _close_rpc_quietly(rpc: RpcClient | None) -> None:
    if rpc is None:
        return
    try:
        rpc.close()
    except Exception:
        logger.debug(
            "Failed to close RPC client %r during cleanup.", rpc, exc_info=True
        )


def _emit_failed_status(
    dashboard_events: DashboardEventSink,
    component: str,
    exc: BaseException,
    *,
    rollback_logger: logging.Logger,
    context: str = "rollback",
) -> BaseException:
    try:
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
    except Exception:
        rollback_logger.warning(
            "Failed to emit 'failed' status for %s during %s",
            component,
            context,
            exc_info=True,
        )
    except BaseException as emit_exc:
        preferred = merge_interrupt(exc, emit_exc)
        if preferred is not None and preferred is not exc:
            return preferred
        rollback_logger.warning(
            "Suppressed %s from %s failure status emit because %s is already active",
            type(emit_exc).__name__,
            component,
            type(exc).__name__,
        )
    return exc


def try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcClient]],
) -> tuple[ProcessDaemon | None, RpcClient]:
    rpc: RpcClient | None = None
    try:
        dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc
    except BaseException as exc:
        _close_rpc_quietly(rpc)
        stop_owned_daemons(daemons, dashboard_events)
        primary_exc = _emit_failed_status(
            dashboard_events,
            component,
            exc,
            rollback_logger=logger,
            context="spawn rollback",
        )
        if primary_exc is not exc:
            raise primary_exc from None
        if isinstance(exc, Exception) and not isinstance(exc, RuntimeError):
            raise RuntimeError(f"[{component}] spawn failed: {exc}") from exc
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
        dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
        return result
    except BaseException as exc:
        _close_rpc_quietly(rpc)
        stop_owned_daemons(daemons, dashboard_events)
        primary_exc = _emit_failed_status(
            dashboard_events,
            component,
            exc,
            rollback_logger=logger,
            context="wait rollback",
        )
        if primary_exc is not exc:
            raise primary_exc from None
        if isinstance(exc, Exception) and not isinstance(exc, RuntimeError):
            raise RuntimeError(
                f"[{component}] wait / client connect failed: {exc}"
            ) from exc
        raise
