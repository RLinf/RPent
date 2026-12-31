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

"""Unit tests for declarative RobotRuntime, ServiceSpec, Owned, and MetaWorld lifecycle."""

from __future__ import annotations

import argparse
import logging
import signal
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock

import pytest

from components.models.molmo.client import MolmoClient
from robots.metaworld import robot_spec as mw_spec
from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import (
    DashboardEvent,
    DashboardEventSink,
    RuntimeStatusEvent,
)
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    Owned,
    RobotRuntime,
    ServiceSpec,
    close_runtime_clients,
    open_robot_runtime,
    start_services,
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.teardown import GracefulTermination


class _Events:
    enabled = False

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def emit(self, event: DashboardEvent) -> None:
        if isinstance(event, RuntimeStatusEvent):
            self.events.append((event.component, event.status))


class _FakeEnvClient(BaseEnvClient):
    def __init__(self, log: list[str], name: str = "env") -> None:
        self._log = log
        self._name = name
        self._client = SimpleNamespace(
            close=lambda: self._log.append(f"{self._name}.close_transport")
        )

    def close(self) -> None:
        self._log.append(f"{self._name}.close")
        raise AssertionError("BaseEnvClient.close() must never be called by teardown")


class _FakeClosable:
    def __init__(self, log: list[str], name: str, *, fail: bool = False) -> None:
        self._log = log
        self.name = name
        self._fail = fail

    def close(self) -> None:
        self._log.append(f"{self.name}.close")
        if self._fail:
            raise RuntimeError(f"{self.name} close boom")


class _FakeDaemon:
    def __init__(self, log: list[str], name: str) -> None:
        self.name = name
        self._log = log

    def stop(self) -> None:
        self._log.append(f"{self.name}.stop")


def _raise(exc: BaseException) -> Callable[[], NoReturn]:
    def _call() -> NoReturn:
        raise exc

    return _call


def _metaworld_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mw_spec.get_robot_spec().add_cli_args(parser, False)
    return parser.parse_args(list(argv))


def _dummy_prompts() -> PromptBundle:
    return PromptBundle(system=lambda **_: "sys", user=lambda **_: "usr")


def _dummy_spec(
    *,
    init_runtime: (
        Callable[
            [argparse.Namespace, Path, DashboardEventSink, set[str] | None],
            tuple[list[ProcessDaemon], dict[str, object]],
        ]
        | None
    ) = None,
    open_runtime: (
        Callable[
            [argparse.Namespace, Path, DashboardEventSink, set[str] | None],
            RobotRuntime,
        ]
        | None
    ) = None,
) -> RobotSpec:
    return RobotSpec(
        name="dummy",
        prompts=_dummy_prompts(),
        add_cli_args=lambda parser, use_dashboard=False: None,
        parse_config=lambda args: RunConfig(
            recipe_tag="r",
            output_dir=Path("."),
            prompt_vars={},
            task_desc={},
        ),
        init_runtime=init_runtime,
        open_runtime=open_runtime,
    )


def _patch_metaworld(
    monkeypatch: pytest.MonkeyPatch,
    *,
    wam_client: Mock,
    daemon: Mock,
    rpc: Mock,
    env_client: Mock | None = None,
    wait_side_effect: BaseException | None = None,
) -> None:
    import components.sim.metaworld.wam_client as wam_mod
    import robots.metaworld.env_client as env_mod

    monkeypatch.setattr(
        wam_mod.MetaWorldWAMClient, "connect", Mock(return_value=wam_client)
    )
    monkeypatch.setattr(mw_spec, "_spawn", Mock(return_value=(daemon, rpc)))
    monkeypatch.setattr(
        mw_spec,
        "wait_for_ready",
        Mock(side_effect=wait_side_effect) if wait_side_effect is not None else Mock(),
    )
    if env_client is not None:
        monkeypatch.setattr(
            env_mod, "MetaWorldEnvClient", Mock(return_value=env_client)
        )


def test_service_spec_and_robot_spec_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ServiceSpec(name="", attach=dict)
    with pytest.raises(ValueError, match="either attach alone or both"):
        ServiceSpec(name="s")
    with pytest.raises(ValueError, match="either attach alone or both"):
        ServiceSpec(name="s", start=lambda: (None, Mock()))
    with pytest.raises(ValueError, match="either attach alone or both"):
        ServiceSpec(
            name="s",
            attach=dict,
            start=lambda: (None, Mock()),
            connect=lambda _rpc, _daemon: {},
        )
    with pytest.raises(ValueError, match="open_runtime or init_runtime"):
        _dummy_spec()


def test_start_services_lifo_teardown_and_idempotent_close() -> None:
    log: list[str] = []
    events = _Events()
    env_daemon = _FakeDaemon(log, "env_daemon")
    env_rpc = _FakeClosable(log, "env_rpc")
    env_client = _FakeEnvClient(log, "env_client")
    molmo_rpc = _FakeClosable(log, "molmo_rpc")
    molmo_wrapper = SimpleNamespace(molmo=MolmoClient(molmo_rpc))

    specs = [
        ServiceSpec(
            name="env",
            start=lambda: (env_daemon, env_rpc),
            connect=lambda rpc, daemon: {
                "env_client": env_client,
                "geometry_grounder": Owned(
                    molmo_wrapper, close=lambda w: w.molmo.close()
                ),
            },
        )
    ]

    with start_services(specs, dashboard_events=events) as runtime:
        assert runtime.resources == {
            "env_client": env_client,
            "geometry_grounder": molmo_wrapper,
        }
        assert runtime.daemons == (env_daemon,)
        assert events.events == [("env", "starting"), ("env", "ready")]

    # Owned wrapper closes first -> RPC closes -> daemon stops -> pending emitted.
    # Borrowed BaseEnvClient is never sent close() or close_transport().
    assert log == ["molmo_rpc.close", "env_rpc.close", "env_daemon.stop"]
    assert events.events[-1] == ("env", "pending")
    assert runtime.close() == []
    assert log == ["molmo_rpc.close", "env_rpc.close", "env_daemon.stop"]


def test_start_services_parallel_spawn_wait_order_and_rollback() -> None:
    log: list[str] = []
    events = _Events()
    d_env = _FakeDaemon(log, "d_env")
    d_vla = _FakeDaemon(log, "d_vla")
    rpc_env = _FakeClosable(log, "rpc_env")
    rpc_vla = _FakeClosable(log, "rpc_vla")
    owned_vla = _FakeClosable(log, "owned_vla")

    def _start(
        name: str, daemon: _FakeDaemon, rpc: _FakeClosable
    ) -> Callable[[], tuple[_FakeDaemon, _FakeClosable]]:
        def _fn() -> tuple[_FakeDaemon, _FakeClosable]:
            log.append(f"start.{name}")
            return daemon, rpc

        return _fn

    def _connect_vla(_rpc: object, _daemon: object) -> dict[str, Owned[_FakeClosable]]:
        log.append("connect.vla")
        return {"vla_client": Owned(owned_vla)}

    def _connect_env(_rpc: object, _daemon: object) -> NoReturn:
        log.append("connect.env")
        raise KeyboardInterrupt("env connect aborted")

    specs = [
        ServiceSpec(
            name="env", start=_start("env", d_env, rpc_env), connect=_connect_env
        ),
        ServiceSpec(
            name="vla", start=_start("vla", d_vla, rpc_vla), connect=_connect_vla
        ),
    ]

    with pytest.raises(KeyboardInterrupt, match="env connect aborted"):
        start_services(specs, dashboard_events=events, wait_order=["vla", "env"])

    # Both daemons spawned in wait_order before waiting, then waited in wait_order.
    assert log[:4] == ["start.vla", "start.env", "connect.vla", "connect.env"]
    # Failing service keeps "failed"; previously ready vla closes and resets to "pending".
    assert events.events == [
        ("vla", "starting"),
        ("env", "starting"),
        ("vla", "ready"),
        ("env", "failed"),
        ("vla", "pending"),
    ]
    assert "owned_vla.close" in log
    assert "rpc_vla.close" in log and "d_vla.stop" in log
    assert "rpc_env.close" in log and "d_env.stop" in log
    assert (
        log.index("owned_vla.close")
        < log.index("rpc_vla.close")
        < log.index("d_vla.stop")
    )
    assert log.index("rpc_env.close") < log.index("d_env.stop")


def test_start_services_phase1_failure_resets_starting_service_to_pending() -> None:
    log: list[str] = []
    events = _Events()
    d_first = _FakeDaemon(log, "d_first")
    rpc_first = _FakeClosable(log, "rpc_first")

    specs = [
        ServiceSpec(
            name="first",
            start=lambda: (d_first, rpc_first),
            connect=lambda _rpc, _daemon: {},
        ),
        ServiceSpec(
            name="second",
            start=_raise(RuntimeError("second spawn boom")),
            connect=lambda _rpc, _daemon: {},
        ),
    ]

    with pytest.raises(RuntimeError, match="second spawn boom"):
        start_services(specs, dashboard_events=events)

    assert log == ["rpc_first.close", "d_first.stop"]
    assert events.events == [
        ("first", "starting"),
        ("second", "starting"),
        ("second", "failed"),
        ("first", "pending"),
    ]


def test_start_services_closes_stack_if_emit_failed_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    d_first = _FakeDaemon(log, "d_first")
    rpc_first = _FakeClosable(log, "rpc_first")
    emitted: list[tuple[str, str]] = []

    class _ExplodingFailedSink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent):
                emitted.append((event.component, event.status))
                if event.status == "failed":
                    raise RuntimeError("emit failed boom")

    specs = [
        ServiceSpec(
            name="first",
            start=lambda: (d_first, rpc_first),
            connect=lambda _rpc, _daemon: {},
        ),
        ServiceSpec(
            name="second",
            start=_raise(RuntimeError("second boom")),
            connect=lambda _rpc, _daemon: {},
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(RuntimeError, match="second boom"):
            start_services(specs, dashboard_events=_ExplodingFailedSink())

    assert log == ["rpc_first.close", "d_first.stop"]
    assert emitted == [
        ("first", "starting"),
        ("second", "starting"),
        ("second", "failed"),
        ("first", "pending"),
    ]
    assert "Failed to emit 'failed' status for second during rollback" in caplog.text


def test_robot_runtime_exit_preserves_graceful_termination(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    gt = GracefulTermination(signal.SIGTERM)
    ki = KeyboardInterrupt("plain")
    runtime = RobotRuntime.empty()
    monkeypatch.setattr(runtime, "close", Mock(side_effect=ki))

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(GracefulTermination) as exc_info:
            with runtime:
                raise gt

    assert exc_info.value is gt
    assert "Suppressed KeyboardInterrupt during robot.runtime.empty teardown" in (
        caplog.text
    )


def test_start_services_rollback_preserves_graceful_termination_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gt = GracefulTermination(signal.SIGTERM)
    ki = KeyboardInterrupt("plain rollback interrupt")
    log: list[str] = []
    d_first = _FakeDaemon(log, "d_first")
    rpc_first = _FakeClosable(log, "rpc_first")
    owned_first = _FakeClosable(log, "owned_first")

    class _ExplodingFailedSink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent) and event.status == "failed":
                raise RuntimeError("emit failed during gt")

    def _connect_first(_rpc: object, _daemon: object) -> dict[str, Owned[object]]:
        return {
            "failing": Owned(
                object(),
                close=lambda _v: (_ for _ in ()).throw(ki),
            ),
            "boom": Owned(_FakeClosable(log, "boom", fail=True)),
            "ok": Owned(owned_first),
        }

    d_second = _FakeDaemon(log, "d_second")
    rpc_second = _FakeClosable(log, "rpc_second")
    specs = [
        ServiceSpec(
            name="first",
            start=lambda: (d_first, rpc_first),
            connect=_connect_first,
        ),
        ServiceSpec(
            name="second",
            start=lambda: (d_second, rpc_second),
            connect=lambda _rpc, _daemon: (_ for _ in ()).throw(gt),
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(GracefulTermination) as exc_info:
            start_services(specs, dashboard_events=_ExplodingFailedSink())

    assert exc_info.value is gt
    assert "owned_first.close" in log
    assert "rpc_first.close" in log
    assert "d_first.stop" in log
    assert "Failed to emit 'failed' status for second during rollback" in caplog.text
    assert "boom close boom" in caplog.text
    assert "Suppressed KeyboardInterrupt during robot.runtime rollback" in caplog.text


def test_robot_runtime_close_logs_failure_via_teardown_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    bad_client = _FakeClosable(log, "bad", fail=True)
    runtime = RobotRuntime.from_init_runtime([], {"bad_client": bad_client})

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        errors = runtime.close()

    assert len(errors) == 1
    assert "runtime.clients.close failed" in caplog.text


def test_start_services_rejects_duplicates_and_unknown_wait_order() -> None:
    s = ServiceSpec(name="env", attach=dict)
    with pytest.raises(ValueError, match="duplicate"):
        start_services([s, s], dashboard_events=_Events())
    with pytest.raises(ValueError, match="unknown"):
        start_services([s], dashboard_events=_Events(), wait_order=["missing"])


def test_start_services_empty_returns_empty_runtime() -> None:
    runtime = start_services([], dashboard_events=_Events())
    assert runtime.resources == {}
    assert runtime.daemons == ()
    assert runtime.close() == []


def test_robot_runtime_from_init_runtime_and_open_robot_runtime_bridge(
    tmp_path: Path,
) -> None:
    log: list[str] = []
    d1 = _FakeDaemon(log, "d1")
    d2 = _FakeDaemon(log, "d2")
    env = _FakeEnvClient(log, "env")
    wam = _FakeClosable(log, "wam", fail=True)

    compat_spec = _dummy_spec(
        init_runtime=lambda a, o, e, c: (
            [d1, d2, d1],
            {"env_client": env, "env_alias": env, "wam_client": wam, "none": None},
        )
    )
    runtime = open_robot_runtime(compat_spec, argparse.Namespace(), tmp_path, _Events())
    assert runtime.daemons == (d1, d2)
    errors = runtime.close()
    assert len(errors) == 1
    assert "wam_client" in str(errors[0].error)
    assert log == ["wam.close", "env.close_transport", "d2.stop", "d1.stop"]

    # Prefer open_runtime over init_runtime when both are set.
    opened = RobotRuntime.empty()
    init_runtime_called = Mock(
        side_effect=AssertionError("should not call init_runtime")
    )
    modern_spec = _dummy_spec(
        init_runtime=init_runtime_called,
        open_runtime=lambda a, o, e, c: opened,
    )
    assert (
        open_robot_runtime(modern_spec, argparse.Namespace(), tmp_path, _Events())
        is opened
    )
    init_runtime_called.assert_not_called()


def test_close_runtime_clients_uses_close_transport_and_dedupes() -> None:
    log: list[str] = []
    env = _FakeEnvClient(log, "env")
    wam = _FakeClosable(log, "wam")
    assert (
        close_runtime_clients(
            {"env_client": env, "env_alias": env, "wam_client": wam, "none_val": None}
        )
        == []
    )
    assert log == ["wam.close", "env.close_transport"]


def test_start_services_rollback_closes_stack_when_emit_failed_raises_keyboard_interrupt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gt = GracefulTermination(signal.SIGTERM)
    ki = KeyboardInterrupt("emit failed interrupt")
    log: list[str] = []
    d_first = _FakeDaemon(log, "d_first")
    rpc_first = _FakeClosable(log, "rpc_first")
    owned_first = _FakeClosable(log, "owned_first")
    d_second = _FakeDaemon(log, "d_second")
    rpc_second = _FakeClosable(log, "rpc_second")
    emitted: list[tuple[str, str]] = []

    class _InterruptOnFailedSink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent):
                emitted.append((event.component, event.status))
                if event.status == "failed":
                    raise ki

    specs = [
        ServiceSpec(
            name="first",
            start=lambda: (d_first, rpc_first),
            connect=lambda _rpc, _daemon: {"ok": Owned(owned_first)},
        ),
        ServiceSpec(
            name="second",
            start=lambda: (d_second, rpc_second),
            connect=lambda _rpc, _daemon: (_ for _ in ()).throw(gt),
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(GracefulTermination) as exc_info:
            start_services(specs, dashboard_events=_InterruptOnFailedSink())

    assert exc_info.value is gt
    assert "owned_first.close" in log
    assert "rpc_first.close" in log
    assert "d_first.stop" in log
    assert "rpc_second.close" in log
    assert "d_second.stop" in log
    assert (
        "Suppressed KeyboardInterrupt from second failure status emit "
        "because GracefulTermination is already active"
    ) in caplog.text
    assert emitted[-1] == ("first", "pending")


def test_try_spawn_server_stops_daemons_when_emit_starting_raises() -> None:
    log: list[str] = []
    daemons = {"prev": _FakeDaemon(log, "prev")}
    emitted: list[tuple[str, str]] = []

    class _FailStartingSink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent):
                emitted.append((event.component, event.status))
                if event.component == "env" and event.status == "starting":
                    raise ValueError("starting boom")

    spawn_fn = Mock()
    with pytest.raises(RuntimeError, match=r"\[env\] spawn failed: starting boom"):
        try_spawn_server(daemons, _FailStartingSink(), "env", spawn_fn)

    spawn_fn.assert_not_called()
    assert log == ["prev.stop"]
    assert daemons == {}
    assert emitted == [
        ("env", "starting"),
        ("prev", "pending"),
        ("env", "failed"),
    ]


@pytest.mark.parametrize(
    "ready_exc,expected_type,expected_match",
    [
        (
            ValueError("ready boom"),
            RuntimeError,
            r"\[env\] wait / client connect failed: ready boom",
        ),
        (KeyboardInterrupt("ready ctrl-c"), KeyboardInterrupt, "ready ctrl-c"),
    ],
)
def test_try_wait_server_closes_rpc_and_stops_daemons_when_emit_ready_raises(
    monkeypatch: pytest.MonkeyPatch,
    ready_exc: BaseException,
    expected_type: type[BaseException],
    expected_match: str,
) -> None:
    log: list[str] = []
    daemon = _FakeDaemon(log, "env")
    daemons = {"env": daemon}
    rpc = _FakeClosable(log, "rpc")
    emitted: list[tuple[str, str]] = []

    class _FailReadySink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent):
                emitted.append((event.component, event.status))
                if event.component == "env" and event.status == "ready":
                    raise ready_exc

    monkeypatch.setattr("rpent.robots.runtime.wait_for_ready", Mock())
    with pytest.raises(expected_type, match=expected_match):
        try_wait_server(daemons, _FailReadySink(), "env", rpc, daemon, 5.0)

    assert log == ["rpc.close", "env.stop"]
    assert daemons == {}
    assert emitted == [
        ("env", "ready"),
        ("env", "pending"),
        ("env", "failed"),
    ]


def test_try_spawn_server_stops_daemon_on_base_exception() -> None:
    events = _Events()
    log: list[str] = []
    daemons = {"prev": _FakeDaemon(log, "prev")}
    with pytest.raises(KeyboardInterrupt, match="stop now"):
        try_spawn_server(
            daemons,
            events,
            "env",
            _raise(KeyboardInterrupt("stop now")),
        )
    assert log == ["prev.stop"]
    assert events.events == [
        ("env", "starting"),
        ("prev", "pending"),
        ("env", "failed"),
    ]


def test_try_wait_server_wraps_wait_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _Events()
    log: list[str] = []
    daemon = _FakeDaemon(log, "env")
    daemons = {"env": daemon}
    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=TimeoutError("not ready")),
    )
    with pytest.raises(RuntimeError, match=r"\[env\] wait / client connect failed"):
        try_wait_server(daemons, events, "env", _FakeClosable(log, "rpc"), daemon, 5.0)
    assert log == ["rpc.close", "env.stop"]
    assert events.events == [("env", "pending"), ("env", "failed")]


def test_try_wait_server_closes_rpc_on_post_fn_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _Events()
    log: list[str] = []
    daemon = _FakeDaemon(log, "env")
    daemons = {"env": daemon}
    monkeypatch.setattr("rpent.robots.runtime.wait_for_ready", Mock())
    with pytest.raises(RuntimeError, match=r"\[env\] wait / client connect failed"):
        try_wait_server(
            daemons,
            events,
            "env",
            _FakeClosable(log, "rpc"),
            daemon,
            5.0,
            post_fn=_raise(ValueError("handshake boom")),
        )
    assert log == ["rpc.close", "env.stop"]
    assert events.events == [("env", "pending"), ("env", "failed")]


def test_start_services_attach_failure_after_register_keeps_failed_status() -> None:
    log: list[str] = []
    owned_first = _FakeClosable(log, "owned_first")
    owned_second = _FakeClosable(log, "owned_second")
    emitted: list[tuple[str, str]] = []

    class _FailSecondReadySink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent):
                emitted.append((event.component, event.status))
                if event.component == "second" and event.status == "ready":
                    raise RuntimeError("ready sink boom")

    specs = [
        ServiceSpec(name="first", attach=lambda: {"a": Owned(owned_first)}),
        ServiceSpec(name="second", attach=lambda: {"b": Owned(owned_second)}),
    ]

    with pytest.raises(RuntimeError, match="ready sink boom"):
        start_services(specs, dashboard_events=_FailSecondReadySink())

    assert log == ["owned_second.close", "owned_first.close"]
    assert emitted == [
        ("first", "starting"),
        ("first", "ready"),
        ("second", "starting"),
        ("second", "ready"),
        ("second", "failed"),
        ("first", "pending"),
    ]


def test_metaworld_spawn_stops_daemon_if_make_rpc_client_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    daemon = Mock()
    monkeypatch.setattr(mw_spec, "ProcessDaemon", Mock(return_value=daemon))
    monkeypatch.setattr(mw_spec, "pick_free_port", Mock(return_value=12345))
    monkeypatch.setattr(
        mw_spec, "make_rpc_client", Mock(side_effect=KeyboardInterrupt("abort"))
    )
    with pytest.raises(KeyboardInterrupt, match="abort"):
        open_robot_runtime(
            mw_spec.get_robot_spec(), _metaworld_args(), tmp_path, _Events()
        )
    daemon.start.assert_called_once()
    daemon.stop.assert_called_once()


def test_metaworld_open_runtime_assembles_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = _Events()
    wam_client = Mock()
    daemon = Mock()
    rpc = Mock()
    env_client = Mock()
    env_client.get_runtime_info.return_value = {"task": "reach-v3"}
    _patch_metaworld(
        monkeypatch,
        wam_client=wam_client,
        daemon=daemon,
        rpc=rpc,
        env_client=env_client,
    )

    args = _metaworld_args("--am-endpoint", "http://127.0.0.1:9999")
    with open_robot_runtime(
        mw_spec.get_robot_spec(), args, tmp_path, events
    ) as runtime:
        assert runtime.resources == {
            "wam_client": wam_client,
            "env_client": env_client,
        }
        assert runtime.daemons == (daemon,)
        assert (tmp_path / "environment.json").exists()
    rpc.close.assert_called_once()
    daemon.stop.assert_called_once()
    wam_client.close.assert_called_once()
    assert events.events == [
        ("wam", "starting"),
        ("wam", "ready"),
        ("env", "starting"),
        ("env", "ready"),
        ("env", "pending"),
        ("wam", "pending"),
    ]


def test_metaworld_open_runtime_rolls_back_on_wait_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events = _Events()
    wam_client = Mock()
    wam_client.close.side_effect = RuntimeError("wam close failed")
    daemon = Mock()
    rpc = Mock()
    _patch_metaworld(
        monkeypatch,
        wam_client=wam_client,
        daemon=daemon,
        rpc=rpc,
        wait_side_effect=KeyboardInterrupt("ctrl-c"),
    )

    args = _metaworld_args("--am-endpoint", "http://127.0.0.1:9999")
    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        open_robot_runtime(mw_spec.get_robot_spec(), args, tmp_path, events)
    rpc.close.assert_called_once()
    daemon.stop.assert_called_once()
    wam_client.close.assert_called_once()
    assert events.events == [
        ("wam", "starting"),
        ("wam", "ready"),
        ("env", "starting"),
        ("env", "failed"),
        ("wam", "pending"),
    ]
