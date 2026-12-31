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

"""Unit tests for slim ``RobotRuntime``, ``startup_guard``, and spawn/wait helpers."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock

import pytest

from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import DashboardEvent, RuntimeStatusEvent
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec
from rpent.robots.runtime import (
    RobotRuntime,
    close_runtime_clients,
    open_robot_runtime,
    startup_guard,
    try_spawn_server,
    try_wait_server,
)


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
    def __init__(
        self, log: list[str], name: str, *, exc: BaseException | None = None
    ) -> None:
        self._log = log
        self.name = name
        self._exc = exc

    def close(self) -> None:
        self._log.append(f"{self.name}.close")
        if self._exc is not None:
            raise self._exc


class _FakeDaemon:
    def __init__(
        self, log: list[str], name: str, *, exc: BaseException | None = None
    ) -> None:
        self.name = name
        self._log = log
        self._exc = exc

    def stop(self) -> None:
        self._log.append(f"{self.name}.stop")
        if self._exc is not None:
            raise self._exc


def _raise(exc: BaseException) -> Callable[[], NoReturn]:
    def _call() -> NoReturn:
        raise exc

    return _call


def test_robot_runtime_close_order_dedupe_idempotency_and_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    d1 = _FakeDaemon(log, "d1")
    d2 = _FakeDaemon(log, "d2", exc=RuntimeError("d2 stop boom"))
    env = _FakeEnvClient(log, "env")
    wam = _FakeClosable(log, "wam", exc=RuntimeError("wam close boom"))

    runtime = RobotRuntime(
        [d1, d2, d1],
        {"env_client": env, "env_alias": env, "wam_client": wam, "none": None},
    )
    assert runtime.daemons == [d1, d2]

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        runtime.close()
        runtime.close()

    assert log == ["wam.close", "env.close_transport", "d2.stop", "d1.stop"]
    assert len(runtime.cleanup_errors) == 2
    assert "wam_client" in runtime.cleanup_errors[0]
    assert "d2" in runtime.cleanup_errors[1]
    assert "Failed to close runtime client wam_client" in caplog.text
    assert "Failed to stop daemon d2" in caplog.text


def test_robot_runtime_exit_preserves_body_exception() -> None:
    log: list[str] = []
    runtime = RobotRuntime(
        [_FakeDaemon(log, "d1")],
        {"bad": _FakeClosable(log, "bad", exc=RuntimeError("bad close boom"))},
    )
    with pytest.raises(KeyError, match="body boom"):
        with runtime:
            raise KeyError("body boom")

    assert log == ["bad.close", "d1.stop"]
    assert len(runtime.cleanup_errors) == 1


def test_open_robot_runtime_wraps_init_runtime(tmp_path: Path) -> None:
    init_runtime = Mock(return_value=([], {"k": "v"}))
    spec = RobotSpec(
        name="dummy",
        prompts=PromptBundle(system=lambda **_: "s", user=lambda **_: "u"),
        add_cli_args=lambda parser, use_dashboard=False: None,
        parse_config=Mock(),
        init_runtime=init_runtime,
    )
    events = _Events()
    args = argparse.Namespace()
    components = {"env"}

    with open_robot_runtime(spec, args, tmp_path, events, components) as runtime:
        assert isinstance(runtime, RobotRuntime)
        assert runtime.resources == {"k": "v"}
    init_runtime.assert_called_once_with(args, tmp_path, events, components)


def test_close_runtime_clients_uses_close_transport_dedupes_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    env = _FakeEnvClient(log, "env")
    wam = _FakeClosable(log, "wam")
    bad = _FakeClosable(log, "bad", exc=RuntimeError("bad close boom"))
    errors: list[str] = []

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        returned = close_runtime_clients(
            {
                "env_client": env,
                "env_alias": env,
                "wam_client": wam,
                "bad": bad,
                "none": None,
                "plain": 123,
            },
            errors,
        )

    assert returned is errors
    assert log == ["bad.close", "wam.close", "env.close_transport"]
    assert len(errors) == 1
    assert "bad: RuntimeError: bad close boom" in errors[0]
    assert "Failed to close runtime client bad" in caplog.text


def test_startup_guard_cleans_up_only_on_error() -> None:
    log: list[str] = []
    events = _Events()
    daemons = {"d1": _FakeDaemon(log, "d1")}
    with startup_guard(daemons, events) as clients:
        clients.append(_FakeClosable(log, "c1"))
    assert log == []
    assert "d1" in daemons

    with pytest.raises(KeyboardInterrupt, match="abort"):
        with startup_guard(daemons, events) as clients:
            clients.append(_FakeEnvClient(log, "env"))
            clients.append(_FakeClosable(log, "c2", exc=RuntimeError("c2 close boom")))
            raise KeyboardInterrupt("abort")

    assert log == ["c2.close", "env.close_transport", "d1.stop"]
    assert daemons == {}
    assert events.events == [("d1", "pending")]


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
    assert emitted == [("env", "starting"), ("prev", "pending"), ("env", "failed")]


def test_try_spawn_server_registers_client_and_suppresses_emit_failed_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    daemons: dict[str, object] = {}
    clients: list[object] = []
    rpc = _FakeClosable(log, "rpc")
    daemon = _FakeDaemon(log, "env")

    class _FailOnSecondFailedSink:
        enabled = False

        def emit(self, event: DashboardEvent) -> None:
            if isinstance(event, RuntimeStatusEvent) and event.status == "failed":
                raise RuntimeError("emit failed boom")

    events = _FailOnSecondFailedSink()
    spawned_daemon, spawned_rpc = try_spawn_server(
        daemons,  # type: ignore[arg-type]
        events,
        "env",
        lambda: (daemon, rpc),  # type: ignore[arg-type,return-value]
        clients=clients,
    )
    assert (spawned_daemon, spawned_rpc) == (daemon, rpc)
    assert clients == [rpc]

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(KeyboardInterrupt, match="stop now"):
            try_spawn_server(
                daemons,  # type: ignore[arg-type]
                events,
                "vla",
                _raise(KeyboardInterrupt("stop now")),
                clients=clients,
            )

    assert log == ["env.stop"]
    assert "Failed to emit 'failed' status for vla during rollback" in caplog.text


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
    assert emitted == [("env", "ready"), ("env", "pending"), ("env", "failed")]


def test_try_wait_server_with_startup_guard_avoids_double_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    events = _Events()
    d_env = _FakeDaemon(log, "env")
    rpc_env = _FakeClosable(log, "rpc_env")
    d_vla = _FakeDaemon(log, "vla")
    rpc_vla = _FakeClosable(log, "rpc_vla")
    daemons: dict[str, object] = {}

    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=TimeoutError("not ready")),
    )

    with pytest.raises(RuntimeError, match=r"\[env\] wait / client connect failed"):
        with startup_guard(daemons, events) as clients:  # type: ignore[arg-type]
            try_spawn_server(
                daemons,  # type: ignore[arg-type]
                events,
                "env",
                lambda: (d_env, rpc_env),  # type: ignore[arg-type,return-value]
                clients=clients,
            )
            try_spawn_server(
                daemons,  # type: ignore[arg-type]
                events,
                "vla",
                lambda: (d_vla, rpc_vla),  # type: ignore[arg-type,return-value]
                clients=clients,
            )
            try_wait_server(
                daemons,  # type: ignore[arg-type]
                events,
                "env",
                rpc_env,  # type: ignore[arg-type]
                d_env,  # type: ignore[arg-type]
                5.0,
                clients=clients,
            )

    # rpc_env closed once by try_wait_server and removed from clients;
    # rpc_vla closed once by startup_guard.
    assert log.count("rpc_env.close") == 1
    assert log.count("rpc_vla.close") == 1
    assert log.count("env.stop") == 1
    assert log.count("vla.stop") == 1
    assert events.events[-1] == ("env", "failed")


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


def test_robot_runtime_close_drains_all_clients_and_daemons_on_keyboard_interrupt() -> (
    None
):
    log: list[str] = []
    runtime = RobotRuntime(
        [
            _FakeDaemon(log, "d1"),
            _FakeDaemon(log, "d2", exc=KeyboardInterrupt("daemon ctrl-c")),
        ],
        {
            "env_client": _FakeEnvClient(log, "env"),
            "wam_client": _FakeClosable(
                log, "wam", exc=KeyboardInterrupt("client ctrl-c")
            ),
        },
    )

    with pytest.raises(KeyboardInterrupt, match="client ctrl-c"):
        runtime.close()

    assert log == ["wam.close", "env.close_transport", "d2.stop", "d1.stop"]
    assert runtime.cleanup_errors == []
    runtime.close()
    assert log == ["wam.close", "env.close_transport", "d2.stop", "d1.stop"]


def test_robot_runtime_daemon_keyboard_interrupt_stops_remaining_daemons() -> None:
    log: list[str] = []
    runtime = RobotRuntime(
        [
            _FakeDaemon(log, "d1"),
            _FakeDaemon(log, "d2", exc=KeyboardInterrupt("d2 ctrl-c")),
        ],
        {"env_client": _FakeEnvClient(log, "env")},
    )

    with pytest.raises(KeyboardInterrupt, match="d2 ctrl-c"):
        runtime.close()

    assert log == ["env.close_transport", "d2.stop", "d1.stop"]
    assert runtime.cleanup_errors == []
