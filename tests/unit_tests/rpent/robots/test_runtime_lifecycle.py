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

"""Unit tests for runtime teardown, MetaWorld lifecycle scopes, and toolkit close hardening."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robots.libero.toolkit import LiberoToolkit
from robots.metaworld import adapter as mw_adapter
from robots.metaworld import robot_spec as mw_spec
from robots.robocasa.toolkit import RoboCasaToolkit
from robots.robodojo.toolkit import RoboDojoToolkit
from robots.robotwin.toolkit import RoboTwinToolkit
from robots.yam.toolkit import YamToolkit
from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots.runtime import (
    close_runtime_clients,
    register_runtime_teardown,
    try_spawn_server,
    try_wait_server,
)
from rpent.tools.toolkit import Toolkit
from rpent.utils.lifecycle import LifecycleScope


class _Events:
    enabled = False

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def emit(self, event) -> None:
        self.events.append((event.component, event.status))


class _FakeEnvClient(BaseEnvClient):
    """Subclass of BaseEnvClient that tracks close_transport vs close."""

    def __init__(self, log: list[str], name: str) -> None:
        self._log = log
        self._name = name
        self._client = SimpleNamespace(
            close=lambda: self._log.append(f"{self._name}.close_transport")
        )

    def close(self) -> None:
        self._log.append(f"{self._name}.close")
        raise AssertionError("BaseEnvClient.close() must never be called by teardown")


class _FakeClient:
    def __init__(self, log: list[str], name: str) -> None:
        self._log = log
        self._name = name

    def close(self) -> None:
        self._log.append(f"{self._name}.close")


class _FakeDaemon:
    def __init__(self, log: list[str], name: str) -> None:
        self.name = name
        self._log = log

    def stop(self) -> None:
        self._log.append(f"{self.name}.stop")


def test_register_runtime_teardown_lifo_and_dedupe():
    log: list[str] = []
    d1 = _FakeDaemon(log, "d1")
    d2 = _FakeDaemon(log, "d2")
    env = _FakeEnvClient(log, "env")
    wam = _FakeClient(log, "wam")

    scope = LifecycleScope("runtime")
    register_runtime_teardown(
        scope,
        [d1, d2, d1],
        {
            "env_client": env,
            "env_alias": env,
            "wam_client": wam,
            "wam_alias": wam,
            "ignored": None,
            "non_closable": object(),
        },
    )

    assert scope.close() == []
    assert log == [
        "wam.close",
        "env.close_transport",
        "d2.stop",
        "d1.stop",
    ]


def test_close_runtime_clients_uses_close_transport_and_dedupes():
    log: list[str] = []
    env = _FakeEnvClient(log, "env")
    wam = _FakeClient(log, "wam")

    errors = close_runtime_clients(
        {
            "env_client": env,
            "env_alias": env,
            "wam_client": wam,
            "wam_alias": wam,
            "none_val": None,
        }
    )

    assert errors == []
    assert log == ["wam.close", "env.close_transport"]


def test_try_spawn_server_keyboard_interrupt_cleans_up_and_reraises():
    events = _Events()
    log: list[str] = []
    prev_daemon = _FakeDaemon(log, "prev")
    daemons = {"prev": prev_daemon}

    def spawn_interrupt():
        raise KeyboardInterrupt("stop now")

    with pytest.raises(KeyboardInterrupt, match="stop now"):
        try_spawn_server(daemons, events, "env", spawn_interrupt)

    assert log == ["prev.stop"]
    assert events.events == [
        ("env", "starting"),
        ("prev", "pending"),
        ("env", "failed"),
    ]


def test_try_wait_server_keyboard_interrupt_cleans_up_and_reraises(monkeypatch):
    events = _Events()
    log: list[str] = []
    daemon = _FakeDaemon(log, "env")
    rpc = _FakeClient(log, "rpc")
    daemons = {"env": daemon}

    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=KeyboardInterrupt("ctrl-c")),
    )

    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        try_wait_server(daemons, events, "env", rpc, daemon, 5.0)

    assert log == ["env.stop"]
    assert daemons == {}
    assert events.events == [
        ("env", "pending"),
        ("env", "failed"),
    ]


def test_try_wait_server_exception_wraps_runtime_error(monkeypatch):
    events = _Events()
    log: list[str] = []
    daemon = _FakeDaemon(log, "env")
    rpc = _FakeClient(log, "rpc")
    daemons = {"env": daemon}

    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=TimeoutError("not ready")),
    )

    with pytest.raises(RuntimeError, match=r"\[env\] wait / client connect failed"):
        try_wait_server(daemons, events, "env", rpc, daemon, 5.0)

    assert log == ["env.stop"]
    assert daemons == {}
    assert events.events == [("env", "pending"), ("env", "failed")]


def _metaworld_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mw_spec._add_cli_args(parser)
    return parser.parse_args(list(argv))


def test_metaworld_spawn_stops_daemon_if_make_rpc_client_fails(monkeypatch, tmp_path):
    daemon = Mock()
    monkeypatch.setattr(mw_spec, "ProcessDaemon", Mock(return_value=daemon))
    monkeypatch.setattr(mw_spec, "pick_free_port", Mock(return_value=12345))
    monkeypatch.setattr(
        mw_spec, "make_rpc_client", Mock(side_effect=KeyboardInterrupt("abort"))
    )

    with pytest.raises(KeyboardInterrupt, match="abort"):
        mw_spec._spawn(_metaworld_args(), tmp_path)

    daemon.start.assert_called_once()
    daemon.stop.assert_called_once()


@pytest.mark.parametrize(
    "exc_factory",
    [lambda: KeyboardInterrupt("interrupt"), lambda: RuntimeError("wait boom")],
)
def test_metaworld_init_runtime_rollback_on_wait_failure(
    monkeypatch, tmp_path, exc_factory
):
    events = _Events()
    wam_client = Mock()
    daemon = Mock()
    rpc = Mock()

    monkeypatch.setattr(mw_spec, "_connect_wam", Mock(return_value=wam_client))
    monkeypatch.setattr(mw_spec, "_spawn", Mock(return_value=(daemon, rpc)))
    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=exc_factory()),
    )

    args = _metaworld_args("--am-endpoint", "http://127.0.0.1:9999")
    exc = exc_factory()
    expected_type = (
        KeyboardInterrupt if isinstance(exc, KeyboardInterrupt) else RuntimeError
    )

    with pytest.raises(expected_type):
        mw_spec._init_runtime(args, tmp_path, events)

    rpc.close.assert_called()
    daemon.stop.assert_called_once()
    wam_client.close.assert_called_once()
    # env's final status must remain "failed", not overwritten by "pending"
    assert events.events[-2:] == [("env", "failed"), ("wam", "pending")]


def test_metaworld_init_runtime_rollback_between_spawn_and_wait_and_isolates_wam_close(
    monkeypatch, tmp_path
):
    events = _Events()
    wam_client = Mock()
    wam_client.close.side_effect = RuntimeError("wam close failed")
    daemon = Mock()
    rpc = Mock()

    monkeypatch.setattr(mw_spec, "_connect_wam", Mock(return_value=wam_client))
    monkeypatch.setattr(mw_spec, "_spawn", Mock(return_value=(daemon, rpc)))
    monkeypatch.setattr(
        mw_spec, "try_wait_server", Mock(side_effect=KeyboardInterrupt("between"))
    )

    args = _metaworld_args("--am-endpoint", "http://127.0.0.1:9999")
    with pytest.raises(KeyboardInterrupt, match="between"):
        mw_spec._init_runtime(args, tmp_path, events)

    rpc.close.assert_called_once()
    daemon.stop.assert_called_once()
    wam_client.close.assert_called_once()
    assert events.events == [("env", "starting"), ("wam", "pending")]


def test_metaworld_build_toolkit_rollback_closes_mounted_and_failed_providers(
    monkeypatch, tmp_path
):
    closed: list[str] = []

    class _RecordingProvider:
        def __init__(self, name: str) -> None:
            self.name = name

        def tools(self):
            return ()

        def capture(self, **kwargs):
            return None

        def solved(self) -> bool:
            return False

        def close(self) -> None:
            closed.append(self.name)

    def _obs_factory(*args, **kwargs):
        return _RecordingProvider("obs")

    def _motion_factory(*args, **kwargs):
        return _RecordingProvider("motion")

    def _perception_factory(*args, **kwargs):
        return _RecordingProvider("perception")

    def _wam_factory(*args, **kwargs):
        return _RecordingProvider("wam")

    monkeypatch.setattr(mw_adapter, "ObservationToolProvider", _obs_factory)
    monkeypatch.setattr(mw_adapter, "MotionToolProvider", _motion_factory)
    monkeypatch.setattr(mw_adapter, "PerceptionToolProvider", _perception_factory)
    monkeypatch.setattr(mw_adapter, "MetaWorldWamProvider", _wam_factory)

    orig_mount = Toolkit.mount

    def _failing_mount(self, provider, *args, **kwargs):
        if provider.name == "wam":
            raise KeyboardInterrupt("mount failed")
        return orig_mount(self, provider, *args, **kwargs)

    monkeypatch.setattr(Toolkit, "mount", _failing_mount)

    env = SimpleNamespace(last_obs={"gripper_opening": 1.0})
    with pytest.raises(KeyboardInterrupt, match="mount failed"):
        mw_adapter.build_metaworld_toolkit(
            runtime_kwargs={"env_client": env, "wam_client": Mock()},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path,
        )

    assert closed == ["wam", "perception", "motion", "obs"]


def test_metaworld_build_toolkit_rollback_on_capture_initial_state_error(
    monkeypatch, tmp_path
):
    closed: list[str] = []

    class _RecordingProvider:
        def __init__(self, name: str) -> None:
            self.name = name

        def tools(self):
            return ()

        def capture(self, **kwargs):
            return None

        def solved(self) -> bool:
            return False

        def close(self) -> None:
            closed.append(self.name)

    monkeypatch.setattr(
        mw_adapter,
        "ObservationToolProvider",
        lambda *a, **kw: _RecordingProvider("obs"),
    )
    monkeypatch.setattr(
        mw_adapter, "MotionToolProvider", lambda *a, **kw: _RecordingProvider("motion")
    )
    monkeypatch.setattr(
        mw_adapter,
        "PerceptionToolProvider",
        lambda *a, **kw: _RecordingProvider("perception"),
    )
    monkeypatch.setattr(
        Toolkit,
        "capture_initial_state",
        Mock(side_effect=RuntimeError("capture boom")),
    )

    env = SimpleNamespace(last_obs={"gripper_opening": 1.0})
    with pytest.raises(RuntimeError, match="capture boom"):
        mw_adapter.build_metaworld_toolkit(
            runtime_kwargs={"env_client": env},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path,
        )

    assert closed == ["perception", "motion", "obs"]


def test_metaworld_build_toolkit_closes_observation_if_bind_cancel_fails(
    monkeypatch, tmp_path
):
    closed: list[str] = []

    class _RecordingObsProvider:
        name = "obs"

        def tools(self):
            return ()

        def capture(self, **kwargs):
            return None

        def solved(self) -> bool:
            return False

        def close(self) -> None:
            closed.append(self.name)

    monkeypatch.setattr(
        mw_adapter, "ObservationToolProvider", lambda *a, **kw: _RecordingObsProvider()
    )
    monkeypatch.setattr(
        mw_adapter.MetaWorldAdapter,
        "bind_cancel",
        Mock(side_effect=RuntimeError("bind boom")),
    )

    env = SimpleNamespace(last_obs={"gripper_opening": 1.0})
    with pytest.raises(RuntimeError, match="bind boom"):
        mw_adapter.build_metaworld_toolkit(
            runtime_kwargs={"env_client": env},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path,
        )

    assert closed == ["obs"]


@pytest.mark.parametrize("cls", [LiberoToolkit, RoboCasaToolkit, RoboTwinToolkit])
def test_video_toolkits_close_handles_missing_video_and_super_error(cls, monkeypatch):
    # Partial init: no _video attribute at all
    partial = object.__new__(cls)
    monkeypatch.setattr(Toolkit, "close", Mock())
    partial.close()

    # super().close() raises -> video.save_episode_video() still runs
    tk = object.__new__(cls)
    video = Mock()
    tk._video = video
    monkeypatch.setattr(Toolkit, "close", Mock(side_effect=RuntimeError("drain fail")))
    with pytest.raises(RuntimeError, match="drain fail"):
        tk.close()
    video.save_episode_video.assert_called_once()


def test_yam_toolkit_close_hardening(monkeypatch):
    # Partial init: no _primitives attribute
    partial = object.__new__(YamToolkit)
    monkeypatch.setattr(Toolkit, "close", Mock())
    partial.close()

    # super().close() succeeds, request_stop() raises -> video saved & RuntimeError raised
    tk = object.__new__(YamToolkit)
    tk._primitives = SimpleNamespace(
        env=SimpleNamespace(request_stop=Mock(side_effect=OSError("bus down"))),
        stop_recording=Mock(return_value=[]),
    )
    monkeypatch.setattr(Toolkit, "close", Mock())
    with pytest.raises(RuntimeError, match="Could not deliver YAM stop request"):
        tk.close()
    tk._primitives.env.request_stop.assert_called_once()
    tk._primitives.stop_recording.assert_called_once()

    # super().close() raises AND request_stop() raises -> original error NOT masked
    tk2 = object.__new__(YamToolkit)
    tk2._primitives = SimpleNamespace(
        env=SimpleNamespace(request_stop=Mock(side_effect=OSError("bus down"))),
        stop_recording=Mock(return_value=[]),
    )
    monkeypatch.setattr(
        Toolkit, "close", Mock(side_effect=RuntimeError("super close failed"))
    )
    with pytest.raises(RuntimeError, match="super close failed"):
        tk2.close()
    tk2._primitives.env.request_stop.assert_called_once()
    tk2._primitives.stop_recording.assert_called_once()


@pytest.mark.parametrize("cls", [LiberoToolkit, RoboCasaToolkit, RoboTwinToolkit])
def test_video_toolkits_close_does_not_mask_drain_error_on_video_error(
    cls, monkeypatch
):
    tk = object.__new__(cls)
    video = Mock()
    video.save_episode_video.side_effect = OSError("disk full")
    tk._video = video
    monkeypatch.setattr(Toolkit, "close", Mock(side_effect=RuntimeError("drain boom")))
    with pytest.raises(RuntimeError, match="drain boom"):
        tk.close()
    video.save_episode_video.assert_called_once()


def test_yam_toolkit_close_does_not_mask_drain_or_stop_error_on_video_error(
    monkeypatch,
):
    tk = object.__new__(YamToolkit)
    tk._primitives = SimpleNamespace(
        env=SimpleNamespace(request_stop=Mock()),
        stop_recording=Mock(side_effect=OSError("disk full")),
    )
    monkeypatch.setattr(Toolkit, "close", Mock(side_effect=RuntimeError("drain boom")))
    with pytest.raises(RuntimeError, match="drain boom"):
        tk.close()
    tk._primitives.env.request_stop.assert_called_once()
    tk._primitives.stop_recording.assert_called_once()

    tk2 = object.__new__(YamToolkit)
    tk2._primitives = SimpleNamespace(
        env=SimpleNamespace(request_stop=Mock(side_effect=OSError("bus down"))),
        stop_recording=Mock(side_effect=OSError("disk full")),
    )
    monkeypatch.setattr(Toolkit, "close", Mock())
    with pytest.raises(RuntimeError, match="Could not deliver YAM stop request"):
        tk2.close()
    tk2._primitives.env.request_stop.assert_called_once()
    tk2._primitives.stop_recording.assert_called_once()


def test_robodojo_toolkit_init_closes_primitives_on_keyboard_interrupt(
    monkeypatch, tmp_path
):
    primitives = Mock()

    def _fake_init_primitives(self, *, primitives_kwargs):
        self._primitives = primitives

    monkeypatch.setattr(RoboDojoToolkit, "init_primitives", _fake_init_primitives)
    monkeypatch.setattr(
        RoboDojoToolkit,
        "_register_robodojo_tools",
        Mock(side_effect=KeyboardInterrupt("startup abort")),
    )

    with pytest.raises(KeyboardInterrupt, match="startup abort"):
        RoboDojoToolkit(
            primitives_kwargs={"env": Mock()},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path,
        )

    primitives.close.assert_called_once()
