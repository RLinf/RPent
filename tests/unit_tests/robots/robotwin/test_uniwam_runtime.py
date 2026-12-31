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


"""UniWAM selection and worker ownership through the shared AM runtime."""

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from components.models.uniwam.adapter import ADAPTERS
from components.sim.robotwin.wam_client import RoboTwinWAMClient
from robots.robotwin import robot_spec
from rpent.components.models import backends as am_runtime
from rpent.dashboard.events import NullDashboardEventSink


def arguments(*extra):
    parser = ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    return parser.parse_args(
        ["--task-name", "beat_block_hammer", "--seed", "7", *extra]
    )


def test_backend_default_and_checkpoint_environment_are_separate(monkeypatch):
    monkeypatch.setenv("LINGBOT_MODEL_PATH", "/lingbot")
    args = arguments()
    assert args.am_backend == "lingbot"
    assert am_runtime.select_am(args, "robotwin").checkpoint == "/lingbot"
    with pytest.raises(ValueError, match="am-checkpoint"):
        am_runtime.select_am(arguments("--am-backend", "uniwam"), "robotwin")


def test_uniwam_external_endpoint_needs_no_local_model_paths(monkeypatch, tmp_path):
    meta = ADAPTERS["robotwin"](checkpoint="external")
    rpc = SimpleNamespace(call=lambda *a, **kw: meta, close=lambda: None)
    monkeypatch.setattr(am_runtime, "make_rpc_client", lambda *a, **kw: rpc)
    monkeypatch.setattr(
        robot_spec, "try_wait_server", lambda *args, post_fn, **kw: post_fn()
    )
    owned, runtime = robot_spec._init_runtime(
        arguments("--vla-backend", "uniwam", "--vla-endpoint", "http://localhost:1234"),
        tmp_path,
        NullDashboardEventSink(),
        {"wam"},
    )
    assert owned == []
    assert isinstance(runtime["model"], RoboTwinWAMClient)
    assert runtime["policy_backend"] == "uniwam"
    assert runtime["policy_kind"] == "wam"


def test_failed_uniwam_start_cleans_up_owned_environment(monkeypatch, tmp_path):
    stopped = []
    env = SimpleNamespace(stop=lambda: stopped.append("env"))
    monkeypatch.setattr(robot_spec, "_spawn_env_server", lambda *a: (env, object()))

    def fail(*args):
        raise RuntimeError("worker start failed")

    monkeypatch.setattr(robot_spec, "start_wam_service", fail)
    with pytest.raises(RuntimeError, match="worker start failed"):
        robot_spec._init_runtime(
            arguments(
                "--am-backend", "uniwam", "--am-endpoint", "http://localhost:1234"
            ),
            tmp_path,
            NullDashboardEventSink(),
            None,
        )
    assert stopped == ["env"]


@pytest.mark.parametrize("explore", [False, True])
def test_uniwam_preserves_exploration_and_memory(explore):
    args = arguments("--am-backend", "uniwam", "--am-endpoint", "http://localhost:1234")
    args.explore = explore
    args.output_dir = None
    args.memory_dir = None
    args.memory_profile = "local" if explore else "hf"
    config = robot_spec._parse_config(args)
    assert config.prompt_vars["policy_backend"] == "uniwam"
    assert config.prompt_vars["mode"] == ("explore" if explore else "eval")
    assert config.prompt_vars["memory_profile"] == args.memory_profile


def test_vla_wait_keyboard_interrupt_stops_daemons_and_closes_env_rpc(
    monkeypatch, tmp_path
):
    events: list[str] = []
    env_daemon = SimpleNamespace(stop=lambda: events.append("stop:env"))
    vla_daemon = SimpleNamespace(stop=lambda: events.append("stop:vla"))
    env_rpc = SimpleNamespace(close=lambda: events.append("close:env_rpc"))
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda *a: (env_daemon, env_rpc)
    )
    monkeypatch.setattr(
        robot_spec, "_spawn_vla_server", lambda *a: (vla_daemon, ("127.0.0.1", 9999))
    )
    monkeypatch.setattr(
        robot_spec,
        "try_wait_server",
        lambda daemons, dash, comp, rpc, daemon, timeout, post_fn, **kw: post_fn(),
    )
    monkeypatch.setattr(
        robot_spec, "_build_env_runtime_kwargs", lambda args, rpc: {"env": "ok"}
    )

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("SIGINT during vla wait")

    monkeypatch.setattr(robot_spec, "_wait_for_tcp", interrupt)
    with pytest.raises(KeyboardInterrupt, match="SIGINT during vla wait"):
        robot_spec._init_runtime(
            arguments("--am-backend", "lingbot"),
            tmp_path,
            NullDashboardEventSink(),
            {"env", "vla"},
        )
    assert "stop:vla" in events
    assert "stop:env" in events
    assert "close:env_rpc" in events
    assert events.index("stop:vla") < events.index("stop:env")


@pytest.mark.parametrize("status", ["starting", "ready"])
@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, RuntimeError])
def test_vla_emit_failure_stops_daemons_and_closes_env_rpc(
    monkeypatch, tmp_path, status, exc_cls
):
    events: list[str] = []
    env_daemon = SimpleNamespace(stop=lambda: events.append("stop:env"))
    vla_daemon = SimpleNamespace(stop=lambda: events.append("stop:vla"))
    env_rpc = SimpleNamespace(close=lambda: events.append("close:env_rpc"))
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda *a: (env_daemon, env_rpc)
    )
    monkeypatch.setattr(
        robot_spec, "_spawn_vla_server", lambda *a: (vla_daemon, ("127.0.0.1", 9999))
    )
    monkeypatch.setattr(
        robot_spec,
        "try_wait_server",
        lambda daemons, dash, comp, rpc, daemon, timeout, post_fn, **kw: post_fn(),
    )
    monkeypatch.setattr(
        robot_spec, "_build_env_runtime_kwargs", lambda args, rpc: {"env": "ok"}
    )
    monkeypatch.setattr(robot_spec, "_wait_for_tcp", lambda *a, **kw: None)
    monkeypatch.setattr(
        robot_spec, "_build_vla_runtime_kwargs", lambda endpoint: {"model": "ok"}
    )

    class FailingSink:
        def emit(self, event):
            if event.component == "vla" and event.status == status:
                raise exc_cls(f"emit {status} failed")

    with pytest.raises(exc_cls, match=f"emit {status} failed"):
        robot_spec._init_runtime(
            arguments("--am-backend", "lingbot"),
            tmp_path,
            FailingSink(),
            {"env", "vla"},
        )
    assert "close:env_rpc" in events
    assert "stop:env" in events
    if status == "ready":
        assert "stop:vla" in events
        assert events.index("stop:vla") < events.index("stop:env")


@pytest.mark.parametrize("exc_cls", [RuntimeError, KeyboardInterrupt])
def test_vla_client_closed_on_ready_emit_failure(monkeypatch, tmp_path, exc_cls):
    events: list[str] = []
    vla_daemon = SimpleNamespace(stop=lambda: events.append("stop:vla"))
    vla_client = SimpleNamespace(close=lambda: events.append("close:vla"))
    monkeypatch.setattr(
        robot_spec, "_spawn_vla_server", lambda *a: (vla_daemon, ("127.0.0.1", 9999))
    )
    monkeypatch.setattr(robot_spec, "_wait_for_tcp", lambda *a, **kw: None)
    monkeypatch.setattr(
        robot_spec, "_build_vla_runtime_kwargs", lambda endpoint: {"model": vla_client}
    )

    class FailingSink:
        def emit(self, event):
            if event.component == "vla" and event.status == "ready":
                raise exc_cls("ready emit boom")

    with pytest.raises(exc_cls, match="ready emit boom"):
        robot_spec._init_runtime(
            arguments("--am-backend", "lingbot"),
            tmp_path,
            FailingSink(),
            {"vla"},
        )
    assert "close:vla" in events
    assert "stop:vla" in events
    assert events.index("close:vla") < events.index("stop:vla")


def test_build_vla_runtime_kwargs_closes_model_on_contract_failure(monkeypatch):
    from components.models.lingbot import client as lingbot_client

    closed: list[str] = []

    class FakeLingBotClient:
        def __init__(self, *, host, port):
            self.host, self.port = host, port

        def validate_contract(self, contract):
            raise ValueError("bad contract")

        def close(self):
            closed.append("model")

    monkeypatch.setattr(lingbot_client, "LingBotVLAClient", FakeLingBotClient)
    with pytest.raises(ValueError, match="bad contract"):
        robot_spec._build_vla_runtime_kwargs(("127.0.0.1", 1234))
    assert closed == ["model"]
