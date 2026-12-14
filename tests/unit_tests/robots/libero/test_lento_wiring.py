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

"""Offline wiring tests for LIBERO --code-api {default,xr3} and --pointing-mode."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from components.sim.libero.env_server import LiberoEnvFacade
from robots.libero import robot_spec
from robots.libero import toolkit as libero_toolkit
from robots.libero.env_client import LiberoEnvClient
from robots.libero.lento.motion import DynamicMotionConfig
from robots.libero.lento.surface import LentoLiberoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots.runtime import select_runtime_components
from rpent.utils import templates
from tests.unit_tests.robots.libero.test_lento_surface import (
    EXPECTED_LENTO_TOOLS,
    FakeLiberoEnv,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--planner", default="api")
    parser.add_argument("--policy-mode", default="code")
    parser.add_argument("--no-am", action="store_true")
    parser.add_argument("--explore", action="store_true")
    robot_spec.get_robot_spec().add_cli_args(parser, False)
    return parser


@pytest.mark.parametrize(
    ("suite", "expected_type", "extra_flags"),
    [
        ("libero_object", "standard", []),
        ("libero_object", "standard", ["--no-am"]),
        ("libero_10_task", "pro", []),
        ("libero_10_task", "pro", ["--no-am"]),
    ],
)
def test_lento_code_api_supports_standard_and_pro_without_am_or_sam3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suite: str,
    expected_type: str,
    extra_flags: list[str],
):
    parser = _build_parser()
    spec = robot_spec.get_robot_spec()
    args = parser.parse_args(
        [
            "--suite",
            suite,
            "--task",
            "0",
            "--code-api",
            "lento",
            "--fast-perception-endpoint",
            "http://127.0.0.1:28325",
            *extra_flags,
        ]
    )
    config = spec.parse_config(args)
    assert args.libero_type == expected_type
    assert config.prompt_vars["code_api"] == "lento"
    assert config.prompt_vars["pointing_mode"] == "pixel"
    assert config.prompt_vars["semantic_map_enabled"] is True
    assert config.task_desc["policy_kind"] is None
    assert config.use_memory is False

    components = {
        c["name"]
        for c in select_runtime_components(
            args, spec.resolve_dashboard(args)["runtime_components"]
        )
    }
    assert components == {"env", "semantic_map"}

    started: list[str] = []
    monkeypatch.setattr(
        robot_spec,
        "try_spawn_server",
        lambda daemons, events, component, starter: (
            started.append(component) or starter()
        ),
    )
    monkeypatch.setattr(
        robot_spec,
        "try_wait_server",
        lambda daemons, events, component, rpc, daemon, timeout_s, *, post_fn=None: (
            post_fn() if post_fn is not None and component == "semantic_map" else {}
        ),
    )
    _, rt = spec.init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert started == ["env", "semantic_map"]
    assert "semantic_map_frontend" in rt


def test_lento_molmo_pointing_mode_and_fast_perception_wiring(tmp_path):
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    parser = _build_parser()
    spec = robot_spec.get_robot_spec()

    # --map (default) requires --fast-perception-endpoint.
    args_missing_fp = parser.parse_args(
        [
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--pointing-mode",
            "molmo",
        ]
    )
    with pytest.raises(ValueError, match="--fast-perception-endpoint"):
        spec.parse_config(args_missing_fp)

    # --pointing-mode molmo with --no-map allows local Molmo spawn (no --molmo-endpoint).
    args_local_molmo = parser.parse_args(
        [
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--pointing-mode",
            "molmo",
            "--no-map",
        ]
    )
    cfg_local_molmo = spec.parse_config(args_local_molmo)
    assert cfg_local_molmo.prompt_vars["pointing_mode"] == "molmo"
    assert {
        c["name"]
        for c in select_runtime_components(
            args_local_molmo,
            spec.resolve_dashboard(args_local_molmo)["runtime_components"],
        )
    } == {"env", "molmo"}

    args_ok = parser.parse_args(
        [
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--pointing-mode",
            "molmo",
            "--molmo-endpoint",
            "http://127.0.0.1:28320",
            "--fast-perception-endpoint",
            "http://127.0.0.1:28325",
        ]
    )
    config = spec.parse_config(args_ok)
    assert config.prompt_vars["pointing_mode"] == "molmo"
    assert config.prompt_vars["semantic_map_enabled"] is True
    components = {
        c["name"]
        for c in select_runtime_components(
            args_ok, spec.resolve_dashboard(args_ok)["runtime_components"]
        )
    }
    assert components == {"env", "molmo", "semantic_map"}

    # --no-map disables semantic_map component and prompt flag cleanly.
    args_no_map = parser.parse_args(
        [
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--pointing-mode",
            "molmo",
            "--molmo-endpoint",
            "http://127.0.0.1:28320",
            "--no-map",
        ]
    )
    cfg_no_map = spec.parse_config(args_no_map)
    assert cfg_no_map.prompt_vars["semantic_map_enabled"] is False
    components_no_map = {
        c["name"]
        for c in select_runtime_components(
            args_no_map, spec.resolve_dashboard(args_no_map)["runtime_components"]
        )
    }
    assert components_no_map == {"env", "molmo"}

    # --fast-perception-endpoint cannot be combined with --no-map or default code-api.
    args_bad = parser.parse_args(
        [
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--no-map",
            "--fast-perception-endpoint",
            "http://127.0.0.1:28325",
        ]
    )
    with pytest.raises(ValueError, match="--no-map"):
        spec.parse_config(args_bad)

    args_bad_default = parser.parse_args(
        [
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--no-am",
            "--fast-perception-endpoint",
            "http://127.0.0.1:28325",
        ]
    )
    with pytest.raises(ValueError, match="--code-api lento"):
        spec.parse_config(args_bad_default)

    # _molmo_clients wires MolmoClient with point_mode="surface" for Lento Molmo mode.
    clients = robot_spec._molmo_clients(
        args_ok, HttpRpcClient("http://127.0.0.1:28320")
    )
    assert set(clients) == {"molmo_client"}
    assert clients["molmo_client"]._point_mode == "surface"


def test_lento_dynamic_opt_cli_flags_wire_to_toolkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    parser = _build_parser()
    spec = robot_spec.get_robot_spec()
    args = parser.parse_args(
        [
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--no-map",
            "--dynamic-opt",
        ]
    )
    config = spec.parse_config(args)
    assert config.prompt_vars["compact_grasp_prompt"] is True
    assert config.task_desc["dynamic_motion"] == {
        "coarse_step_clip": pytest.approx(0.045),
        "dynamic_feedforward": True,
        "compact_grasp_prompt": True,
    }
    tk = robot_spec.get_toolkit(
        runtime_kwargs={"env": FakeLiberoEnv(image_size=16)},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        state_output_dir=tmp_path / "lento_state",
    )
    assert isinstance(tk, LentoLiberoToolkit)
    assert tk._dynamic_motion == DynamicMotionConfig.preset_dynamic_opt()


@pytest.mark.parametrize(
    ("extra_flags", "match"),
    [
        (["--policy-mode", "tools"], "--policy-mode tools"),
        (["--rgbd-tools"], "--rgbd-tools"),
        (["--geometry"], "--geometry"),
        (["--enable-direct-action"], "--enable-direct-action"),
        (["--planner", "flash"], "--planner flash"),
        (["--explore"], "--explore"),
        (["--molmo-endpoint", "http://127.0.0.1:28320"], "--molmo-endpoint"),
    ],
)
def test_lento_rejects_incompatible_cli_flags(extra_flags: list[str], match: str):
    parser = _build_parser()
    spec = robot_spec.get_robot_spec()
    args = parser.parse_args(
        [
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--code-api",
            "lento",
            "--no-map",
            *extra_flags,
        ]
    )
    with pytest.raises(ValueError, match=match):
        spec.parse_config(args)


def test_default_code_api_preserves_pr371_eleven_primitives_and_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_single_arm_primitives: type,
):
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    parser = _build_parser()
    spec = robot_spec.get_robot_spec()
    args = parser.parse_args(["--suite", "libero_object", "--task", "0", "--no-am"])
    config = spec.parse_config(args)
    assert config.prompt_vars["code_api"] == "default"
    assert config.task_desc["policy_kind"] is None

    # Default --no-am still rejects pro suites (zero behavior change).
    args_pro = parser.parse_args(
        ["--suite", "libero_10_task", "--task", "0", "--no-am"]
    )
    with pytest.raises(ValueError, match="--no-am supports standard LIBERO"):
        spec.parse_config(args_pro)

    # Default code_system prompt stays identical to #371.
    code_sys = spec.prompts.code_system(config.prompt_vars)
    assert set(code_sys) == {"Observation, perception and motion", "Grasp strategy"}

    # Toolkit registers the exact #371 11-tool no-am surface.
    fake = fake_single_arm_primitives.for_robot(
        libero_toolkit.libero_tools.LiberoPrimitives
    )
    monkeypatch.setattr(libero_toolkit.libero_tools, "LiberoPrimitives", fake)
    monkeypatch.setattr(
        libero_toolkit.libero_tools,
        "dump_state",
        lambda *a, **kw: SimpleNamespace(step_idx=0, terminated=False),
    )
    tk = robot_spec.get_toolkit(
        runtime_kwargs={"env": object(), "sam3_client": object()},
        dashboard_events=NullDashboardEventSink(),
        config=SimpleNamespace(
            **{**config.__dict__, "use_memory": False},
        ),
        state_output_dir=tmp_path / "state",
    )
    assert {t.name for t in tk.list_tools()} == {
        "finish",
        "view_env_state",
        "view_camera_meta",
        "back_project",
        "segment",
        "move_to",
        "rotate_wrist",
        "rotate_pitch",
        "move_pose",
        "release",
        "set_gripper",
    }


def test_lento_get_toolkit_and_prompt_bundle_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    parser = _build_parser()
    spec = robot_spec.get_robot_spec()
    args = parser.parse_args(
        ["--suite", "libero_object", "--task", "0", "--code-api", "lento", "--no-map"]
    )
    config = spec.parse_config(args)
    env = FakeLiberoEnv(image_size=16)

    extra_vars = spec.prepare_prompt_vars(args, config, {"env": env})
    assert extra_vars == {"task_language": env.task_language}

    code_sys = spec.prompts.code_system({**config.prompt_vars, **extra_vars})
    assert set(code_sys) == {
        "GENERAL",
        "NATIVE_MOTION_DETAILS",
        "SEMANTIC_MAP",
        "CAPABILITIES",
        "TASK",
    }
    assert code_sys["TASK"] == env.task_language

    tk = robot_spec.get_toolkit(
        runtime_kwargs={"env": env},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        state_output_dir=tmp_path / "xr3_state",
    )
    assert isinstance(tk, LentoLiberoToolkit)
    assert {t.name for t in tk.list_tools()} == EXPECTED_LENTO_TOOLS


def test_env_facade_and_client_check_success_rpc(make_server_and_client):
    class FakeBackend:
        def __init__(self) -> None:
            self.success = False
            self.env = SimpleNamespace(
                workers=[SimpleNamespace(check_success=lambda: self.success)]
            )

        def reset(self):
            return {"states": [[0.0] * 8]}, {}

    backend = FakeBackend()
    facade = LiberoEnvFacade(backend, meta={"suite": "libero_object"})
    with make_server_and_client(facade, "socket") as rpc:
        client = LiberoEnvClient(rpc, expected_meta={"suite": "libero_object"})
        assert client.check_success() is False
        backend.success = True
        assert client.check_success() is True
        # Worker without get_pad_contacts degrades cleanly to available=False.
        assert client.get_pad_contacts() == {"available": False}


def test_env_facade_and_client_get_pad_contacts_rpc(make_server_and_client):
    payload = {
        "schema_version": "rpent.pad_contacts.v1",
        "contacts": {
            "left": [
                {
                    "token": "deadbeef",
                    "world_contact_xyz": [0.1, 0.2, 0.3],
                    "normal_force_n": 3.25,
                }
            ],
            "right": [],
        },
    }

    class FakeContactBackend:
        def __init__(self) -> None:
            self.env = SimpleNamespace(
                workers=[SimpleNamespace(get_pad_contacts=lambda: payload)]
            )

        def reset(self):
            return {"states": [[0.0] * 8]}, {}

    facade = LiberoEnvFacade(FakeContactBackend(), meta={"suite": "libero_object"})
    with make_server_and_client(facade, "socket") as rpc:
        client = LiberoEnvClient(rpc, expected_meta={"suite": "libero_object"})
        assert client.get_pad_contacts() == payload


def test_make_env_wires_deterministic_reset_and_pad_contacts(
    monkeypatch: pytest.MonkeyPatch,
):
    import sys
    import types

    from components.sim.libero import contacts as contacts_mod
    from components.sim.libero import env_server
    from components.sim.libero.reset_seed import RESET_PROTOCOL, RESET_PROTOCOL_XR3

    created: list[dict] = []

    class FakeLiberoEnv:
        def __init__(self, **kwargs):
            created.append({"cls": type(self), "kwargs": kwargs})

        def get_env_fns(self):
            return []

    class FakeSuite:
        n_tasks = 2

        def get_task_init_states(self, task_id: int):
            return [task_id, task_id + 10]

    fake_libero_env_mod = types.ModuleType("rlinf.envs.sim.libero.libero_env")
    fake_libero_env_mod.LiberoEnv = FakeLiberoEnv  # type: ignore[attr-defined]
    fake_utils_mod = types.ModuleType("rlinf.envs.sim.libero.utils")
    fake_utils_mod.benchmark = SimpleNamespace(  # type: ignore[attr-defined]
        get_benchmark=lambda name: FakeSuite
    )
    monkeypatch.setitem(
        sys.modules, "rlinf.envs.sim.libero.libero_env", fake_libero_env_mod
    )
    monkeypatch.setitem(sys.modules, "rlinf.envs.sim.libero.utils", fake_utils_mod)

    port_classes: list[type] = []

    from contextlib import contextmanager

    @contextmanager
    def _fake_port(base_cls):
        port_classes.append(base_cls)
        yield

    monkeypatch.setattr(contacts_mod, "pad_contact_worker_port", _fake_port)

    # Default: reset_protocol="upstream" uses bare LiberoEnv (exact #371 reset parity).
    env_default = env_server.make_env(1, 0, suite_name="libero_10_task")
    assert not hasattr(env_default, "rpent_reset_protocol")
    assert created[-1]["cls"] is FakeLiberoEnv
    assert port_classes[-1] is FakeLiberoEnv

    # Opt-in: reset_protocol="seeded" wraps LiberoEnv with DeterministicLiberoEnv (v2).
    env_seeded = env_server.make_env(
        1, 0, suite_name="libero_10_task", reset_protocol="seeded"
    )
    assert getattr(env_seeded, "rpent_reset_protocol", None) == RESET_PROTOCOL
    assert getattr(port_classes[-1], "rpent_reset_protocol", None) == RESET_PROTOCOL
    assert issubclass(created[-1]["cls"], FakeLiberoEnv)
    assert created[-1]["cls"] is not FakeLiberoEnv

    # Opt-in: reset_protocol="xr3" wraps LiberoEnv with idempotent XR3 reference parity.
    env_xr3 = env_server.make_env(
        1, 0, suite_name="libero_10_task", reset_protocol="xr3"
    )
    assert getattr(env_xr3, "rpent_reset_protocol", None) == RESET_PROTOCOL_XR3
    assert getattr(port_classes[-1], "rpent_reset_protocol", None) == RESET_PROTOCOL_XR3
    assert issubclass(created[-1]["cls"], FakeLiberoEnv)
    assert created[-1]["cls"] is not FakeLiberoEnv

    # Legacy alias: deterministic_reset=True/False maps cleanly to seeded/upstream.
    env_alias = env_server.make_env(
        1, 0, suite_name="libero_10_task", deterministic_reset=True
    )
    assert getattr(env_alias, "rpent_reset_protocol", None) == RESET_PROTOCOL
    env_raw = env_server.make_env(
        1, 0, suite_name="libero_10_task", deterministic_reset=False
    )
    assert not hasattr(env_raw, "rpent_reset_protocol")
    assert created[-1]["cls"] is FakeLiberoEnv


def test_init_runtime_decouples_reset_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from components.sim.libero.reset_seed import (
        RESET_PROTOCOL_SEEDED,
        RESET_PROTOCOL_UPSTREAM,
        RESET_PROTOCOL_XR3,
    )
    from robots.libero import env_client as env_client_mod
    from robots.libero import robot_spec as robot_spec_mod
    from rpent.dashboard.events import NullDashboardEventSink

    seen_calls: list[dict] = []

    class FakeClient:
        def __init__(
            self,
            rpc,
            *,
            expected_meta,
            required_reset_protocol=None,
        ):
            del rpc
            seen_calls.append(
                {
                    "expected_meta": expected_meta,
                    "required_reset_protocol": required_reset_protocol,
                }
            )

    monkeypatch.setattr(env_client_mod, "LiberoEnvClient", FakeClient)
    monkeypatch.setattr(
        robot_spec_mod,
        "_spawn_env_server",
        lambda args, output_dir: (None, object()),
    )
    monkeypatch.setattr(
        robot_spec_mod,
        "try_wait_server",
        lambda owned, events, name, rpc, daemon, timeout, post_fn: post_fn(),
    )

    def _make_args(
        *,
        code_api: str,
        env_endpoint: str | None,
        reset_protocol: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            suite="libero_10_task",
            task=0,
            seed=0,
            max_episode_steps=1000,
            libero_type="pro",
            code_api=code_api,
            reset_protocol=reset_protocol,
            pointing_mode="pixel",
            policy_mode="code",
            planner="stateless",
            no_am=True,
            geometry=False,
            rgbd_tools=False,
            env_endpoint=env_endpoint,
            am=None,
            am_endpoint=None,
            am_checkpoint=None,
            am_args=None,
        )

    core_meta = {
        "suite": "libero_10_task",
        "task": 0,
        "seed": 0,
        "max_episode_steps": 1000,
    }

    # 1. Local XR3 self-spawned default env defaults to xr3_v3_reset_seed_v1.
    daemons, runtime_kwargs = robot_spec_mod._init_runtime(
        _make_args(code_api="lento", env_endpoint=None),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert daemons == [] and "env" in runtime_kwargs
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_XR3,
    }

    # 2. Local XR3 with explicit --reset-protocol upstream / seeded overrides the default.
    robot_spec_mod._init_runtime(
        _make_args(code_api="lento", env_endpoint=None, reset_protocol="upstream"),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_UPSTREAM,
    }
    robot_spec_mod._init_runtime(
        _make_args(code_api="lento", env_endpoint=None, reset_protocol="seeded"),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_SEEDED,
    }

    # 3. Local default env defaults to upstream v1.
    robot_spec_mod._init_runtime(
        _make_args(code_api="default", env_endpoint=None),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_UPSTREAM,
    }

    # 4. External XR3 --env-endpoint enforces xr3_v3_reset_seed_v1 by default
    #    (prevents silent reset-protocol drift on paired runs).
    robot_spec_mod._init_runtime(
        _make_args(code_api="lento", env_endpoint="http://127.0.0.1:9999"),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_XR3,
    }

    # 5. Ordinary legacy/default external --env-endpoint keeps backward compatibility,
    #    while explicit --reset-protocol xr3 on default external endpoint enforces it.
    robot_spec_mod._init_runtime(
        _make_args(code_api="default", env_endpoint="http://127.0.0.1:9999"),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": None,
    }
    robot_spec_mod._init_runtime(
        _make_args(
            code_api="default",
            env_endpoint="http://127.0.0.1:9999",
            reset_protocol="xr3",
        ),
        tmp_path,
        NullDashboardEventSink(),
        {"env"},
    )
    assert seen_calls[-1] == {
        "expected_meta": core_meta,
        "required_reset_protocol": RESET_PROTOCOL_XR3,
    }


def test_spawn_env_server_passes_reset_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    spawned_cmds: list[list[str]] = []

    class FakeDaemon:
        def __init__(self, **kwargs):
            spawned_cmds.append(list(kwargs["cmd"]))

        def start(self):
            pass

    monkeypatch.setattr(robot_spec, "ProcessDaemon", FakeDaemon)
    monkeypatch.setattr(robot_spec, "pick_free_port", lambda: 43211)
    monkeypatch.setattr(robot_spec, "HttpRpcClient", lambda url: url)

    base = {
        "env_endpoint": None,
        "suite": "libero_10_task",
        "task": 0,
        "seed": 0,
        "max_episode_steps": 6000,
        "cuda_device": None,
        "libero_type": "pro",
    }
    robot_spec._spawn_env_server(SimpleNamespace(**base, code_api="default"), tmp_path)
    assert (
        spawned_cmds[-1][spawned_cmds[-1].index("--reset-protocol") + 1] == "upstream"
    )

    robot_spec._spawn_env_server(SimpleNamespace(**base, code_api="lento"), tmp_path)
    assert spawned_cmds[-1][spawned_cmds[-1].index("--reset-protocol") + 1] == "xr3"

    robot_spec._spawn_env_server(
        SimpleNamespace(**base, code_api="lento", reset_protocol="upstream"), tmp_path
    )
    assert (
        spawned_cmds[-1][spawned_cmds[-1].index("--reset-protocol") + 1] == "upstream"
    )

    robot_spec._spawn_env_server(
        SimpleNamespace(**base, code_api="lento", reset_protocol="seeded"), tmp_path
    )
    assert spawned_cmds[-1][spawned_cmds[-1].index("--reset-protocol") + 1] == "seeded"


def test_lento_stateless_opts_into_history_first_layout_while_default_stays_legacy() -> (
    None
):
    from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT
    from rpent.stateless.history import HISTORY_FIRST_INPUT_GUIDANCE

    spec = robot_spec.get_robot_spec()

    lento_stateless_vars = {
        "policy_mode": "code",
        "planner": "stateless",
        "code_api": "lento",
        "pointing_mode": "molmo",
        "semantic_map_enabled": True,
        "code_explanation": True,
        "task_language": "demo task",
        "code_policy_api": "### robo.finish()",
        "execution_limits": '{"max_cells": 120}',
    }
    assert (
        spec.prompts.stateless_full_feedback_layout(lento_stateless_vars)
        == FULL_FEEDBACK_LAYOUT
    )
    lento_rendered = spec.prompts.render("system", variables=lento_stateless_vars)
    assert HISTORY_FIRST_INPUT_GUIDANCE in lento_rendered
    assert FULL_FEEDBACK_LAYOUT in lento_rendered

    default_stateless_vars = {
        "policy_mode": "code",
        "planner": "stateless",
        "code_api": "default",
        "code_policy_api": "### robo.finish()",
        "execution_limits": '{"max_cells": 120}',
    }
    assert spec.prompts.stateless_full_feedback_layout(default_stateless_vars) is None
    default_rendered = spec.prompts.render("system", variables=default_stateless_vars)
    assert FULL_FEEDBACK_LAYOUT not in default_rendered

    lento_non_stateless_vars = {
        **lento_stateless_vars,
        "planner": "api",
    }
    assert spec.prompts.stateless_full_feedback_layout(lento_non_stateless_vars) is None
    lento_api_rendered = spec.prompts.render(
        "system", variables=lento_non_stateless_vars
    )
    assert FULL_FEEDBACK_LAYOUT not in lento_api_rendered
