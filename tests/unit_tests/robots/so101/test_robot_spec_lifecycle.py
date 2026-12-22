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

"""Offline tests for SO-101 CLI parsing and runtime ownership."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from robots.so101 import env_client as so101_env_client
from robots.so101 import robot_spec
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots import runtime as robot_runtime


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--memory-dir", default=None)
    robot_spec.get_robot_spec().add_cli_args(parser, False)
    return parser.parse_args(list(argv))


def test_parse_config_fills_every_prompt_variable(tmp_path):
    args = _args(
        "--task-id",
        "1",
        "--am-endpoint",
        "http://127.0.0.1:18201",
        "--output-dir",
        str(tmp_path),
    )
    config = robot_spec._parse_config(args)

    assert config.recipe_tag == "so101_t1"
    assert config.output_dir == tmp_path
    assert config.task_desc == {"task_id": 1, "task_name": "vla_grasp"}
    assert set(config.prompt_vars) == {
        "task_name",
        "instruction",
        "success_criteria",
        "constraints",
        "memory_dir",
    }


def test_local_model_deployment_options_are_rejected():
    args = _args("--am-checkpoint", "/checkpoint")
    with pytest.raises(ValueError, match="external model service"):
        robot_spec._parse_config(args)


def test_no_am_is_only_allowed_for_the_primitive_smoke_test(tmp_path):
    for task_id, allowed in ((0, True), (1, False)):
        args = _args("--task-id", str(task_id), "--output-dir", str(tmp_path))
        args.no_am = True
        if allowed:
            config = robot_spec._parse_config(args)
            assert config.recipe_tag == f"so101_t{task_id}"
        else:
            with pytest.raises(ValueError, match="--no-am cannot be used with task 1"):
                robot_spec._parse_config(args)


def test_task_1_requires_an_action_model_endpoint(tmp_path):
    args = _args("--task-id", "1", "--output-dir", str(tmp_path))

    with pytest.raises(ValueError, match="requires --am-endpoint"):
        robot_spec._parse_config(args)


def test_parse_config_honours_a_custom_memory_dir(tmp_path):
    memory = tmp_path / "custom-memory"
    args = _args(
        "--task-id",
        "0",
        "--memory-dir",
        str(memory),
        "--output-dir",
        str(tmp_path),
    )
    config = robot_spec._parse_config(args)

    assert config.prompt_vars["memory_dir"] == str(memory.resolve())


def test_unknown_runtime_component_is_rejected_before_spawning(monkeypatch, tmp_path):
    def fail_spawn(*_args):
        raise AssertionError("nothing may start")

    monkeypatch.setattr(robot_spec, "_spawn_env_server", fail_spawn)
    with pytest.raises(ValueError, match="sam3"):
        robot_spec._init_runtime(
            _args(), tmp_path, NullDashboardEventSink(), {"env", "sam3"}
        )


class FakeDaemon:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def test_without_am_endpoint_only_the_env_starts(monkeypatch, tmp_path):
    daemon = FakeDaemon()
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda args, output_dir: (daemon, "rpc")
    )
    monkeypatch.setattr(
        robot_spec,
        "_spawn_vla_server",
        lambda args, output_dir: pytest.fail("VLA must not be contacted"),
    )
    monkeypatch.setattr(robot_runtime, "wait_for_ready", lambda *a, **k: None)
    monkeypatch.setattr(so101_env_client, "SO101EnvClient", lambda rpc: ("client", rpc))
    monkeypatch.setattr(robot_spec, "get_vla_instruction", lambda: "trained")
    monkeypatch.setattr(robot_spec, "get_policy_start_pans", lambda: None)
    monkeypatch.setattr(robot_spec, "get_reset_joint_qpos", lambda: [0.0] * 5)

    daemons, kwargs = robot_spec._init_runtime(
        _args(), tmp_path, NullDashboardEventSink(), None
    )

    assert daemons == [daemon]
    assert kwargs == {
        "env": ("client", "rpc"),
        "vla_instruction": "trained",
        "policy_start_pans": None,
        "rest_joints": [0.0] * 5,
        "require_policy_release": False,
        "model": None,
    }


def test_env_connection_failure_stops_the_owned_server(monkeypatch, tmp_path):
    daemon = FakeDaemon()
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda args, output_dir: (daemon, "rpc")
    )

    def not_ready(*_args, **_kwargs):
        raise TimeoutError("env server did not become ready")

    monkeypatch.setattr(robot_runtime, "wait_for_ready", not_ready)
    with pytest.raises(RuntimeError, match="did not become ready"):
        robot_spec._init_runtime(_args(), tmp_path, NullDashboardEventSink(), {"env"})
    assert daemon.stopped


def test_external_env_endpoint_is_not_owned(monkeypatch, tmp_path):
    monkeypatch.setattr(robot_spec, "make_rpc_client", lambda endpoint: endpoint)
    daemon, rpc = robot_spec._spawn_env_server(
        _args("--env-endpoint", "http://robot:9000"), tmp_path
    )
    assert daemon is None
    assert rpc == "http://robot:9000"


def test_the_task_list_is_two_smoke_tests():
    assert sorted(robot_spec.SO101_TASKS) == [0, 1]
    assert robot_spec.get_so101_task(0).name == "primitive_smoke_test"
    assert robot_spec.get_so101_task(1).name == "vla_grasp"
    for retired in (2, 3, 4, 5, 6):
        with pytest.raises(ValueError, match=f"unknown SO-101 task {retired}"):
            robot_spec.get_so101_task(retired)


def test_the_vla_smoke_task_keeps_the_policy_inside_its_trained_poses():
    text = " ".join(robot_spec.get_so101_task(1).constraints)
    assert "scan_table" in text and "aim_pan" in text
    assert "vla_grasp(max_chunks=8, stop_when_holding=True)" in text
    assert "never grasp blind" in text.lower()


def test_a_measuring_task_builds_the_masker_without_masking(monkeypatch, tmp_path):
    """remember_container needs SAM3, but not the masking of the policy image."""
    from robots.so101.runtime_config import PolicyMaskConfig
    from robots.so101.tasks import SO101Task

    task = SO101Task(
        name="measure_only",
        instruction="x",
        success_criteria="y",
        constraints=(),
        measure_containers=True,
    )
    monkeypatch.setattr(
        robot_spec,
        "get_policy_mask_config",
        lambda: PolicyMaskConfig(
            sam3_endpoint="http://127.0.0.1:18202",
            gripper_points=((430, 240),),
            container_depth_m=0.14,
        ),
    )
    monkeypatch.setattr(robot_spec, "get_wrist_calibration_path", lambda: None)
    monkeypatch.setattr("rpent.utils.logging.get_output_dir", lambda: tmp_path)

    kwargs = robot_spec._with_policy_mask({"env": object()}, task)

    assert "policy_masker" in kwargs


def test_a_task_that_neither_masks_nor_measures_gets_no_masker():
    from robots.so101.tasks import SO101Task

    task = SO101Task(
        name="plain", instruction="x", success_criteria="y", constraints=()
    )

    kwargs = robot_spec._with_policy_mask({"env": object()}, task)

    assert "policy_masker" not in kwargs


def test_a_task_that_measures_containers_refuses_to_start_without_a_calibration(
    monkeypatch,
):
    """remember_container only exists with a calibration; such a task needs it."""
    from robots.so101.tasks import SO101Task

    task = SO101Task(
        name="synthetic",
        instruction="x",
        success_criteria="y",
        constraints=(),
        measure_containers=True,
    )
    monkeypatch.setattr(robot_spec, "get_so101_task", lambda task_id: task)
    monkeypatch.setattr(robot_spec, "get_wrist_calibration_path", lambda: None)
    config = robot_spec.RunConfig(
        recipe_tag="so101_t1",
        output_dir=None,
        prompt_vars={},
        task_desc={"task_id": 1, "task_name": "synthetic"},
    )

    with pytest.raises(ValueError, match="perception.wrist_calibration"):
        robot_spec.get_toolkit(
            runtime_kwargs={}, dashboard_events=NullDashboardEventSink(), config=config
        )


def test_am_endpoint_starts_and_owns_the_vla(monkeypatch, tmp_path):
    env_daemon, vla_daemon = FakeDaemon(), FakeDaemon()
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda a, o: (env_daemon, "env-rpc")
    )
    monkeypatch.setattr(
        robot_spec, "_spawn_vla_server", lambda a, o: (vla_daemon, "vla-rpc")
    )
    monkeypatch.setattr(robot_runtime, "wait_for_ready", lambda *a, **k: None)
    monkeypatch.setattr(so101_env_client, "SO101EnvClient", lambda rpc: ("env", rpc))
    import components.models.openpi.client as openpi_client

    monkeypatch.setattr(
        openpi_client,
        "Pi05VLAClient",
        lambda rpc, **kwargs: ("vla", rpc, kwargs.get("embodiment")),
    )
    monkeypatch.setattr(robot_spec, "get_vla_instruction", lambda: "trained")
    monkeypatch.setattr(robot_spec, "get_policy_start_pans", lambda: None)
    monkeypatch.setattr(robot_spec, "get_reset_joint_qpos", lambda: [0.0] * 5)

    daemons, kwargs = robot_spec._init_runtime(
        _args("--am-endpoint", "http://vla:1"),
        tmp_path,
        NullDashboardEventSink(),
        None,
    )

    assert daemons == [env_daemon, vla_daemon]
    assert kwargs["model"] == ("vla", "vla-rpc", "so101")


def test_get_toolkit_offers_locate_pixel_with_a_calibration(monkeypatch, tmp_path):
    from types import SimpleNamespace

    class _Env:
        def get_observation(self):
            return {
                "states": np.zeros(6, np.float32),
                "main_images": np.zeros((8, 8, 3), np.uint8),
                "task_descriptions": "pick",
            }

        def get_raw_frames(self):
            return {"wrist_1": np.zeros((8, 8, 3), np.uint8)}

        def get_robot_state(self):
            return {"joint_position": [0.0] * 5, "gripper_position": 0.0}

    monkeypatch.setattr(
        robot_spec, "get_wrist_calibration_path", lambda: tmp_path / "calib.yaml"
    )
    monkeypatch.setattr(robot_spec, "get_gripper_openings", lambda: (0.045, 0.09))
    monkeypatch.setattr(
        "robots.so101.calibration.load_calibration",
        lambda path: SimpleNamespace(table_height_m=0.0),
    )
    monkeypatch.setattr("robots.so101.toolkit.get_output_dir", lambda: tmp_path)
    from rpent.utils import logging as rpent_logging

    monkeypatch.setattr(rpent_logging, "_output_dir", tmp_path)
    config = robot_spec.RunConfig(
        recipe_tag="so101_t0",
        output_dir=None,
        prompt_vars={"memory_dir": str(tmp_path / "memory")},
        task_desc={"task_id": 0, "task_name": "primitive_smoke_test"},
    )

    toolkit = robot_spec.get_toolkit(
        runtime_kwargs={"env": _Env(), "model": None, "vla_instruction": "x"},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    try:
        names = {tool.name for tool in toolkit.list_tools()}
    finally:
        toolkit.close()

    assert "locate_pixel" in names
    assert "vla_grasp" not in names


def test_preview_starts_for_an_http_env_with_a_display(monkeypatch, tmp_path):
    rpc = robot_spec.HttpRpcClient("http://127.0.0.1:9000")
    daemon = FakeDaemon()
    monkeypatch.setattr(robot_spec, "_spawn_env_server", lambda a, o: (daemon, rpc))
    monkeypatch.setattr(robot_runtime, "wait_for_ready", lambda *a, **k: None)
    monkeypatch.setattr(so101_env_client, "SO101EnvClient", lambda rpc: ("env", rpc))
    monkeypatch.setattr(robot_spec, "get_vla_instruction", lambda: "trained")
    monkeypatch.setattr(robot_spec, "get_policy_start_pans", lambda: None)
    monkeypatch.setattr(robot_spec, "get_reset_joint_qpos", lambda: [0.0] * 5)
    monkeypatch.setenv("DISPLAY", ":0")
    started = {}

    def start(url, output_dir, daemons):
        started["url"] = url
        return None

    monkeypatch.setattr(robot_spec, "_start_preview", start)

    robot_spec._init_runtime(_args(), tmp_path, NullDashboardEventSink(), None)

    assert started["url"] == "http://127.0.0.1:9000"


def test_no_preview_flag_and_headless_skip_the_window(monkeypatch):
    assert not robot_spec._preview_enabled(_args("--no-preview"), {"env"})

    monkeypatch.delenv("DISPLAY", raising=False)
    assert not robot_spec._preview_enabled(_args(), {"env"})

    monkeypatch.setenv("DISPLAY", ":0")
    assert robot_spec._preview_enabled(_args(), {"env"})
    assert not robot_spec._preview_enabled(_args(), {"vla"})
