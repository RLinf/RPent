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

"""Offline tests for Franka config loading and gym registration."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import gymnasium as gym
import numpy as np

from robots.franka.runtime_config import load_runtime_config


def test_franka_uses_rpent_owned_robot_config(fake_rlinf_realworld_modules):
    config_path = Path(__file__).parents[4] / "robots/franka/config/example.yaml"
    runtime = load_runtime_config(config_path, task_description="test task")
    cfg = runtime.rlinf

    assert cfg.env.eval.init_params.id == "RPentFrankaEnv-v1"
    assert cfg.env.eval.override_cfg.task_description == "test task"
    hardware = cfg.cluster.node_groups[0].hardware.configs[0]
    assert hardware["backend"] == "franky"
    assert hardware["realtime_config"] == "ignore"


def test_rpent_franka_registration_exists(fake_rlinf_realworld_modules):
    from robots.franka.rpent_env import register_rpent_franka_env

    register_rpent_franka_env()
    assert gym.spec("RPentFrankaEnv-v1") is not None


def test_live_camera_observation_refreshes_rlinf_camera_cache(
    fake_rlinf_realworld_modules,
):
    from robots.franka.rpent_env import RPentFrankaEnv

    env = RPentFrankaEnv.__new__(RPentFrankaEnv)
    env.config = SimpleNamespace(is_dummy=False)
    state = object()
    frames = {"wrist_1": np.ones((4, 5, 3), dtype=np.uint8)}
    depths = {"wrist_1": np.ones((4, 5), dtype=np.float32)}
    calls = []

    def read_robot():
        calls.append("read")
        return state

    env._read_robot = read_robot
    env._get_observation = lambda: {"frames": frames, "depths": depths}

    assert env.get_live_camera_observation() == (frames, depths)
    assert env._franka_state is state
    assert calls == ["read"]


def test_camera_metadata_matches_current_rlinf_crop(
    fake_rlinf_realworld_modules,
    monkeypatch,
):
    from rlinf.robotics.parts.cameras import RealSenseCamera

    from robots.franka.rpent_env import RPentFrankaEnv

    info = SimpleNamespace(
        name="wrist_1",
        serial_number="camera-1",
        camera_type="realsense",
        resolution=(640, 480),
        crop_region=None,
        enable_depth=True,
    )
    intrinsics = SimpleNamespace(
        width=640,
        height=480,
        fx=600.0,
        fy=600.0,
        ppx=320.0,
        ppy=240.0,
        model="brown_conrady",
        coeffs=[0.1, 0.2, 0.3, 0.4, 0.5],
    )
    video_profile = SimpleNamespace(get_intrinsics=lambda: intrinsics)
    video_profile.as_video_stream_profile = lambda: video_profile
    color_stream = object()
    profile = SimpleNamespace(
        get_stream=lambda stream: video_profile if stream is color_stream else None
    )
    realsense = ModuleType("pyrealsense2")
    realsense.stream = SimpleNamespace(color=color_stream)
    monkeypatch.setitem(sys.modules, "pyrealsense2", realsense)

    camera = RealSenseCamera()
    camera.camera_info = info
    camera.depth_scale = 0.001
    camera.profile = profile
    env = RPentFrankaEnv.__new__(RPentFrankaEnv)
    env._cameras = {"wrist_1": camera}
    env.config = SimpleNamespace(enable_camera_depth=True)
    env.observation_space = {
        "frames": {"wrist_1": SimpleNamespace(shape=(128, 128, 3))}
    }

    metadata = env.get_camera_metadata()

    assert metadata["depth_unit"] == "m"
    assert metadata["cameras"]["wrist_1"]["crop_bounds_xyxy"] == [80, 0, 560, 480]
    assert metadata["cameras"]["wrist_1"]["output_resolution"] == [128, 128]
    assert metadata["cameras"]["wrist_1"]["raw_color_intrinsics"] == {
        "width": 640,
        "height": 480,
        "fx": 600.0,
        "fy": 600.0,
        "ppx": 320.0,
        "ppy": 240.0,
        "distortion_model": "brown_conrady",
        "coeffs": [0.1, 0.2, 0.3, 0.4, 0.5],
    }
    assert metadata["cameras"]["wrist_1"]["intrinsic_K"] == [
        [160.0, 0.0, 64.0],
        [0.0, 160.0, 64.0],
        [0.0, 0.0, 1.0],
    ]


def test_stateless_task_is_shared_by_prompt_and_environment():
    import argparse

    import pytest

    from robots.franka.robot_spec import (
        _add_cli_args,
        _env_server_command,
        _resolve_task,
    )

    parser = argparse.ArgumentParser()
    _add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(["--franka-task", "Lift the block"])
    args.planner = "stateless"
    assert _resolve_task(args).instruction == "Lift the block"
    command = _env_server_command(args, host="localhost", port=9700)
    assert command[command.index("--task-description") + 1] == "Lift the block"
    args.franka_native = True
    args.franka_record_femto = True
    args.franka_pen_calibration = "pen.json"
    args.franka_board_z_m = 0.25
    native = _env_server_command(args, host="localhost", port=9700)
    assert "--task-description" not in native
    assert "robots.franka.native.server" in native
    assert "--franka-record-femto" in native
    assert native[native.index("--franka-board-z-m") + 1] == "0.25"
    args.planner = "flash"
    with pytest.raises(ValueError, match="stateless"):
        _resolve_task(args)
    with pytest.raises(SystemExit):
        parser.parse_args(["--task-id", "1", "--franka-task", "lift"])


def test_physical_franka_prompt_has_measured_success_contract():
    import json
    from types import SimpleNamespace

    from robots.franka.prompt_bundle import code_system_prompt
    from rpent.prompt.stateless_code import render_stateless_code_prompt

    ground = SimpleNamespace(
        name="ground", input_schema={}, description="Locate an object"
    )
    variables = {
        "planner": "stateless",
        "_stateless_robot_tools": [ground],
        "_stateless_data_tools": [],
    }
    prompt = render_stateless_code_prompt(
        code_system_prompt(variables), variables=variables
    )
    no_ground = {**variables, "_stateless_robot_tools": []}
    fixed = render_stateless_code_prompt(
        code_system_prompt(no_ground), variables=no_ground
    )
    fixed_contract, _ = json.JSONDecoder().raw_decode(
        fixed.split("API REFERENCE: ", 1)[1]
    )
    assert "ground" not in fixed_contract["returns"]
    assert "stop_reason" in fixed_contract["returns"]["terminal"]
    assert 'receipt.get("target_reached", True)' in fixed
    assert "when available" in fixed_contract["returns"]["gripper"]
    assert "VISUAL TARGETS" not in fixed
    for rule in (
        "max_cells",
        "max_act_calls",
        "timeout_s",
        "not rolled back",
        "base frame",
        "Stop immediately",
    ):
        assert rule in fixed
    contract, _ = json.JSONDecoder().raw_decode(prompt.split("API REFERENCE: ", 1)[1])
    assert "world_xyz" in contract["returns"]["ground"]
    assert "target_reached" in contract["returns"]["motion"]
    assert "result.found" not in prompt
    assert "Original V3 ACT dictionary" not in prompt
    for term in ("target_reached", "world_xyz", "measured robot state"):
        assert term in prompt
    for term in (
        "native task_success",
        "native verdict",
        "result.execution.final_dist_m",
        "view_env_state",
    ):
        assert term not in prompt


def test_native_cli_wires_reference_into_selected_toolkit(tmp_path, monkeypatch):
    import argparse
    from pathlib import Path
    from types import SimpleNamespace

    import yaml
    from PIL import Image

    from robots.franka import robot_spec, runtime_config
    from rpent.dashboard.events import NullDashboardEventSink

    monkeypatch.setattr(runtime_config, "_robot_config_path", None)
    cfg = yaml.safe_load(runtime_config.DEFAULT_CONFIG.read_text())
    fixtures = Path(__file__).parent / "fixtures"
    cfg["perception"]["calibration"] = {
        "external": str(fixtures / "fr3_external_apriltag_eye_on_base.yaml")
    }
    cfg["native"] = {
        "robot_urdf": "fr3.urdf",
        "orbbec_sdk": "sdk",
        "femto_bridge": "bridge",
        "grasp_tcp_flange_xyz_m": [0, 0, 0.15],
    }
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(cfg))
    ref = tmp_path / "reference.png"
    Image.new("RGB", (2, 2)).save(ref)
    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        [
            "--franka-native",
            "--robot-config",
            str(path),
            "--franka-task",
            "lift",
            "--franka-reference-image",
            str(ref),
        ]
    )
    args.no_am = True
    args.planner = "stateless"
    args.output_dir = str(tmp_path)
    args.am_endpoint = None
    config = robot_spec._parse_config(args)
    env = SimpleNamespace(meta={"backend": "native_fr3"})
    monkeypatch.setattr(robot_spec, "_spawn_env_server", lambda *_: (None, object()))
    monkeypatch.setattr("rpent.robots.runtime.wait_for_ready", lambda *_, **__: None)
    monkeypatch.setattr("robots.franka.env_client.FrankaEnvClient", lambda _: env)
    events = NullDashboardEventSink()
    daemons, kwargs = robot_spec._init_runtime(args, tmp_path, events, {"env"})
    assert daemons == [] and kwargs["reference_image"] == ref and kwargs["env"] is env
    monkeypatch.setattr(
        "robots.franka.stateless.StatelessFrankaToolkit", lambda **kw: kw
    )
    from dataclasses import replace

    selected = robot_spec.get_toolkit(
        runtime_kwargs=kwargs,
        dashboard_events=events,
        config=replace(config, use_memory=False),
    )
    assert selected["runtime_kwargs"]["task_description"] == "lift"
    assert (
        selected["task_requirements"]["success_criteria"]
        == config.prompt_vars["success_criteria"]
    )
