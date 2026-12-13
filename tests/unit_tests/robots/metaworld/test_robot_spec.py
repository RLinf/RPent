# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MetaWorld RobotSpec CLI arguments, memory rules, and daemon launch."""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.metaworld import robot_spec
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots.robot_spec import RunConfig


def test_task_prompt_contains_the_actual_run_configuration():
    prompt = robot_spec.get_robot_spec().prompts.render(
        "user",
        variables={
            "instruction": "Open the test drawer",
            "seed": 17,
            "max_episode_steps": 123,
            "memory_dir": "/tmp/test-memory",
        },
    )
    for expected in ("Open the test drawer", "17", "123", "/tmp/test-memory"):
        assert expected in prompt
    assert "{" not in prompt


@pytest.mark.parametrize("dashboard", [False, True])
def test_memory_profile_defaults_to_local_and_rejects_hf(
    monkeypatch, capsys, dashboard
):
    from rpent.cli import main as cli

    spec = robot_spec.get_robot_spec()
    parser = cli._build_argparser()
    spec.add_cli_args(parser, use_dashboard=dashboard)
    base_args = [
        "--robot",
        "metaworld",
        "--planner",
        "api",
        "--model",
        "openai-chat:test",
    ]
    if dashboard:
        base_args.append("--dashboard")
    parsed = parser.parse_args(base_args)
    assert parsed.memory_profile == "local"
    spec.validate_args(parsed)

    monkeypatch.setattr(sys, "argv", ["rpent", *base_args, "--memory-profile", "hf"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "MetaWorld supports only --memory-profile local" in capsys.readouterr().err


@pytest.mark.parametrize("backend", [None, "osmesa", "egl"])
@pytest.mark.parametrize("device", [None, 3])
@pytest.mark.parametrize("env_device", [None, 2])
def test_spawn_preserves_backend_and_forwards_physical_device(
    monkeypatch, tmp_path, backend, device, env_device
):
    if backend is None:
        monkeypatch.delenv("MUJOCO_GL", raising=False)
    else:
        monkeypatch.setenv("MUJOCO_GL", backend)
    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser)
    argv = []
    if device is not None:
        argv += ["--cuda-device", str(device)]
    if env_device is not None:
        argv += ["--env-cuda-device", str(env_device)]
    args = parser.parse_args(argv)
    daemon = Mock()
    monkeypatch.setattr(robot_spec, "ProcessDaemon", daemon)
    robot_spec._spawn(args, tmp_path)
    command = daemon.call_args.kwargs["cmd"]
    assert daemon.call_args.kwargs["env_overrides"]["MUJOCO_GL"] == (backend or "egl")
    expected = env_device if env_device is not None else device
    if expected is None:
        assert "--cuda-device" not in command
    else:
        assert command[command.index("--cuda-device") + 1] == str(expected)
    daemon.return_value.start.assert_called_once()


@pytest.mark.parametrize("seed", [-1, 0, 2**32 - 1, 2**32])
def test_seed_range_at_launch_and_dashboard_task_configuration(seed, tmp_path):
    spec = robot_spec.get_robot_spec()
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=True)
    args = parser.parse_args(["--seed", str(seed)])
    args.output_dir = tmp_path
    args.memory_dir = tmp_path / "memory"
    if 0 <= seed < 2**32:
        spec.validate_args(args)
        assert spec.parse_config(args).task_desc["seed"] == seed
    else:
        for validate_config in (spec.validate_args, spec.parse_config):
            with pytest.raises(
                ValueError, match="seed must be between 0 and 4294967295"
            ):
                validate_config(args)


def test_get_toolkit_skips_memory_when_use_memory_is_false(tmp_path):
    obs = {
        "eef_position": np.zeros(3),
        "gripper_opening": 1.0,
        "terminated": False,
        "truncated": False,
        "instruction": "reach the goal",
        "steps": 0,
        "rgb": np.zeros((3, 3, 3), dtype=np.uint8),
        "depth": np.ones((3, 3)),
        "camera": {
            "clip_range": [0.01, 100],
            "intrinsics": np.eye(3).tolist(),
            "position_world": [0, 0, 0],
            "rotation_world_from_camera": np.eye(3).tolist(),
        },
    }
    env = SimpleNamespace(last_obs=obs, get_obs=lambda: obs, step=Mock())
    config = RunConfig(
        output_dir=tmp_path / "run",
        recipe_tag="metaworld_s0",
        task_desc="reach",
        prompt_vars={"policy_mode": "code", "no_am": False},
        use_memory=False,
    )
    tk = robot_spec.get_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    assert tk.memory is None
