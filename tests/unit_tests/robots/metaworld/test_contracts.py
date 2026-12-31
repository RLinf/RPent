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

"""Behavioral contracts without importing the optional simulator."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import call as mock_call

import numpy as np
import pytest

from components.sim.metaworld.config import validate
from components.sim.metaworld.env_server import MetaWorldEnvFacade
from robots.metaworld.adapter import MetaWorldAdapter, build_metaworld_toolkit
from robots.metaworld.geometry import geometry_observation
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.tools import ToolResult
from rpent.tools.robot import MotionToolProvider
from rpent.tools.toolkit import ToolCancelled


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "missing"},
        {"seed": -1},
        {"max_episode_steps": 0},
        {"max_episode_steps": 501},
        {"camera": "missing"},
    ],
)
def test_launch_validation(kwargs):
    settings = {
        "task": "reach-v3",
        "seed": 0,
        "max_episode_steps": 500,
        "camera": "corner2",
    }
    settings.update(kwargs)
    with pytest.raises(ValueError):
        validate(**settings)


def test_projection_honors_camera_axes_and_world_rotation():
    obs = {
        "depth": np.full((3, 3), 2.0),
        "camera": {
            "clip_range": [0.01, 100],
            "intrinsics": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
            "rotation_world_from_camera": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            "position_world": [1, 2, 3],
        },
    }
    np.testing.assert_allclose(
        geometry_observation(
            np.zeros((3, 3, 3), np.uint8), obs["depth"], obs["camera"], 0, "world"
        ).world_xyz[2, 1],
        [2, 2, 1],
    )


@pytest.mark.parametrize(
    "row,col,depth",
    [
        (-1, 0, 1),
        (3, 0, 1),
        (0, 3, 1),
        (True, 0, 1),
        (1.5, 0, 1),
        (0, 0, 0),
        (0, 0, float("nan")),
        (0, 0, float("inf")),
    ],
)
def test_projection_rejects_invalid_pixels_and_depth(row, col, depth):
    from rpent.tools.perception import ImageSelection

    if (row, col) != (0, 0):
        with pytest.raises(ValueError):
            ImageSelection(image_shape=[3, 3], points_rc=[[row, col]])
    else:
        obs = geometry_observation(
            np.zeros((3, 3, 3), np.uint8),
            np.full((3, 3), depth),
            {
                "intrinsics": np.eye(3),
                "rotation_world_from_camera": np.eye(3),
                "position_world": [0, 0, 0],
                "clip_range": [0.01, 100],
            },
            0,
            "world",
        )
        assert not obs.valid_mask[0, 0]


def facade():
    env = MetaWorldEnvFacade.__new__(MetaWorldEnvFacade)
    env._terminated = env._truncated = env._success = False
    env._steps = 0
    env._video_writer = None
    env._meta = {"max_episode_steps": 2}
    env._env = Mock()
    env._env.step.return_value = ({}, 0.0, False, False, {"success": False})
    env.get_obs = lambda **kwargs: {}
    env._video_dir = None
    return env


def test_reset_reseeds_native_env_before_resampling():
    env = facade()
    env._meta["seed"] = 7
    env.reset()
    assert env._env.mock_calls == [mock_call.unwrapped.seed(7), mock_call.reset()]


@pytest.mark.parametrize(
    "action",
    [
        [0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1.01],
        [float("nan"), 0, 0, 0],
    ],
)
def test_invalid_actions_do_not_advance_native_simulation(action):
    env = facade()
    with pytest.raises(ValueError):
        env.step(action)
    env._env.step.assert_not_called()


def test_budget_and_success_stop_subsequent_actions():
    env = facade()
    assert not env.step([0, 0, 0, 0])[3]
    assert env.step([0, 0, 0, 0])[3]
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0, 0])
    assert env._env.step.call_count == 2
    env = facade()
    env._env.step.return_value = ({}, 1.0, False, False, {"success": True})
    assert env.step([0, 0, 0, 0])[2]
    assert env.is_success()
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0, 0])


def adapter_harness():
    obs = {
        "eef_position": np.zeros(3),
        "gripper_opening": 1.0,
        "terminated": False,
        "truncated": False,
    }

    def step(action):
        obs["eef_position"] = obs["eef_position"] + np.array(action[:3]) * 0.01
        return obs, 0.0, False, False, {}

    env = SimpleNamespace(
        last_obs=obs,
        get_obs=lambda: obs,
        step=Mock(side_effect=step),
        is_success=lambda: False,
    )
    check_cancelled = Mock()
    adapter = MetaWorldAdapter(env=env, check_cancelled=check_cancelled)
    motion = MotionToolProvider(
        arm=adapter, gripper=adapter, check_cancelled=check_cancelled
    )
    return adapter, motion, env, check_cancelled


def test_motion_respects_budget_and_preserves_gripper_command():
    adapter, motion, env, _ = adapter_harness()
    # Normalized gripper=1.0 (open) maps to MetaWorld -1.0; gripper=None holds last effort.
    result = motion.move_to([0.2, 0, 0], gripper=1.0, max_steps=3).data
    assert result["steps"] == 3
    assert not result["reached"]
    assert env.step.call_count == 3
    for call in env.step.call_args_list:
        assert call.args[0] == [1.0, 0.0, 0.0, -1.0]

    # Holding grip (gripper=None) after closing (gripper=0.0 -> +1.0) preserves clamping force.
    motion.set_gripper(gripper=0.0, steps=1)
    env.step.reset_mock()
    motion.move_to([0.2, 0, 0], gripper=None, max_steps=2)
    for call in env.step.call_args_list:
        assert call.args[0][3] == 1.0


def test_motion_stops_on_episode_end_and_on_cancellation():
    adapter, motion, env, _ = adapter_harness()
    env.step.side_effect = lambda action: (
        {**adapter.obs, "truncated": True},
        0,
        False,
        True,
        {},
    )
    assert motion.move_to([0.2, 0, 0], gripper=0.0, max_steps=50).data["steps"] == 1
    _, motion, env, check_cancelled = adapter_harness()
    check_cancelled.side_effect = ToolCancelled("cancelled")
    with pytest.raises(ToolCancelled):
        motion.move_to([0.2, 0, 0], gripper=0.0, max_steps=50)
    env.step.assert_not_called()


@pytest.mark.parametrize(
    "target,gripper,budget",
    [
        ([0, 0], 0.5, 1),
        ([float("inf"), 0, 0], 0.5, 1),
        ([0, 0, 0], 2.0, 1),
        ([0, 0, 0], -0.1, 1),
        ([0, 0, 0], 0.5, 201),
    ],
)
def test_bad_motion_input_cannot_act(tmp_path, target, gripper, budget):
    _, _, env, _ = adapter_harness()
    obs = {
        "eef_position": np.zeros(3),
        "gripper_opening": 1.0,
        "terminated": False,
        "truncated": False,
        "instruction": "reach",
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
    env.last_obs = obs
    env.get_obs = lambda: obs
    tk = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        in_memory=True,
    )
    res = tk.execute_tool(
        "move_to", {"target_xyz": target, "gripper": gripper, "max_steps": budget}
    )
    assert res.is_error
    env.step.assert_not_called()
    tk.stop_calls()


def test_native_dispatch_keeps_images_motion_and_readonly_state(tmp_path):
    _, _, env, _ = adapter_harness()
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

    def step(action):
        obs["steps"] += 1
        return obs, 0, False, False, {}

    env.last_obs = obs
    env.get_obs = lambda: obs
    env.step.side_effect = step
    tk = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "run",
    )
    initial = tk.state.latest_record()
    read = tk.execute_tool("view_env_state", {})
    assert isinstance(read, ToolResult)
    assert read.images[0].startswith(b"\x89PNG")
    assert "_image_bytes" not in read.data
    assert "camera" not in read.data
    assert "success" not in read.data
    assert json.loads(read.to_text())["eef_position"] == [0.0, 0.0, 0.0]
    projected = tk.execute_tool(
        "back_project",
        {
            "camera": "primary",
            "selection": {"image_shape": [3, 3], "points_rc": [[0, 0]]},
        },
    )
    assert projected.data["samples_xyz"][0] == [0, 0, -1]
    assert tk.state.latest_record() is initial

    invalid = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 51})
    assert invalid.is_error
    env.step.assert_not_called()
    assert tk.state.latest_record() is initial

    moved = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 2})
    assert not moved.is_error
    assert moved.data["tool_result"]["steps"] == 2
    assert moved.data["episode_steps"] == 2
    assert moved.data["step"] == 1
    projection = tk.execute_tool(
        "back_project",
        {
            "camera": "primary",
            "step": moved.data["step"],
            "selection": {"image_shape": [3, 3], "points_rc": [[0, 0]]},
        },
    )
    assert projection.data["step"] == 1
    assert projection.data["samples_xyz"] == [[0, 0, -1]]
    assert moved.images[0].startswith(b"\x89PNG")
    assert tk.state.latest_record().command["action"] == "set_gripper"
    record = tk.state.latest_record()
    finished = tk.execute_tool("finish", {"status": "stuck", "summary": "test"})
    assert finished.data["_finish"]
    assert tk.state.latest_record() is record
    tk.stop_calls()


def test_in_memory_rollout_mode_exposes_initial_observation_and_status(tmp_path):
    _, _, env, _ = adapter_harness()
    obs = {
        "eef_position": np.zeros(3),
        "gripper_opening": 1.0,
        "terminated": False,
        "truncated": False,
        "success": True,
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
    env.last_obs = obs
    env.get_obs = lambda: obs
    env.is_success = lambda: True
    tk = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        in_memory=True,
    )
    assert tk.optional_state is None
    init_obs = tk.initial_observation()
    assert init_obs is not None
    assert "success" not in init_obs.data
    assert tk.episode_status()["success"] is True
    assert tk.solved() is True
    tk.stop_calls()


def test_open_session_skips_memory_when_use_memory_is_false(tmp_path):
    from robots.metaworld.robot_spec import open_session
    from rpent.robots.robot_spec import RunConfig

    _, _, env, _ = adapter_harness()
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
    env.last_obs = obs
    env.get_obs = lambda: obs
    config = RunConfig(
        output_dir=tmp_path / "run",
        recipe_tag="metaworld_s0",
        task_desc="reach",
        prompt_vars={"policy_mode": "code", "no_am": False},
        use_memory=False,
    )
    session = open_session(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    tk = session.toolkit
    assert tk.memory is None
