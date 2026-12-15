# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MetaWorldToolkit motion primitives and visual observation state."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.metaworld.toolkit import MetaWorldToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled

from .conftest import make_metaworld_obs as _initial_obs
from .conftest import make_metaworld_toolkit as _make_toolkit


def test_motion_respects_budget_and_preserves_gripper_command(tmp_path):
    tk = _make_toolkit(tmp_path)
    result = tk.move_to([0.2, 0, 0], gripper=-1, max_steps=3).data
    assert result["steps"] == 3
    assert not result["reached"]
    assert tk.env.step.call_count == 3
    for call in tk.env.step.call_args_list:
        assert call.args[0] == [1, 0, 0, -1]


def test_motion_stops_on_episode_end_and_on_cancellation(tmp_path, monkeypatch):
    tk = _make_toolkit(tmp_path, "truncated")
    tk.env.step.side_effect = lambda action: (
        {**tk.obs, "truncated": True},
        0,
        False,
        True,
        {},
    )
    assert tk.move_to([0.2, 0, 0], 1, 50).data["steps"] == 1

    cancelled_tk = _make_toolkit(tmp_path, "cancelled")
    monkeypatch.setattr(
        cancelled_tk,
        "raise_if_cancelled",
        Mock(side_effect=ToolCancelled("cancelled")),
    )
    with pytest.raises(ToolCancelled):
        cancelled_tk.move_to([0.2, 0, 0], 1, 50)
    cancelled_tk.env.step.assert_not_called()


@pytest.mark.parametrize(
    ("target", "gripper", "budget"),
    [
        ([0, 0], 0, 1),
        ([float("inf"), 0, 0], 0, 1),
        ([0, 0, 0], 2, 1),
        ([0, 0, 0], 0, 101),
    ],
)
def test_bad_motion_input_cannot_act(tmp_path, target, gripper, budget):
    tk = _make_toolkit(tmp_path)
    with pytest.raises(ValueError):
        tk.move_to(target, gripper, budget)
    tk.env.step.assert_not_called()


def test_projection_stays_bound_to_visible_snapshot_after_capture_failure(tmp_path):
    obs = {
        "eef_position": np.zeros(3),
        "gripper_opening": 1.0,
        "steps": 0,
        "terminated": False,
        "truncated": False,
        "instruction": "test",
        "rgb": np.zeros((3, 3, 3), dtype=np.uint8),
        "depth": np.full((3, 3), 2.0),
        "camera": {
            "clip_range": [0.01, 100],
            "intrinsics": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
            "rotation_world_from_camera": np.eye(3),
            "position_world": [1, 2, 3],
        },
    }
    moved = {
        **{k: v for k, v in obs.items() if k not in ("rgb", "depth", "camera")},
        "eef_position": np.array([0.01, 0, 0]),
        "steps": 1,
    }
    client = SimpleNamespace(
        last_obs=obs,
        get_obs=Mock(side_effect=[obs, OSError("capture failed")]),
        step=Mock(return_value=(moved, 0.0, False, False, {})),
    )
    toolkit = MetaWorldToolkit(
        runtime_kwargs={"env_client": client},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(root=tmp_path / "memory"),
        state_output_dir=tmp_path / "output",
    )
    motion = toolkit.execute_tool(
        "move_to", {"target_xyz": [0.01, 0, 0], "gripper": -1, "max_steps": 1}
    )
    assert "state_capture_error" in motion.data
    projection = toolkit.execute_tool(
        "back_project",
        {
            "camera": "primary",
            "selection": {"image_shape": [3, 3], "points_rc": [[1, 2]]},
        },
    )
    assert "error" not in projection.data
    np.testing.assert_allclose(projection.data["samples_xyz"][0], [2, 2, 1])


def test_native_dispatch_keeps_images_motion_and_readonly_state(tmp_path):
    obs = _initial_obs()

    def step(action):
        obs["steps"] += 1
        return obs, 0, False, False, {}

    env = SimpleNamespace(
        last_obs=obs,
        get_obs=lambda: obs,
        step=Mock(side_effect=step),
    )
    tk = MetaWorldToolkit(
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

    invalid = tk.execute_tool("set_gripper", {"gripper": -1, "steps": 21})
    assert invalid.is_error
    env.step.assert_not_called()
    assert tk.state.latest_record() is initial

    moved = tk.execute_tool("set_gripper", {"gripper": -1, "steps": 2})
    assert not moved.is_error
    assert moved.data["motion_result"]["steps"] == 2
    assert moved.data["steps"] == 2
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
