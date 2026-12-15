# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for MetaWorld toolkit and WAM client unit tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np

from components.sim.metaworld.control import METAWORLD_CONTROL
from robots.metaworld.toolkit import MetaWorldToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager


def make_metaworld_obs() -> dict[str, Any]:
    return {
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


def make_wam_metadata() -> dict[str, Any]:
    return {
        "control": dict(METAWORLD_CONTROL),
        "camera_roles": ["primary"],
        "state_schema": {"eef_position": 3, "gripper_opening": 1},
        "chunk_size": None,
        "uses_sessions": False,
    }


def make_wam_observation() -> dict[str, Any]:
    return {
        "rgb": np.zeros((3, 4, 3), np.uint8),
        "eef_position": [0.0, 0.0, 0.0],
        "gripper_opening": 0.5,
        "instruction": "reach",
        "terminated": False,
        "truncated": False,
    }


def make_metaworld_toolkit(
    tmp_path: Path,
    name: str = "run",
    *,
    wam_client: Any = None,
) -> MetaWorldToolkit:
    state = {"obs": make_metaworld_obs()}

    def step(action):
        state["obs"] = {
            **state["obs"],
            "steps": state["obs"]["steps"] + 1,
            "eef_position": state["obs"]["eef_position"] + np.array(action[:3]) * 0.01,
        }
        return state["obs"], 0.0, False, False, {}

    env = SimpleNamespace(
        last_obs=state["obs"],
        get_obs=lambda: state["obs"],
        step=Mock(side_effect=step),
    )
    runtime_kwargs: dict[str, Any] = {"env_client": env}
    if wam_client is not None:
        runtime_kwargs["wam_client"] = wam_client
    return MetaWorldToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / f"{name}_memory"),
        state_output_dir=tmp_path / name,
    )
