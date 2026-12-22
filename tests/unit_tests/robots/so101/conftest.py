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

from __future__ import annotations

import sys
import types
from dataclasses import make_dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

# Field names of RLinf's SO101ReachConfig and SO101Config on main. The adapter
# rejects keys these dataclasses do not declare, so the fakes list real names.
SO101_REACH_FIELDS = [
    "enable_camera_player",
    "is_dummy",
    "zero_dummy_observation",
    "step_frequency",
    "camera_max_age",
    "reset_joint_qpos",
    "reset_gripper_position",
    "reset_duration",
    "reset_joint_speed",
    "reset_on_init",
    "joint_limit_low",
    "joint_limit_high",
    "max_num_steps",
    "target_joint_qpos",
    "reward_threshold",
    "use_dense_reward",
    "success_hold_steps",
    "gripper_penalty",
    "enable_gripper_penalty",
    "task_description",
    "enable_random_reset",
    "random_joint_noise",
]
SO101_HARDWARE_FIELDS = [
    "node_rank",
    "disable_validate",
    "serial_port",
    "calibration_id",
    "max_relative_target",
    "camera_serials",
    "camera_type",
    "camera_types",
    "controller_node_rank",
]
#: Camera drivers RLinf's ``rlinf.robotics.parts.cameras`` package registers.
SO101_CAMERA_BACKENDS = ("lumos", "orbbec", "realsense", "uvc", "v4l2", "zed")


def _module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _dataclass(name: str, fields: list[str]) -> type:
    return make_dataclass(name, [(field, object, None) for field in fields])


def _camera_registry(names: tuple[str, ...]) -> type:
    class Camera:
        @classmethod
        def backends(cls) -> dict[str, object]:
            return dict.fromkeys(names, object)

    return Camera


@pytest.fixture
def fake_rlinf_so101(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install inert stand-ins for the RLinf SO-101 config dataclasses."""
    modules = {
        "rlinf": _module("rlinf", __path__=[]),
        "rlinf.envs": _module("rlinf.envs", __path__=[]),
        "rlinf.envs.real": _module("rlinf.envs.real", __path__=[]),
        "rlinf.envs.real.so101": _module(
            "rlinf.envs.real.so101",
            SO101ReachConfig=_dataclass("SO101ReachConfig", SO101_REACH_FIELDS),
        ),
        "rlinf.robotics": _module("rlinf.robotics", __path__=[]),
        "rlinf.robotics.parts": _module("rlinf.robotics.parts", __path__=[]),
        "rlinf.robotics.parts.cameras": _module(
            "rlinf.robotics.parts.cameras",
            Camera=_camera_registry(SO101_CAMERA_BACKENDS),
        ),
        "rlinf.robotics.robots": _module("rlinf.robotics.robots", __path__=[]),
        "rlinf.robotics.robots.so101": _module(
            "rlinf.robotics.robots.so101",
            SO101Config=_dataclass("SO101Config", SO101_HARDWARE_FIELDS),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def robot_config() -> dict[str, Any]:
    return {
        "robot": {
            "serial_port": "/dev/serial/by-id/follower",
            "calibration_id": "follower",
            "max_relative_target": 5,
        },
        "cameras": {"type": "uvc", "serials": ["/dev/v4l/by-id/wrist"]},
        "workspace": {
            "reset_joint_qpos": [0.0, -1.7, 1.6, 1.1, 0.0],
            "reset_gripper_position": 0.4,
        },
        "vla": {"instruction": "Pick up the object and place it in the box."},
    }


@pytest.fixture
def write_robot_config(tmp_path: Path):
    """Write a robot config, optionally modified by ``update(config)``."""

    def write(update=None) -> Path:
        config = robot_config()
        if update is not None:
            update(config)
        path = tmp_path / "so101.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    return write
