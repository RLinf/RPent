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

"""Regression tests for RoboTwin exact-seed language initialization."""

from __future__ import annotations

import importlib
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


class _StubRoboTwinEnv:
    def _init_reset_state_ids(self):
        pass


@pytest.fixture
def robotwin_env_classes(monkeypatch):
    for name, attrs in (
        ("rlinf.envs.sim.robotwin.robotwin_env", {"RoboTwinEnv": _StubRoboTwinEnv}),
        ("robotwin.assets", {"validate_root": lambda *a: None}),
        ("robotwin.config", {"load_task_config": lambda *a: {}}),
    ):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            stub = ModuleType(name)
            stub.__dict__.update(attrs)
            monkeypatch.setitem(sys.modules, name, stub)
    for name in (
        "components.sim.robotwin.rlinf_env",
        "components.sim.robotwin.env_server",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    rlinf_robotwin = importlib.import_module("rlinf.envs.sim.robotwin.robotwin_env")
    rpent_robotwin = importlib.import_module("components.sim.robotwin.rlinf_env")
    rpent_env_server = importlib.import_module("components.sim.robotwin.env_server")
    try:
        yield (
            rlinf_robotwin.RoboTwinEnv,
            rpent_robotwin.RoboTwinAgentEnv,
            rpent_env_server.RoboTwinEnvFacade,
        )
    finally:
        for name in (
            "components.sim.robotwin.rlinf_env",
            "components.sim.robotwin.env_server",
        ):
            sys.modules.pop(name, None)


class _FakeEnv:
    def __init__(self, *, actual_seed: int, instruction: str):
        self.actual_seed = actual_seed
        self.instruction = instruction
        self.calls: list[tuple] = []

    def reset(self, *, env_idx, env_seeds):
        self.calls.append(("reset", list(env_idx), list(env_seeds)))
        observation = {"head_camera": np.zeros((1, 2, 2, 3), dtype=np.uint8)}
        info = {
            "episode_status": {
                "eval_success": False,
                "take_action_cnt": 0,
                "step_lim": 10000,
                "actual_seed": self.actual_seed,
            }
        }
        return observation, info

    def get_task_language(self, env_id):
        self.calls.append(("get_task_language", env_id))
        return self.instruction

    def set_task_language(self, instruction, env_id):
        self.calls.append(("set_task_language", instruction, env_id))
        self.instruction = instruction


class _FakeTask:
    def __init__(self, instruction: str):
        self.instruction = instruction

    def set_instruction(self, instruction: str):
        self.instruction = instruction


def _agent_env(agent_cls, *, initial_env_seeds, num_envs=1):
    env = agent_cls.__new__(agent_cls)
    env.cfg = {"initial_env_seeds": initial_env_seeds}
    env.num_envs = num_envs
    env.seed = 7
    return env


def test_requested_seeds_initialize_vector_env_and_language_prewalk(
    robotwin_env_classes,
):
    _, agent_cls, _ = robotwin_env_classes
    env = _agent_env(agent_cls, initial_env_seeds=[100003, 100007], num_envs=2)

    env._init_reset_state_ids()

    assert torch.equal(env.reset_state_ids, torch.tensor([100003, 100007]))
    assert env.success_seeds is None
    assert env._current_seed_index == 0


def test_initial_seed_count_must_match_environment_count(robotwin_env_classes):
    _, agent_cls, _ = robotwin_env_classes
    env = _agent_env(agent_cls, initial_env_seeds=[100003], num_envs=2)

    with pytest.raises(ValueError, match="expected 2, got 1"):
        env._init_reset_state_ids()


def test_initialization_falls_back_to_rlinf_without_requested_seeds(
    robotwin_env_classes, monkeypatch
):
    base_cls, agent_cls, _ = robotwin_env_classes
    env = _agent_env(agent_cls, initial_env_seeds=None)
    calls = []

    monkeypatch.setattr(
        base_cls,
        "_init_reset_state_ids",
        lambda self: calls.append(self),
    )

    env._init_reset_state_ids()

    assert calls == [env]


def test_standard_evaluation_rebinds_language_from_seed_table(robotwin_env_classes):
    _, _, facade_cls = robotwin_env_classes
    env = _FakeEnv(actual_seed=100003, instruction="stale prewalk language")
    facade = facade_cls(
        env,
        metadata={
            "seed": 100003,
            "task_name": "adjust_bottle",
            "task_config": "demo_randomized",
        },
    )

    _, info = facade.reset()

    expected = "Pick the medium green bottle upright from the table"
    assert env.calls == [
        ("reset", [0], [100003]),
        ("set_task_language", expected, 0),
        ("get_task_language", 0),
    ]
    assert info["instruction"] == expected
    assert info["instruction_source"] == "evaluation_seed_table"


def test_seed_outside_evaluation_table_keeps_native_language(robotwin_env_classes):
    _, _, facade_cls = robotwin_env_classes
    env = _FakeEnv(actual_seed=999999, instruction="native custom language")
    facade = facade_cls(
        env,
        metadata={
            "seed": 999999,
            "task_name": "adjust_bottle",
            "task_config": "demo_randomized",
        },
    )

    _, info = facade.reset()

    assert env.calls == [
        ("reset", [0], [999999]),
        ("get_task_language", 0),
    ]
    assert info["instruction"] == "native custom language"
    assert info["instruction_source"] == "native"


def test_rebound_language_updates_all_native_instruction_stores(robotwin_env_classes):
    _, agent_cls, _ = robotwin_env_classes
    task = _FakeTask("stale task language")
    sub_env = SimpleNamespace(
        lock=Lock(),
        instruction="stale sub-env language",
        args={"instruction": "stale args language"},
        task=task,
    )
    env = agent_cls.__new__(agent_cls)
    env._sub_env = lambda env_id: sub_env

    env.set_task_language("published evaluation language")

    assert sub_env.instruction == "published evaluation language"
    assert sub_env.args["instruction"] == "published evaluation language"
    assert task.instruction == "published evaluation language"


@pytest.mark.parametrize("left_joints,right_joints", [(6, 6), (7, 4)])
def test_action_spec_uses_native_robot_layout(
    robotwin_env_classes, left_joints, right_joints
):
    _, agent_cls, facade_cls = robotwin_env_classes
    robot = SimpleNamespace(
        get_left_arm_jointState=lambda: [0.0] * left_joints + [1.0],
        get_right_arm_jointState=lambda: [0.0] * right_joints + [1.0],
        get_left_ee_pose=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        get_right_ee_pose=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    )
    env = agent_cls.__new__(agent_cls)
    env.venv = SimpleNamespace(
        envs=[SimpleNamespace(lock=Lock(), task=SimpleNamespace(robot=robot))]
    )
    specs = facade_cls(env, metadata={}).get_action_spec()
    assert len(specs["qpos"]["low"]) == left_joints + right_joints + 2
    assert specs["qpos"]["low"][left_joints] == 0.0
    assert specs["qpos"]["high"][-1] == 1.0
    assert len(specs["ee"]["low"]) == 16


@pytest.mark.parametrize("action_type,dimension", [("qpos", 14), ("ee", 16)])
def test_chunk_reports_each_executed_state_without_rendering(
    robotwin_env_classes, action_type, dimension
):
    _, agent_cls, _ = robotwin_env_classes
    task = SimpleNamespace(take_action_cnt=0, step_lim=3, ep_num=7, eval_success=False)
    task.robot = SimpleNamespace(
        get_left_arm_jointState=lambda: [float(task.take_action_cnt)] * 7,
        get_right_arm_jointState=lambda: [float(task.take_action_cnt)] * 7,
    )

    def take_action(action, *, action_type):
        task.take_action_cnt += 1

    task.take_action = take_action
    env = agent_cls.__new__(agent_cls)
    env.record_metrics = False
    env.venv = SimpleNamespace(
        envs=[SimpleNamespace(lock=Lock(), task=task)],
        get_obs=lambda: {},
    )
    env._extract_obs_image = lambda obs: obs
    env._robot_state = lambda sub: {"qpos_target14": env._qpos_target14(sub)}
    _, _, _, truncated, infos = env.chunk_step(
        np.full((8, dimension), -99.0), action_type=action_type
    )
    info = infos[0]
    assert info["executed_actions"] == 3
    assert truncated[0, -1]
    np.testing.assert_array_equal(
        np.stack([step["qpos_target14"] for step in info["per_step"]]),
        np.repeat(np.arange(1, 4)[:, None], 14, axis=1),
    )
