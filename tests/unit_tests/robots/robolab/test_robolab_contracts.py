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

"""Offline RoboLab registration, observation, and control contracts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import robots.robolab.robot_spec as robolab_spec
from components.models.openpi.client import Pi05VLAClient
from robots.robolab.env_server import RoboLabEnvFacade
from robots.robolab.toolkit import RoboLabToolkit
from rpent.cli.policy import configure_policy
from rpent.components.env.action_spec import box_action_spec, validate_action
from rpent.components.models import backends as am_runtime
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.memory import MemoryManager
from rpent.robots.base import get_robot_spec
from rpent.robots.robot_spec import RunConfig
from rpent.tools.execution import ToolCancelled
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.utils.logging import init_output_dir


def test_robolab_registers_and_parses_without_simulator(tmp_path):
    spec = get_robot_spec("robolab")
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(["--task", "BananaInBowlTask", "--policy-backend", "none"])
    args.output_dir = tmp_path / "run"
    args.memory_dir = tmp_path / "memory"
    config = spec.parse_config(args)
    assert config.recipe_tag == "BananaInBowlTask_s0"
    assert config.task_desc == {"task": "BananaInBowlTask", "seed": 0}
    assert config.enable_direct_action
    assert "BananaInBowlTask" in spec.prompts.render(
        "user", variables=config.prompt_vars
    )
    spec.prepare_memory(args, config)
    assert (tmp_path / "memory").is_dir()


def test_robolab_rejects_non_task_path():
    spec = get_robot_spec("robolab")
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task", "../BananaInBowlTask", "--policy-backend", "none"]
    )
    args.output_dir = None
    args.memory_dir = None
    with pytest.raises(ValueError, match="task class name"):
        spec.parse_config(args)


@pytest.mark.parametrize("env_gpu", [None, 1])
def test_runtime_keeps_virtualenv_python_symlinks(tmp_path, monkeypatch, env_gpu):
    executable = tmp_path / "python"
    executable.symlink_to(sys.executable)

    class _Daemon:
        def __init__(self, *, name, cmd, **kwargs):
            self.cmd = cmd
            self.env_overrides = kwargs["env_overrides"]

        def start(self):
            pass

    monkeypatch.setattr(robolab_spec, "ProcessDaemon", _Daemon)
    monkeypatch.setattr(am_runtime, "ProcessDaemon", _Daemon)
    parser = argparse.ArgumentParser()
    robolab_spec.get_robot_spec().add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--task",
            "BananaInBowlTask",
            "--sim-python",
            str(executable),
            "--am-python",
            str(executable),
            "--am-checkpoint",
            "/external/pi05",
            "--cuda-device",
            "2",
            "--device",
            "cuda:2",
            *(["--env-cuda-device", str(env_gpu)] if env_gpu is not None else []),
        ]
    )
    env_daemon, _ = robolab_spec._spawn_env(args, tmp_path)
    vla_daemon, _ = robolab_spec._spawn_vla(args, tmp_path)
    assert Path(env_daemon.cmd[0]) == executable
    assert Path(vla_daemon.cmd[0]) == executable
    model_path = vla_daemon.cmd[vla_daemon.cmd.index("--model-path") + 1]
    assert model_path == "/external/pi05"
    assert env_daemon.cmd[env_daemon.cmd.index("--device") + 1] == "cuda:0"
    assert env_daemon.env_overrides["CUDA_VISIBLE_DEVICES"] == str(
        env_gpu if env_gpu is not None else 2
    )
    assert vla_daemon.env_overrides["CUDA_VISIBLE_DEVICES"] == "2"


@pytest.mark.parametrize("no_am", [False, True])
def test_external_env_connection_ignores_local_gpu(monkeypatch, tmp_path, no_am):
    parser = argparse.ArgumentParser()
    robot = robolab_spec.get_robot_spec()
    robot.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--task",
            "BananaInBowlTask",
            "--policy-backend",
            "pi05" if no_am else "none",
            "--env-endpoint",
            "http://remote:1234",
            "--device",
            "cuda:7",
        ]
    )

    args.no_am = no_am
    robot.validate_args(args)
    assert robot.supports_no_am
    assert "pi05_act" not in robot.resolve_dashboard(args)["primitives"]

    class RPC:
        def call(self, method, **kwargs):
            if method == "env.get_env_meta":
                return {"task": "BananaInBowlTask", "seed": 0}
            assert method == "env.reset"
            return {"states": np.zeros(8)}

    rpc = RPC()
    monkeypatch.setattr(robolab_spec, "make_rpc_client", lambda endpoint: rpc)
    monkeypatch.setattr(
        robolab_spec,
        "try_wait_server",
        lambda *args, post_fn, **kwargs: post_fn(),
    )
    daemons, runtime = robolab_spec._init_runtime(
        args, tmp_path, NullDashboardEventSink(), None
    )
    assert daemons == []
    assert runtime["env"].last_obs["states"].shape == (8,)
    assert runtime["model"] is None


def test_explicit_memory_repository_sets_prompt_and_runtime_root(monkeypatch, tmp_path):
    root = tmp_path / "downloaded" / "robolab"
    root.mkdir(parents=True)
    args = argparse.Namespace(memory_repo="team/notes@revision", memory_dir=None)
    config = SimpleNamespace(prompt_vars={"memory_dir": str(tmp_path / "unused")})

    def prepare(source, robot):
        assert (source, robot) == ("team/notes@revision", "robolab")
        return root

    monkeypatch.setattr(robolab_spec, "prepare_explicit_source", prepare)
    robolab_spec._prepare_memory(args, config)
    assert config.prompt_vars["memory_dir"] == args.memory_dir == str(root)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("chunk", [False, True])
def test_native_episode_survives_artifact_reset_and_freezes(success, chunk):
    class RLinfEnv:
        task_descriptions = ["Task"]
        action_bounds = {"low": np.full(8, -10), "high": np.full(8, 10)}

        def __init__(self):
            self.calls = 0
            self.status = {
                "steps": 0,
                "step_limit": 3,
                "success": None,
                "terminated": False,
                "truncated": False,
            }

        def get_status(self):
            return [self.status.copy()]

        def step(self, action):
            assert tuple(action.shape) == (1, 8)
            self.calls += 1
            self.status["steps"] = [1, 0, 1, 2, 3][self.calls - 1]
            if self.calls == 5:
                self.status.update(
                    success=success, terminated=success, truncated=not success
                )
            return (
                {"states": np.zeros((1, 8))},
                np.array([float(self.status["terminated"])]),
                np.array([self.status["terminated"]]),
                np.array([self.status["truncated"]]),
                {},
            )

    env = RLinfEnv()
    facade = RoboLabEnvFacade(env, {"task": "Task", "seed": 0})
    assert facade.get_status()["success"] is None
    assert facade.get_task_language() == "Task"
    if chunk:
        result = facade.chunk_step(np.zeros((10, 8)), return_all_frames=True)
        assert len(result[0]) == 5
        assert result[0][0]["states"].shape == (8,)
    else:
        for steps in [1, 0, 1, 2]:
            result = facade.step(np.zeros(8))
            assert result[0]["states"].shape == (8,)
            assert result[2:4] == (False, False)
            assert result[4]["steps"] == steps
            assert result[4]["success"] is None
            assert facade.get_status() == result[4]
        result = facade.step(np.zeros(8))
    assert result[1:4] == (float(success), success, not success)
    assert result[4] == {
        "steps": 3,
        "step_limit": 3,
        "success": success,
        "terminated": success,
        "truncated": not success,
    }
    assert facade.get_status() == result[4]
    with pytest.raises(RuntimeError, match="episode has ended"):
        facade.step(np.zeros(8))
    assert env.calls == 5


@pytest.mark.parametrize(
    "metrics", [{}, {"success": None}, {"success": False}, {"success": True}]
)
def test_result_uses_current_run_metrics_in_reused_directory(tmp_path, metrics):
    native_success = metrics.get("success")
    (tmp_path / "states.json").write_text(
        json.dumps({"steps": [{"state": {"success": not native_success}}]}),
        encoding="utf-8",
    )
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="robolab",
        task_desc={"task": "BananaInBowlTask", "seed": 0},
        environment_success=bool(native_success) if metrics else None,
        environment_metrics=metrics,
        agent_error=None,
        elapsed_s=1.0,
        planner="api",
        model="offline",
        reasoning_effort="none",
        max_turns=2,
        planner_timeout_s=None,
        finish_result={"status": "stuck"},
        stats={},
    )
    path = robolab_spec.finalize_run(context)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["success"] is native_success
    assert result["environment_result_available"] is (native_success is not None)


def test_robolab_pi05_encoder_preserves_droid_contract():
    obs = {
        "main_images": np.zeros((224, 224, 3), dtype=np.uint8),
        "wrist_images": np.ones((224, 224, 3), dtype=np.uint8),
        "states": np.arange(8, dtype=np.float32),
        "task_descriptions": "Put the banana in the bowl.",
    }
    client = Pi05VLAClient(object(), embodiment="robolab")
    encoded = client.encode_obs(obs)
    assert encoded["main_images"].shape == (1, 224, 224, 3)
    assert encoded["wrist_images"].shape == (1, 224, 224, 3)
    assert encoded["states"].shape == (1, 8)
    assert encoded["task_descriptions"] == [obs["task_descriptions"]]


class _FakeEnv:
    action_specs = {
        "default": box_action_spec(
            np.full(8, -10),
            np.full(8, 10),
            controller="joint_position",
            segments=[
                {
                    "name": "arm",
                    "kind": "joints",
                    "start": 0,
                    "end": 7,
                    "control_mode": "position",
                    "units": "rad",
                },
                {"name": "gripper", "kind": "gripper", "start": 7, "end": 8},
            ],
        )
    }

    def __init__(self):
        self.last_obs = {
            "main_images": np.zeros((224, 224, 3), dtype=np.uint8),
            "wrist_images": np.ones((224, 224, 3), dtype=np.uint8),
            "states": np.zeros(8, dtype=np.float32),
            "task_descriptions": "Put the banana in the bowl.",
        }
        self.terminated = False
        self.truncated = False
        self.last_info = {}
        self.actions = []

    def get_status(self):
        return {
            "steps": len(self.actions),
            "step_limit": 10,
            "success": True if len(self.actions) >= 2 else None,
            "terminated": self.terminated,
            "truncated": self.truncated,
        }

    def render_camera(self, name):
        return self.last_obs[
            "main_images" if name == "over_shoulder_left_camera" else "wrist_images"
        ]

    def validate_action(self, action):
        return validate_action(action, self.action_specs["default"])

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.terminated = len(self.actions) >= 2
        self.last_info = self.get_status()
        return (
            self.last_obs,
            float(self.terminated),
            self.terminated,
            False,
            self.last_info,
        )


class _FakeModel:
    is_stateless = True

    def predict(self, obs):
        assert obs["task_descriptions"] == "Put the banana in the bowl."
        return np.ones((15, 8), dtype=np.float32)

    def reset(self) -> None:
        pass


def test_code_policy_builds_robolab_toolkit_without_memory(tmp_path):
    init_output_dir(tmp_path)
    config = configure_policy(
        RunConfig("test", tmp_path, {"memory_dir": tmp_path / "memory"}, {}),
        argparse.Namespace(policy_mode="code", no_am=False),
    )
    toolkit = robolab_spec.get_toolkit(
        runtime_kwargs={"env": _FakeEnv(), "model": _FakeModel()},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    assert toolkit.memory is None
    assert {item.name for item in toolkit.list_tools()} >= {
        "finish",
        "pi05_act",
        "view_env_state",
    }
    assert toolkit.state.get(0).state["success"] is None
    prompts = robolab_spec.get_robot_spec().prompts
    variables = {**config.prompt_vars, "code_policy_api": ""}
    prompt = prompts.render("system", variables=variables)
    assert "external and wrist camera images" in prompt
    assert "state.success" in prompt
    assert "robo.pi05_act" in prompt
    no_model_prompt = prompts.render(
        "system", variables={**variables, "policy_backend": "none"}
    )
    assert "robo.execute_action" in no_model_prompt
    assert "robo.pi05_act" not in no_model_prompt


def test_policy_tool_executes_until_native_success_and_records_state(tmp_path):
    env = _FakeEnv()
    toolkit = RoboLabToolkit(
        env=env,
        model=_FakeModel(),
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        output_dir=tmp_path / "run",
    )
    providers = [p for p in toolkit.providers if isinstance(p, ActionModelProvider)]
    assert len(providers) == 1
    assert providers[0].name == "robolab.pi05"
    assert toolkit.evaluation_metrics(success=False) == {"success": None}
    assert toolkit.state.get(0).state["success"] is None
    result = toolkit.execute_tool("pi05_act", {"steps": 5})
    assert result.data["state"]["success"] is True
    assert result.data["tool_result"]["executed_steps"] == 2
    assert result.data["tool_result"]["success"] is True
    assert len(env.actions) == 2
    assert toolkit.evaluation_metrics(success=True) == {"success": True}
    assert toolkit.solved()
    assert toolkit.state.get(1).terminated
    assert {"main.png", "wrist.png"} <= toolkit.state.get(1).artifacts


def test_pi05_act_schema_and_decoder_behavior(tmp_path):
    class _ContinuingEnv(_FakeEnv):
        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            self.last_info = {
                "steps": len(self.actions),
                "step_limit": 20,
                "success": None,
                "terminated": False,
                "truncated": False,
            }
            return self.last_obs, 0.0, False, False, self.last_info

    raw_actions = np.zeros((15, 8), dtype=np.float32)
    raw_actions[:, -1] = np.array(
        [0.0, 0.5, 0.51, 1.0, *([0.2] * 11)], dtype=np.float32
    )
    original_copy = raw_actions.copy()

    class _StaticModel:
        is_stateless = True

        def __init__(self, output):
            self.output = output
            self.calls = 0

        def predict(self, obs):
            self.calls += 1
            return self.output

        def reset(self) -> None:
            pass

    env = _ContinuingEnv()
    model = _StaticModel(raw_actions)
    toolkit = RoboLabToolkit(
        env=env,
        model=model,
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path / "run",
    )
    tool = toolkit.get_tool("pi05_act")
    assert tool is not None
    assert tool.requires_action_model is True
    assert tool.preserve_result is True
    props = tool.input_schema["properties"]
    assert props["steps"]["minimum"] == 1
    assert props["steps"]["maximum"] == 15
    assert props["steps"]["default"] == 5
    assert "max_chunks" not in props

    result = toolkit.execute_tool("pi05_act", {"steps": 4})
    assert not result.is_error
    assert result.data["tool_result"]["executed_steps"] == 4
    assert [float(a[-1]) for a in env.actions] == [0.0, 0.0, 1.0, 1.0]
    np.testing.assert_array_equal(raw_actions, original_copy)

    for bad_args in (
        {"steps": 0},
        {"steps": 16},
        {"steps": True},
        {"steps": 2.5},
        {"max_chunks": 2},
    ):
        bad_result = toolkit.execute_tool("pi05_act", bad_args)
        assert bad_result.is_error
    assert model.calls == 1


@pytest.mark.parametrize(
    "bad_output",
    [
        np.zeros((8,), dtype=np.float32),
        np.zeros((15, 7), dtype=np.float32),
        np.zeros((3, 8), dtype=np.float32),
        np.full((15, 8), np.nan, dtype=np.float32),
        np.full((15, 8), np.inf, dtype=np.float32),
    ],
)
def test_pi05_act_rejects_invalid_model_actions(tmp_path, bad_output):
    class _BadModel:
        is_stateless = True

        def predict(self, obs):
            return bad_output

        def reset(self) -> None:
            pass

    env = _FakeEnv()
    toolkit = RoboLabToolkit(
        env=env,
        model=_BadModel(),
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path / "run",
    )
    result = toolkit.execute_tool("pi05_act", {"steps": 5})
    assert result.is_error
    assert "Pi0.5 must return at least 5 DROID actions [N,8]" in result.data["error"]
    assert env.actions == []


@pytest.mark.parametrize("end_flag", ["terminated", "truncated"])
def test_pi05_act_stops_on_episode_end_and_skips_when_done(tmp_path, end_flag):
    class _EndingEnv(_FakeEnv):
        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            if len(self.actions) >= 2:
                setattr(self, end_flag, True)
            self.last_info = self.get_status()
            return (
                self.last_obs,
                0.0,
                self.terminated,
                self.truncated,
                self.last_info,
            )

    class _CountingModel:
        is_stateless = True

        def __init__(self):
            self.calls = 0

        def predict(self, obs):
            self.calls += 1
            return np.ones((15, 8), dtype=np.float32)

        def reset(self) -> None:
            pass

    env = _EndingEnv()
    model = _CountingModel()
    toolkit = RoboLabToolkit(
        env=env,
        model=model,
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path / "run",
    )
    first = toolkit.execute_tool("pi05_act", {"steps": 5})
    assert not first.is_error
    assert first.data["tool_result"]["executed_steps"] == 2
    assert model.calls == 1

    second = toolkit.execute_tool("pi05_act", {"steps": 5})
    assert not second.is_error
    assert second.data["tool_result"]["executed_steps"] == 0
    assert model.calls == 1
    assert len(env.actions) == 2


def test_robolab_pi05_act_respects_cancel(tmp_path):
    class _CancellingEnv(_FakeEnv):
        def __init__(self):
            super().__init__()
            self.on_step = None

        def step(self, action):
            out = super().step(action)
            if self.on_step is not None:
                self.on_step()
            return out

    env = _CancellingEnv()
    model = _FakeModel()
    toolkit = RoboLabToolkit(
        env=env,
        model=model,
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path / "run",
    )
    env.on_step = toolkit.cancel_active_and_wait
    with pytest.raises(ToolCancelled):
        toolkit.get_tool("pi05_act").handler(steps=5)
    assert len(env.actions) == 1


def test_robolab_toolkit_without_model_omits_pi05_act(tmp_path):
    env = _FakeEnv()
    toolkit = RoboLabToolkit(
        env=env,
        model=None,
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        output_dir=tmp_path / "run",
    )
    names = {tool.name for tool in toolkit.list_tools()}
    assert "pi05_act" not in names
    assert {"view_env_state", "execute_action"} <= names
    assert not any(isinstance(p, ActionModelProvider) for p in toolkit.providers)
