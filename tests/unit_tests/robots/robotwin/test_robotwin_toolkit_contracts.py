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

"""Offline contracts for the RoboTwin toolkit."""

from __future__ import annotations

import importlib
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from components.tools.flywheel.flywheel import select_vla_segments
from components.tools.flywheel.reader import iter_trajectories, read_array
from robots.robotwin import toolkit
from robots.robotwin.env_client import RoboTwinEnvClient
from robots.robotwin.primitives import RoboTwinPrimitives
from robots.robotwin.robot_spec import env_runtime_contract
from robots.robotwin.toolkit import _capture_robotwin_call
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture
from rpent.tools import Tool, Toolkit, ToolResult
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.toolkit import ToolCancelled
from rpent.utils import templates
from rpent.utils.rpc import RpcError

COMMON_TOOLS = {"read_text_file", "write_text_file", "list_dir", "finish"}

EXPECTED_TOOLS = COMMON_TOOLS | {
    "view_env_state",
    "render",
    "sample_world_xyz",
    "query_world_map",
    "lingbot_act",
    "move_to",
    "rotate_wrist",
    "set_gripper",
    "release",
}

PRIMITIVE_METHODS = {
    "start_recording",
    "recorded_frame_count",
    "frame_slice",
    "stop_recording",
    "status",
    "finish",
    "lingbot_act",
    "move_to",
    "rotate_wrist",
    "set_gripper",
    "release",
}


class FakeRoboTwinPrimitives:
    instances: list[FakeRoboTwinPrimitives] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.model = kwargs["model"]
        self.status_calls = 0
        self.recording_started = False
        self.env = SimpleNamespace(last_reset_info={"actual_seed": 7})
        type(self).instances.append(self)

    def start_recording(self) -> None:
        self.recording_started = True

    def recorded_frame_count(self) -> int:
        return 0

    def frame_slice(self, start: int) -> list[Any]:
        del start
        return []

    def stop_recording(self) -> list[Any]:
        return []

    def status(self) -> dict[str, Any]:
        self.status_calls += 1
        return {
            "eval_success": False,
            "take_action_cnt": 0,
            "step_lim": 100,
            "actual_seed": 7,
        }

    def finish(self, *, status: str, summary: str) -> dict[str, Any]:
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

    @staticmethod
    def _operation(name: str, **kwargs: Any) -> dict[str, Any]:
        return ToolResult(data={"operation": name, "arguments": kwargs})

    def lingbot_act(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("lingbot_act", **kwargs)

    def wam_act(self, **kwargs: Any) -> ToolResult:
        return self._operation("wam_act", **kwargs)

    def move_to(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("move_to", **kwargs)

    def rotate_wrist(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("rotate_wrist", **kwargs)

    def set_gripper(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("set_gripper", **kwargs)

    def release(self, **kwargs: Any) -> dict[str, Any]:
        return self._operation("release", **kwargs)


for _attribute, _definition in vars(RoboTwinPrimitives).items():
    if isinstance(_definition, Tool):
        setattr(
            FakeRoboTwinPrimitives,
            _attribute,
            _definition.with_handler(getattr(FakeRoboTwinPrimitives, _attribute)),
        )


def _record(step_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(step_idx=step_idx, terminated=False)


def _tool_names(robot_toolkit: Toolkit) -> set[str]:
    return {definition.name for definition in robot_toolkit.list_tools()}


def _readonly_names(robot_toolkit: Toolkit) -> set[str]:
    return {
        definition.name
        for definition in robot_toolkit.list_tools()
        if definition.readonly
    }


def test_fake_and_real_implement_toolkit_primitive_protocol() -> None:
    for primitive_type in (RoboTwinPrimitives, FakeRoboTwinPrimitives):
        missing = {
            name
            for name in PRIMITIVE_METHODS
            if not callable(getattr(primitive_type, name, None))
        }
        assert missing == set(), (
            f"{primitive_type.__name__} is missing toolkit methods: {sorted(missing)}"
        )


@pytest.mark.parametrize(
    "policy_kind,policy_backend",
    [("vla", "lingbot"), ("wam", "fast-wam"), ("wam", "uniwam")],
)
def test_toolkit_constructs_and_captures_an_initial_observation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    policy_kind: str,
    policy_backend: str,
) -> None:
    FakeRoboTwinPrimitives.instances.clear()
    dumped: list[dict[str, Any]] = []
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": "/offline/output"}
    )
    monkeypatch.setattr(toolkit, "RoboTwinPrimitives", FakeRoboTwinPrimitives)
    monkeypatch.setattr(toolkit, "get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(
        toolkit.RoboTwinToolkit,
        "_capture_full_observation",
        lambda self: {"views": {}, "robot_state": {}, "task_language": "offline"},
    )
    monkeypatch.setattr(
        toolkit.tools,
        "dump_observation",
        lambda observation, env_state, status, log: (
            dumped.append({"observation": observation, "status": status, "log": log})
            or _record()
        ),
    )
    monkeypatch.setattr(
        toolkit.tools,
        "view_env_state",
        toolkit.tools.view_env_state.with_handler(
            lambda step=-1, *, state: ToolResult(data={"step": step})
        ),
    )

    model = Mock()
    runtime_kwargs = {
        "env": object(),
        "model": model,
        "seed": 7,
        "policy_kind": policy_kind,
        "policy_backend": policy_backend,
    }
    robot_toolkit = toolkit.RoboTwinToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )

    if policy_kind == "wam":
        model.reset.assert_called_once()
        expected = (EXPECTED_TOOLS - {"lingbot_act"}) | {"wam_act"}
        common = COMMON_TOOLS
    else:
        model.reset.assert_not_called()
        expected, common = EXPECTED_TOOLS, COMMON_TOOLS
    assert _tool_names(robot_toolkit) == expected
    assert _readonly_names(robot_toolkit) == common | {
        "view_env_state",
        "sample_world_xyz",
        "query_world_map",
    }
    assert len(dumped) == 1
    assert dumped[0]["log"] == {
        "command": {"action": "reset"},
        "result": {"actual_seed": 7, "success": True},
        "elapsed_s": 0.0,
    }
    primitive = FakeRoboTwinPrimitives.instances[0]
    assert primitive.kwargs["env"].wrapped is runtime_kwargs["env"]
    assert primitive.kwargs["env"].state is robot_toolkit.state
    assert primitive.status_calls == 1
    assert primitive.recording_started is True
    assert callable(primitive.kwargs["check_cancelled"])

    robot_toolkit.get_env_state = lambda *, command, result, elapsed_s: ToolResult(
        data=dict(result)
    )
    render = robot_toolkit.execute_tool("render", {})
    assert render.data == {"success": True}
    finish = robot_toolkit.execute_tool(
        "finish", {"status": "failure", "summary": "offline"}
    )
    assert finish.data.get("_finish", False) is True


CAMERAS = {
    "head": "head_camera",
    "left_wrist": "left_camera",
    "right_wrist": "right_camera",
}


class _Task:
    def __init__(self):
        self.take_action_cnt = 0
        self.step_lim = 200
        self.ep_num = 7
        self.eval_success = False
        self.success_at = None
        self.fail_at = None
        self.executed = []
        self.observation_reads = 0
        self.reset_count = 0
        self.lock = Lock()
        self.obs = {
            "observation": {
                name: {
                    "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                    "intrinsic_cv": np.eye(3),
                }
                for name in CAMERAS.values()
            }
        }
        self.robot = SimpleNamespace()
        for arm in ("left", "right"):
            for kind in ("arm_jointState", "arm_real_jointState"):
                setattr(
                    self.robot,
                    f"get_{arm}_{kind}",
                    lambda: [self.take_action_cnt] * 6 + [0.5],
                )
            for kind in ("ee_pose", "tcp_pose"):
                setattr(
                    self.robot,
                    f"get_{arm}_{kind}",
                    lambda: [self.take_action_cnt, 0, 0, 1, 0, 0, 0],
                )
            setattr(self.robot, f"get_{arm}_gripper_val", lambda: 0.5)

    def get_instruction(self):
        return "native instruction"

    def get_obs(self):
        assert self.lock.locked()
        self.observation_reads += 1
        return self.obs

    def take_action(self, action, *, action_type):
        assert self.lock.locked()
        self.executed.append((action.copy(), action_type))
        self.take_action_cnt += 1
        for camera in self.obs["observation"].values():
            camera["rgb"].fill(self.take_action_cnt)
        self.eval_success = self.take_action_cnt == self.success_at
        if self.take_action_cnt == self.fail_at:
            raise RuntimeError("native action failed")


@pytest.fixture
def facade(monkeypatch):
    pytest.importorskip("torch")
    for name, attributes in (
        ("rlinf.envs.sim.robotwin.robotwin_env", {"RoboTwinEnv": object}),
        ("robotwin.assets", {"validate_root": lambda *a: None}),
        ("robotwin.config", {"load_task_config": lambda *a: {}}),
    ):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            stub = ModuleType(name)
            stub.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, stub)
    for name in (
        "components.sim.robotwin.rlinf_env",
        "components.sim.robotwin.env_server",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("components.sim.robotwin.env_server")
    task = _Task()
    env = object.__new__(module.RoboTwinAgentEnv)
    slot = SimpleNamespace(task=task, lock=task.lock)
    env.venv = SimpleNamespace(envs=[slot])
    env.record_metrics = False
    env.center_crop = False
    env.center_and_crop = lambda image, **kw: np.array(image)
    env._extract_obs_image = lambda obs: obs
    env._get_camera = lambda *a: None

    def get_obs():
        assert not task.lock.locked()
        with task.lock:
            native = task.get_obs()
            return {
                "main_images": native["observation"]["head_camera"]["rgb"][None].copy()
            }

    def reset(**kwargs):
        task.reset_count += 1
        task.ep_num = kwargs.get("env_seeds", [task.ep_num])[0]
        observation = get_obs()
        with task.lock:
            info = {
                "robot_state": env._robot_state(slot),
                "episode_status": env._episode_status(slot),
            }
        return observation, info

    env.venv.get_obs = get_obs
    env.reset = reset
    yield module.RoboTwinEnvFacade(
        env, metadata={"seed": 7, "execution": {"chunk_step_all_frames": True}}
    )
    sys.modules.pop("components.sim.robotwin.env_server", None)
    sys.modules.pop("components.sim.robotwin.rlinf_env", None)


@pytest.mark.parametrize(
    ("transport", "all_frames", "stop"),
    [
        ("socket", True, "success"),
        ("http", False, "budget"),
    ],
)
def test_chunk_returns_only_executed_steps_with_distinct_observations(
    facade, make_server_and_client, transport, all_frames, stop
):
    task = facade._env.venv.envs[0].task
    if stop == "success":
        task.success_at = 3
    else:
        task.step_lim = 3
    commands = np.arange(80, dtype=np.float64).reshape(5, 16)
    with make_server_and_client(facade, transport) as rpc:
        client = RoboTwinEnvClient(rpc, expected_meta=facade.get_env_meta())
        first = client.step(np.zeros(14))
        assert "before_observation" not in first[4]
        assert task.executed[0][1] == "qpos"
        np.testing.assert_array_equal(task.executed[0][0], np.zeros(14))
        reads = task.observation_reads
        obs, rewards, terminated, truncated, info = client.chunk_step(
            commands, action_type="ee", return_all_frames=all_frames
        )
        assert info["executed_actions"] == 2
        assert info["requested_actions"] == 5
        assert "capture" not in info
        assert ("before_observation" in info) is all_frames
        np.testing.assert_array_equal(rewards, [0, float(stop == "success")])
        np.testing.assert_array_equal(terminated, [False, stop == "success"])
        np.testing.assert_array_equal(truncated, [False, stop == "budget"])
        assert client.terminated is (stop == "success")
        assert client.truncated is (stop == "budget")
        np.testing.assert_array_equal(
            client.last_obs["main_images"], np.full((2, 2, 3), 3)
        )
        np.testing.assert_array_equal(
            client.last_info["robot_state"]["qpos_target14"],
            [3] * 6 + [0.5] + [3] * 6 + [0.5],
        )
        assert task.observation_reads - reads == 1 + (
            info["executed_actions"] + 1 if all_frames else 0
        )
        if all_frames:
            assert len(obs["frames"]) == 2
    assert task.reset_count == 1
    assert len(task.executed) == 3
    for index, (action, action_type) in enumerate(task.executed[1:]):
        assert action_type == "ee"
        np.testing.assert_array_equal(action, commands[index])
        assert info["per_step"][index]["episode_status"]["take_action_cnt"] == index + 2
    if not all_frames:
        return
    observations = [info["before_observation"], *obs["frames"]]
    for count, observation in enumerate(observations, 1):
        assert observation["task_language"] == "native instruction"
        assert observation["robot_state"]["left_eef_pose"][0] == count
        for camera in observation["observation"].values():
            np.testing.assert_array_equal(camera["rgb"], np.full((2, 2, 3), count))
            np.testing.assert_array_equal(camera["intrinsic_cv"], np.eye(3))


def test_old_frame_format_is_rejected_before_reset(facade, make_server_and_client):
    expected_meta = env_runtime_contract(
        task_name="beat_block_hammer", task_config="demo_clean", seed=7
    )
    facade._metadata = deepcopy(expected_meta)
    facade._metadata["execution"].pop("chunk_step_frame_format")
    with make_server_and_client(facade, "socket") as rpc:
        with pytest.raises(AssertionError, match="chunk_step_frame_format"):
            RoboTwinEnvClient(rpc, expected_meta=expected_meta)
    task = facade._env.venv.envs[0].task
    assert task.reset_count == 0
    assert task.executed == []


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("step", {}),
        ("chunk_step", {"return_all_frames": False}),
        ("chunk_step", {"return_all_frames": True}),
    ],
)
def test_captured_call_preserves_return_shape_and_cache(
    facade, make_server_and_client, tmp_path, method, kwargs
):
    state = EnvState(tmp_path)
    state.start_task(instruction="native instruction", config=Payload("json", {}))
    planner = state.register_planner(backend="api")
    tool_id = state.register_tool_call(
        planner_id=planner, name="move", arguments=Payload("json", {})
    )
    with make_server_and_client(facade, "socket") as rpc:
        client = RoboTwinEnvClient(rpc, expected_meta=facade.get_env_meta())
        env = CapturingEnvClient(
            client, state, capture_call=partial(_capture_robotwin_call, client)
        )
        action_count = 1 if method == "step" else 2
        actions = np.arange(action_count * 14, dtype=np.float32).reshape(-1, 14)
        with ToolCallCapture(state, tool_id).bind():
            if method == "step":
                with pytest.raises(ValueError, match="must be a single action"):
                    env.step(np.zeros((2, 14)))
                assert facade._env.venv.envs[0].task.executed == []
            argument = "action" if method == "step" else "actions"
            result = getattr(env, method)(**{argument: actions}, **kwargs)
        assert isinstance(result, tuple) and len(result) == 5
        assert "before_observation" not in result[4]
        assert "before_observation" not in client.last_info
        assert (
            result[4]["executed_actions"]
            == len(state.action_records())
            == len(facade._env.venv.envs[0].task.executed)
            == action_count
        )
        if method == "step":
            assert isinstance(result[1], float)
            assert isinstance(result[2], bool)
            assert isinstance(result[3], bool)
        else:
            for signal in result[1:4]:
                assert signal.shape == (action_count,)
        if kwargs.get("return_all_frames"):
            assert len(result[0]["frames"]) == action_count
            assert result[0]["final"] is client.last_obs
        else:
            assert result[0] is client.last_obs
        for recorded, action in zip(state.action_records(), actions, strict=True):
            assert recorded.action.data.dtype == np.float64
            np.testing.assert_array_equal(recorded.action.data, action)


@pytest.mark.parametrize(
    "policy,backend,action_type,dim,history_length",
    [
        ("vla", "lingbot", "ee", 16, 0),
        ("wam", "fast-wam", "qpos", 14, 0),
        ("wam", "uniwam", "qpos", 14, 16),
    ],
)
def test_policy_capture_exports_only_executed_actions_with_their_inputs(
    facade,
    make_server_and_client,
    tmp_path,
    policy,
    backend,
    action_type,
    dim,
    history_length,
):
    state = EnvState(tmp_path)
    state.start_task(
        instruction="native instruction",
        config=Payload("test", {"arguments": {"robot_name": "robotwin"}}),
    )
    task = facade._env.venv.envs[0].task
    task.success_at = 3
    commands = np.arange(4 * dim, dtype=np.float64).reshape(4, dim)
    inputs = []

    def predict(obs):
        inputs.append(deepcopy(obs))
        return commands

    with make_server_and_client(facade, "socket") as rpc:
        client = RoboTwinEnvClient(rpc, expected_meta=facade.get_env_meta())
        env = CapturingEnvClient(
            client, state, capture_call=partial(_capture_robotwin_call, client)
        )
        primitives = RoboTwinPrimitives(
            env=env,
            model=SimpleNamespace(
                infer=predict,
                predict=predict,
                action_type=action_type,
                history_length=history_length,
            ),
            seed=7,
            check_cancelled=lambda: None,
            policy_kind=policy,
            policy_backend=backend,
        )
        toolkit = Toolkit(
            state=state,
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "memory"),
        )
        toolkit.get_env_state = lambda **kw: ToolResult(data={})
        name = "lingbot_act" if policy == "vla" else "wam_act"
        toolkit.add_tool(getattr(primitives, name))
        toolkit.add_tool(
            direct_action_tool(env.action_specs, primitives.execute_action)
        )
        for tool_name, args in (
            ("execute_action", {"values": [0.0] * 14, "action_type": "qpos"}),
            (name, {"prompt": "policy subtask"}),
        ):
            tool_id = state.register_tool_call(
                planner_id=None, name=tool_name, arguments=Payload("json", args)
            )
            with ToolCallCapture(state, tool_id).bind():
                result = toolkit.execute_tool(tool_name, args)
            assert not result.is_error, result.data
        assert client.terminated

    state.end_task(
        status="completed",
        stop_reason="finish",
        result=Payload("robotwin.result", {"environment_success": True}),
    )
    root = state.save_planner_trajectory()
    trajectory = next(iter_trajectories(root))
    direct, first, last = trajectory["actions"]
    (prediction,) = trajectory["predictions"]
    (model_input,) = inputs
    instruction = "policy subtask" if policy == "wam" else "native instruction"
    assert model_input["task_language"] == prediction["instruction"] == instruction
    if history_length:
        expected_history = np.array([[0] * 14, [1] * 14], dtype=np.float64)
        expected_history[:, [6, 13]] = 0.5
        np.testing.assert_array_equal(model_input["qpos_history"], expected_history)
        np.testing.assert_array_equal(client.qpos_history[:, 0], [0, 1, 2, 3])
    else:
        assert "qpos_history" not in model_input
    assert [a["source"] for a in (direct, first, last)] == ["direct", "vla", "vla"]
    assert prediction["action_ids"] == [first["action_id"], last["action_id"]]
    for action, command in zip((first, last), commands[:2], strict=True):
        assert action["action"]["format"] == f"robotwin.action.{action_type}"
        np.testing.assert_array_equal(
            read_array(root, action["action"]["data"]), command
        )
    before = first["before_observation"]["payload"]["data"]
    for name, camera in model_input["views"].items():
        np.testing.assert_array_equal(
            read_array(root, before["observation"][CAMERAS[name]]["rgb"]), camera["rgb"]
        )
    assert select_vla_segments(trajectory)["segments"] == [
        {"start_index": 1, "stop_index": 3, "instruction": instruction},
    ]


def test_failed_chunk_discards_its_steps_but_keeps_prior_calls(
    facade, make_server_and_client, tmp_path
):
    task = facade._env.venv.envs[0].task
    task.fail_at = 3
    state = EnvState(tmp_path)
    state.start_task(instruction="native instruction", config=Payload("json", {}))
    planner = state.register_planner(backend="api")
    tool_id = state.register_tool_call(
        planner_id=planner, name="move", arguments=Payload("json", {})
    )
    with make_server_and_client(facade, "socket") as rpc:
        client = RoboTwinEnvClient(rpc, expected_meta=facade.get_env_meta())
        env = CapturingEnvClient(
            client, state, capture_call=partial(_capture_robotwin_call, client)
        )
        with ToolCallCapture(state, tool_id).bind():
            env.step(np.zeros(14))
            with env.prediction("native instruction"):
                with pytest.raises(RpcError, match="native action failed"):
                    env.chunk_step(np.zeros((5, 16)), action_type="ee")
    assert len(task.executed) == 3
    assert len(state.action_records()) == 1
    assert state.prediction_records()[0].action_ids == []


@pytest.mark.parametrize("action_type,dim", [("qpos", 14), ("ee", 16)])
def test_wam_executes_selected_control_and_refreshes_observation(action_type, dim):
    status = {"eval_success": False, "step_lim": 20, "take_action_cnt": 0}
    env = Mock(
        terminated=False,
        truncated=False,
        last_info={
            "episode_status": status,
            "robot_state": {"qpos_target14": np.zeros(14)},
        },
    )
    env.get_task_language.return_value = "native task"
    env.render_camera.return_value = np.zeros((8, 8, 3), np.uint8)

    def step(actions, **kwargs):
        assert kwargs["action_type"] == action_type
        status["take_action_cnt"] += len(actions)
        env.last_info["robot_state"] = {
            "qpos_target14": np.full(14, status["take_action_cnt"])
        }
        return {}, 0, False, False, {**env.last_info, "executed_actions": len(actions)}

    env.chunk_step.side_effect = step
    env.reset.return_value = ({}, {})
    model = Mock(
        action_type=action_type,
        history_length=0,
        predict=Mock(return_value=np.zeros((3, dim))),
    )
    primitive = RoboTwinPrimitives(
        env=env, model=model, seed=0, check_cancelled=lambda: None, policy_kind="wam"
    )
    primitive.reset()
    model.reset.assert_called_once()
    assert primitive.wam_act("subtask").data["executed_steps"] == 3
    assert primitive.wam_act().data["executed_steps"] == 3
    calls = model.predict.call_args_list
    assert all("qpos_history" not in call.args[0] for call in calls)
    assert [call.args[0]["task_language"] for call in calls] == [
        "subtask",
        "native task",
    ]
    np.testing.assert_array_equal(
        calls[1].args[0]["robot_state"]["qpos_target14"], np.full(14, 3)
    )


def _move_to_robot(
    *,
    plan_status="Success",
    pose_bias=0.0,
    terminate_after=None,
    fail_after=None,
    check_cancelled=lambda: None,
):
    status = {"take_action_cnt": 0, "step_lim": 100, "eval_success": False}
    state = {
        "left_eef_pose": [0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
        "right_eef_pose": [0.1, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
        "qpos_target14": np.zeros(14),
    }
    env = Mock(
        terminated=False,
        truncated=False,
        last_info={"episode_status": status, "robot_state": state},
    )
    plans, actions = [], []

    def plan_arm_path(arm, target_pose):
        plans.append((arm, target_pose))
        if plan_status != "Success":
            return {"status": plan_status, "position": None}
        return {
            "status": "Success",
            "position": np.arange(1, 5)[:, None] * np.full(6, 0.1),
        }

    def step(action, *, action_type):
        assert action_type == "qpos"
        if len(actions) == fail_after:
            raise TimeoutError("native step timed out")
        actions.append(action.copy())
        status["take_action_cnt"] += 1
        arm, target = plans[-1]
        state["qpos_target14"] = action.copy()
        # A changed native target on the idle arm must carry into the next waypoint.
        idle_arm = slice(7, 14) if arm == "left" else slice(0, 7)
        state["qpos_target14"][idle_arm] += 0.01
        state[f"{arm}_gripper"] = action[6 if arm == "left" else 13]
        final = np.array(target, dtype=float)
        final[0] += pose_bias
        state[f"{arm}_eef_pose"] = final.tolist()
        if len(actions) == terminate_after:
            env.terminated = status["eval_success"] = True
        obs = {"main_images": np.full((2, 2, 3), len(actions), dtype=np.uint8)}
        return obs, 0.0, env.terminated, False, {**env.last_info, "executed_actions": 1}

    env.plan_arm_path.side_effect = plan_arm_path
    env.step.side_effect = step
    return RoboTwinPrimitives(env=env, seed=0, check_cancelled=check_cancelled), actions


@pytest.mark.parametrize(
    "arm,offset,idle", [("left", 0, slice(7, 14)), ("right", 7, slice(0, 7))]
)
def test_move_to_preserves_latest_inactive_arm_target(arm, offset, idle):
    prim, actions = _move_to_robot()
    result = prim.move_to(arm=arm, xyz=[0.2, -0.1, 0.6], gripper=0.4, substeps=4).data
    assert result["reached"] and result["move_status"] == "reached"
    assert result["orientation_error_rad"] == pytest.approx(0.0)
    assert result["executed_steps"] == prim.native_actions == len(actions) == 4
    for index, action in enumerate(actions):
        np.testing.assert_allclose(action[offset : offset + 6], (index + 1) * 0.1)
        assert action[offset + 6] == pytest.approx(0.4)
        np.testing.assert_allclose(action[idle], index * 0.01)


def test_move_to_and_set_gripper_count_each_native_action_once():
    prim, actions = _move_to_robot()
    prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6], substeps=1)
    result = prim.set_gripper(arm="left", val=0.5, steps=2).data
    assert result["executed_steps"] == 2
    assert prim.native_actions == len(actions) == 3


@pytest.mark.parametrize("name", ["set_gripper", "release"])
@pytest.mark.parametrize("error", [ToolCancelled, TimeoutError])
def test_gripper_counts_acknowledged_actions_on_interruption(name, error):
    def check_cancelled():
        if error is ToolCancelled and len(actions) == 3:
            raise ToolCancelled("cancelled after two gripper steps")

    prim, actions = _move_to_robot(
        check_cancelled=check_cancelled, fail_after=3 if error is TimeoutError else None
    )
    prim.start_recording()
    prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6], substeps=1)
    with pytest.raises(error):
        getattr(prim, name)(arm="left", val=1.0, steps=5)
    assert len(actions) == prim.recorded_frame_count() == 3
    assert prim.status()["native_actions"] == len(actions)


def test_move_to_counts_acknowledged_actions_on_cancellation():
    def cancel_after_two():
        if len(actions) >= 2:
            raise ToolCancelled("cancel after two waypoints")

    prim, actions = _move_to_robot(check_cancelled=cancel_after_two)
    prim.start_recording()
    with pytest.raises(ToolCancelled, match="cancel after two waypoints"):
        prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6], substeps=4)
    assert prim.native_actions == prim.recorded_frame_count() == len(actions) == 2


def test_move_to_stops_when_episode_ends():
    prim, actions = _move_to_robot(pose_bias=0.05, terminate_after=1)
    result = prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6], substeps=4).data
    assert result["executed_steps"] == prim.native_actions == len(actions) == 1
    assert result["stop_reason"] == "native_success"
    assert not result["reached"] and result["move_status"] == "episode_ended"


def test_move_to_sends_no_actions_on_planning_failure():
    prim, actions = _move_to_robot(plan_status="Failed")
    result = prim.move_to(arm="right", xyz=[5.0, 0.0, 0.0]).data
    assert not result["success"] and result["move_status"] == "plan_failed"
    assert not actions


def test_move_to_rejects_invalid_joint_updates_before_stepping():
    prim, actions = _move_to_robot()
    with pytest.raises(ValueError, match="gripper must be finite"):
        prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6], gripper=float("nan"))
    prim.env.last_info["robot_state"]["qpos_target14"] = np.zeros(10)
    with pytest.raises(ValueError, match="qpos_target14"):
        prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6])
    assert not actions


def test_move_to_refuses_to_step_a_terminal_episode():
    prim, actions = _move_to_robot()
    prim.env.terminated = True
    with pytest.raises(RuntimeError, match="terminal"):
        prim.move_to(arm="left", xyz=[0.2, -0.1, 0.6])
    assert not actions


@pytest.mark.parametrize(
    "wrong",
    [
        {"image_shape": [3, 2]},
        {"pixel_order": "xy"},
        {"coordinate_space": "left_wrist"},
    ],
)
def test_world_query_rejects_mismatched_view_spec(tmp_path, wrong):
    from robots.robotwin.tools import sample_world_xyz
    from rpent.session import EnvState

    state = EnvState(tmp_path)
    spec = {"image_shape": [2, 3], "pixel_order": "row_col", "coordinate_space": "head"}
    with state.record_step(
        state={
            "step_idx": 0,
            "artifacts": {"head": {}},
            "view_specs": {"head": {**spec, **wrong}},
        }
    ):
        state.save("head_world_xyz.npy", np.ones((2, 3, 3)))
    result = sample_world_xyz(state, view="head", pixels=[[0, 1]])
    assert result.is_error


@pytest.mark.parametrize(
    "invalid",
    [
        {"arm": "both", "gripper": 0.3},
        {"arm": "right"},
        {"arm": "left", "arm_qpos": [0] * 5},
        {"arm": "left", "arm_qpos": [0] * 5 + [np.nan]},
    ],
)
def test_qpos_validates_the_entire_batch_before_stepping(invalid):
    prim, actions = _move_to_robot()
    with pytest.raises(ValueError):
        prim.apply_qpos_updates([{"arm": "left", "gripper": 0.3}, invalid])
    assert not actions


def test_robotwin_keeps_finite_gripper_values_outside_the_yam_range():
    prim, actions = _move_to_robot()
    initial = prim.env.last_info["robot_state"]["qpos_target14"]
    prim.move_to(arm="right", xyz=[0.2, -0.1, 0.6], gripper=1.1, substeps=1)
    assert actions[0][13] == 1.1
    np.testing.assert_array_equal(initial, np.zeros(14))


def test_world_projection_preserves_unmasked_depth_and_gl_axes():
    meta = {
        "height": 1,
        "width": 3,
        "intrinsic_K": np.eye(3),
        "cam2world_gl": np.eye(4),
    }
    world = toolkit._world_from_depth(np.array([[0, -1, 2]]), meta)
    assert world.dtype == np.float32
    np.testing.assert_array_equal(world, [[[0, 0, 0], [-1, 0, 1], [4, 0, -2]]])


@pytest.mark.parametrize(
    "limit,success_at,expected", [(8, 2, 2), (3, None, 3), (3, 3, 3)]
)
def test_dense_arm_stops_at_native_boundary(facade, limit, success_at, expected):
    from robots.robotwin.rollout import ArmClient

    task = facade._env.venv.envs[0].task
    task.step_lim = limit
    task.check_success = lambda: task.take_action_cnt == success_at

    def dense(controls, *, save_freq):
        assert save_freq is None
        assert controls["right_arm"] is None
        assert controls["left_arm"]["velocity"].shape == (1, 6)
        task.executed.append(controls["left_arm"]["position"].copy())

    task.take_dense_action = dense
    client = ArmClient(facade._env, facade.get_env_meta())
    positions = np.arange(24, dtype=float).reshape(4, 6)
    assert (
        client.step_dense_arm("left", positions, np.zeros_like(positions)) == expected
    )
    assert task.take_action_cnt == expected
    np.testing.assert_array_equal(np.concatenate(task.executed), positions[:expected])
    assert client.terminated == (success_at is not None)
    assert client.truncated == (success_at is None)
    assert client.qpos_history.shape[0] == expected + 1
    assert client.step_dense_arm("left", positions, np.zeros_like(positions)) == 0
    assert task.take_action_cnt == expected


@pytest.mark.parametrize(
    "invalid", [np.zeros((65, 6)), np.zeros((2, 5)), np.full((1, 6), np.nan)]
)
def test_dense_arm_rejects_invalid_path_before_motion(facade, invalid):
    with pytest.raises(ValueError):
        facade._env.step_dense_arm("left", invalid, invalid)
    assert facade._env.venv.envs[0].task.take_action_cnt == 0


class _AlignedPose:
    """The test fixture uses parallel mounts, so only translations compose."""

    def __init__(self, p, q=(1, 0, 0, 0)):
        self.p, self.q = np.asarray(p), q

    def inv(self):
        return _AlignedPose(-self.p)

    def __mul__(self, other):
        return _AlignedPose(self.p + other.p, other.q)

    def to_transformation_matrix(self):
        matrix = np.eye(4)
        matrix[:3, 3] = self.p
        return matrix


@pytest.fixture
def r1_client(facade):
    from robots.robotwin.rollout import ArmClient

    def box(position, half):
        shape = SimpleNamespace(
            half_size=half, get_local_pose=lambda: _AlignedPose([0, 0, 0])
        )
        return SimpleNamespace(
            get_pose=lambda: _AlignedPose(position),
            get_collision_shapes=lambda: [shape],
        )

    task = facade._env.venv.envs[0].task
    robot = task.robot
    for arm, y, gap in (("left", 0.2, 0.03), ("right", -0.2, 0.02)):
        mount = box([0, y, 0], [0.01] * 3)
        mount.get_name = lambda: "mount"
        setattr(robot, arm + "_arm_joints", [SimpleNamespace(parent_link=mount)])
        setattr(robot, "get_" + arm + "_tcp_pose", lambda: [0, 0, 0.1, 1, 0, 0, 0])
        setattr(robot, "get_" + arm + "_ee_pose", lambda: [0, 0, 0, 1, 0, 0, 0])
        joints = [
            SimpleNamespace(child_link=box([0, dy, 0.1], [0.01] * 3))
            for dy in (-gap, gap)
        ]
        setattr(robot, arm + "_gripper", [(joint, 1, 0) for joint in joints])
        entity = SimpleNamespace(
            get_active_joints=lambda joints=joints: joints,
            get_qpos=lambda gap=gap: [gap, gap],
            get_links=lambda mount=mount: [mount],
        )
        setattr(robot, arm + "_entity", entity)
        setattr(robot, arm + "_gripper_scale", (0.0, 0.04))
    task.table = box([0, 0, -0.05], [0.5, 0.5, 0.05])
    return ArmClient(facade._env, facade.get_env_meta())


def test_missing_table_geometry_is_a_simulator_failure(facade, r1_client):
    from robots.robotwin.rollout import RoboTwinPrimitives

    table = facade._env.venv.envs[0].task.table
    table.get_name = lambda: "table"
    table.get_collision_shapes = lambda: []
    with pytest.raises(RuntimeError, match="collision geometry for table"):
        RoboTwinPrimitives(env=r1_client, check_cancelled=lambda: None)


def test_grasp_frame_from_mounted_links_and_box_contacts(facade, r1_client):
    from robots.robotwin.calibration import RobotwinFrame

    robot = facade._env.venv.envs[0].task.robot
    calibration = r1_client.coordinate_calibration()
    assert r1_client.measured_grippers() == {
        "left": {"opening": 0.75, "jaw_mm": 40.0},
        "right": {"opening": 0.5, "jaw_mm": 20.0},
    }
    frame = RobotwinFrame.from_calibration(calibration)
    assert frame.coordinates.table_height_m == 0
    for arm in ("left", "right"):
        offsets = calibration["pad_offsets_in_finger_m"][arm]
        np.testing.assert_allclose(offsets, [[0, 0.01, 0], [0, -0.01, 0]], atol=1e-12)
        tcp = getattr(robot, "get_" + arm + "_tcp_pose")()
        model = frame.model_pose(tcp, arm)
        target = frame.world_target(model["xyz"], model["orientation_rpy"], tcp, arm)
        np.testing.assert_allclose(target, tcp, atol=0.0002)


@pytest.mark.parametrize("velocity", [None, np.zeros((2, 6)), np.full((4, 6), np.nan)])
def test_invalid_arm_plan_does_not_move_or_end_episode(r1_client, velocity):
    from robots.robotwin.rollout import RoboTwinPrimitives

    r1_client.plan_arm_path = lambda *_: {
        "status": "Success",
        "position": np.zeros((4, 6)),
        "velocity": velocity,
    }
    r1_client.step_dense_arm = Mock(side_effect=AssertionError("invalid motion"))
    arms = RoboTwinPrimitives(env=r1_client, check_cancelled=lambda: None)
    result = arms.move_to("left", [0, 0, 0])
    assert result.data["reason"] == "plan_failed"
    assert not arms.ended and arms.env_steps == 0
    r1_client.step_dense_arm.assert_not_called()


@pytest.mark.parametrize("limit,steps", [(2, 2), (8, 8), (100, 34)])
def test_dense_motion_does_not_settle_beyond_native_limit(
    facade, r1_client, limit, steps
):
    from robots.robotwin.rollout import RoboTwinPrimitives as R1Arms

    task = facade._env.venv.envs[0].task
    task.step_lim = limit
    task.check_success = lambda: False
    task.take_dense_action = lambda *args, **kwargs: None
    client = r1_client
    path = np.zeros((4, 6))
    client.plan_arm_path = lambda *_: {
        "status": "Success",
        "position": path,
        "velocity": path,
    }

    def check_active():
        assert not client.truncated, "attempted motion after native truncation"

    arms = R1Arms(env=client, check_cancelled=check_active)
    result = arms.move_to("left", [0, 0, 0])
    assert result.data["status"] == "partial"
    assert task.take_action_cnt == arms.env_steps == result.data["env_steps"] == steps
    assert result.data["settling_steps"] == max(0, steps - len(path))
    assert arms.ended == client.truncated == (steps == limit)


@pytest.mark.parametrize("resolved", ["lift the red cup", None])
def test_r1_resets_once_and_reports_the_active_instruction(
    facade, monkeypatch, resolved
):
    from components.sim.robotwin import env_server
    from robots.robotwin import rollout as r1

    slot = facade._env.venv.envs[0]
    slot.args = {}
    task = slot.task
    task.get_info = lambda: {"object": "red cup"}
    task.set_instruction = lambda text: setattr(task, "instruction", text)
    task.get_instruction = lambda: task.instruction
    resolve = Mock(return_value=resolved)
    monkeypatch.setattr(r1, "resolve_robotwin_full_description", resolve)
    monkeypatch.setattr(env_server, "_evaluation_language", lambda *_: "published")
    meta = dict(facade.get_env_meta(), task_name="lift", task_config="demo_clean")
    client = r1.ArmClient(facade._env, meta)
    assert task.reset_count == 1
    resolve.assert_called_once_with("lift", task_info={"object": "red cup"}, seed=7)
    language = resolved or "published"
    assert client.get_task_language() == slot.args["instruction"] == language
    assert (
        client.last_reset_info["instruction"]
        == client.last_info["instruction"]
        == language
    )
    assert client.last_info["instruction_source"] == (
        "full_description" if resolved else "evaluation_seed_table"
    )


def test_r1_opens_a_warm_task_and_inverts_camera_extrinsics(
    facade, r1_client, monkeypatch
):
    from components.sim.robotwin import env_server
    from robots.robotwin import rollout as r1
    from rpent.components.env.scene import SceneCache

    env = facade._env
    slot = env.venv.envs[0]
    slot.args = {}
    slot.task.set_instruction = lambda text: setattr(slot.task, "instruction", text)

    monkeypatch.setitem(sys.modules, "robotwin.envs.lift", SimpleNamespace(lift=_Task))
    monkeypatch.setitem(sys.modules, "robotwin.envs.utils", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robotwin.envs.unknown", None)
    monkeypatch.setattr(env_server, "make_env", Mock(return_value=env))
    monkeypatch.setattr(env_server, "_evaluation_language", lambda *_: "move the cup")
    monkeypatch.setattr(
        r1, "resolve_robotwin_full_description", lambda *a, **kw: "move the cup"
    )
    transform = np.eye(4)
    transform[0, 3] = 0.5
    image = np.zeros((1, 2, 3), np.uint8)
    camera = (
        (image, np.array([0, 0.25]).reshape(1, 2, 1)),
        {"extrinsic_cv": transform[:3], "intrinsic_K": np.eye(3)},
    )
    env.render_cameras = lambda cameras, depth: dict.fromkeys(cameras, camera)
    from contextlib import nullcontext

    env.episode_cameras = lambda *, fast: nullcontext()
    env.close = Mock()
    cache = SceneCache()
    try:
        for seed in (7, 8):
            with r1.open_episode(
                {"task_name": "lift", "seed": seed}, assets_path="/assets", cache=cache
            ) as kit:
                assert kit.init_state_id == seed
                assert slot.task.ep_num == seed
                assert len(kit.initial_observation().images) == len(kit.adapter.cameras)
                for rgb, depth, meta in kit.adapter.capture_all().values():
                    np.testing.assert_equal(depth, [[np.nan, 0.25]])
                    assert meta["extrinsic_cam2world"][0][3] == -0.5
            for name in ("unknown", "utils"):
                with (
                    pytest.raises(ValueError, match="Unknown RoboTwin task"),
                    r1.open_episode(
                        {"task_name": name, "seed": 0},
                        assets_path="/assets",
                        cache=cache,
                    ),
                ):
                    pytest.fail("invalid task reached the simulator")
            env.close.assert_not_called()
        env_server.make_env.assert_called_once()
        env.cfg = env_server.make_env.call_args.kwargs
        assert env.cfg["cpu_bookkeeping"] and env.device.type == "cpu"
    finally:
        cache.close()
    env.close.assert_called_once_with()


def test_r1_defers_only_unrequested_observations(facade, monkeypatch):
    from robots.robotwin.rollout import ArmClient

    env = facade._env
    task = env.venv.envs[0].task
    capture_reset = env.reset
    del env.reset  # Exercise the agent reset with only the simulator substituted.
    env.cfg = {}
    env._reset_count = 0
    env._is_start = True
    env.venv.reset = Mock()
    env._reset_metrics = Mock()
    client = ArmClient(env, facade.get_env_meta())
    env.venv.reset.assert_called_once_with(env_idx=[0], env_seeds=[7])
    env._reset_metrics.assert_called_once_with([0])
    assert env._reset_count == 1 and not env._is_start
    actions = np.zeros((2, 14))
    client.chunk_step(actions)
    assert not task.observation_reads
    assert len(client.qpos_history) == 3
    assert client.last_info["executed_actions"] == 2
    obs, *_ = client.chunk_step(actions, return_all_frames=True)
    assert len(obs["frames"]) == 2
    assert "main_images" in obs["final"]
    assert task.observation_reads == 4

    # Standard RoboTwinEnvFacade(render_obs=True) renders on reset and step,
    # while ArmClient always keeps render_obs=False and renders via render_cameras().
    from components.sim.robotwin.env_server import RoboTwinEnvFacade

    monkeypatch.setattr(env, "reset", capture_reset)
    rendered = RoboTwinEnvFacade(env, metadata=facade.get_env_meta(), render_obs=True)
    reset_obs, _ = rendered.reset()
    assert "main_images" in reset_obs
    step_obs, *_ = rendered.chunk_step(actions)
    assert "main_images" in step_obs
    assert task.observation_reads == 6


@pytest.mark.parametrize(
    "lights,video,updates,reads",
    [(False, None, 0, 0), (True, None, 1, 0), (False, "record", 1, 1)],
)
def test_r1_restores_native_rendering_after_action_failure(
    facade, lights, video, updates, reads
):
    from robots.robotwin.rollout import ArmClient

    task = facade._env.venv.envs[0].task
    task.crazy_random_light = lights
    task.eval_video_path = video
    update = task._update_render = Mock()
    client = ArmClient(facade._env, facade.get_env_meta())
    before = task.observation_reads

    def fail(*a, **kw):
        task._update_render()
        task.get_obs()
        raise RuntimeError("native failure")

    task.take_action = fail
    with pytest.raises(RuntimeError, match="native failure"):
        client.chunk_step(np.zeros((1, 14)))
    assert (update.call_count, task.observation_reads - before) == (updates, reads)
    assert task._update_render is update and "get_obs" not in vars(task)
    assert not task.lock.locked()


def test_failed_plan_uses_the_measured_base_and_needs_no_waypoints(facade, r1_client):
    robot = facade._env.venv.envs[0].task.robot
    robot.left_planner = SimpleNamespace(
        robot_config={"robot_cfg": {"kinematics": {"base_link": "mount"}}},
        robot_origion_pose=_AlignedPose([1, 0, 0]),
        frame_bias=[0.1, 0.1, 0],
    )
    robot.left_plan_path = Mock(
        return_value={"status": "Failed", "position": "unavailable"}
    )
    plan = r1_client.plan_arm_path("left", [0.1, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(
        robot.left_plan_path.call_args.args[0], [1, -0.3, 0, 1, 0, 0, 0]
    )
    assert plan["status"] == "Failed" and plan["position"] is None


def test_r1_partial_motion_without_a_terminal_signal_stops_the_path(r1_client):
    from robots.robotwin.rollout import RoboTwinPrimitives

    client = r1_client
    client.step_dense_arm = Mock(return_value=3)
    arms = RoboTwinPrimitives(env=client, check_cancelled=lambda: None)
    path = np.zeros((65, 6))
    client.plan_arm_path = lambda *_: {
        "status": "Success",
        "position": path,
        "velocity": path,
    }
    with pytest.raises(RuntimeError, match="Invalid dense motion"):
        arms.move_to("left", [0, 0, 0])
    client.step_dense_arm.assert_called_once()


def test_r1_batch_reads_only_selected_cameras(facade):
    env = facade._env
    task = env.venv.envs[0].task
    task._update_render = Mock()
    rgb = np.ones((1, 1, 4))
    cams = {name: Mock() for name in ("head", "left_wrist", "right_wrist")}
    for cam in cams.values():
        cam.get_picture.return_value = rgb
        cam.get_width.return_value = cam.get_height.return_value = 1
    env._get_camera = lambda slot, name: cams[name]
    frames = env.render_cameras(("head", "left_wrist"))
    task._update_render.assert_called_once()
    assert tuple(frames) == ("head", "left_wrist")
    cams["right_wrist"].take_picture.assert_not_called()


@pytest.mark.parametrize("fast, fail", [(True, False), (False, False), (True, True)])
def test_r1_camera_setup_is_local_to_one_reset(facade, monkeypatch, fast, fail):
    env = facade._env
    task = env.venv.envs[0].task
    render = SimpleNamespace(shader="rt")
    render.get_camera_shader_dir = lambda: render.shader
    render.set_camera_shader_dir = lambda value: setattr(render, "shader", value)
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(render=render))
    head, left, right = [SimpleNamespace(near=0.1) for _ in range(3)]
    cameras = SimpleNamespace(
        left_camera=left,
        right_camera=right,
        static_camera_name=["front", "head_camera"],
        static_camera_list=[object(), head],
        static_camera_config=["front", "head"],
    )

    def load_camera(**kwargs):
        assert kwargs == {"seed": 7}
        assert render.shader == ("default" if fast else "rt")
        if fail:
            raise RuntimeError("load failed")
        task.cameras = cameras

    task.load_camera = load_camera
    if fail:
        with (
            pytest.raises(RuntimeError, match="load failed"),
            env.episode_cameras(fast=fast),
        ):
            task.load_camera(seed=7)
    else:
        with env.episode_cameras(fast=fast):
            task.load_camera(seed=7)
        assert cameras.static_camera_list == [head] and cameras.head_camera_id == 0
        assert cameras.static_camera_config == ["head"]
        assert head.near == 0.1
        assert left.near == right.near == (0.01 if fast else 0.1)
    assert task.load_camera is load_camera
    assert render.shader == "rt"


def test_scene_close_preserves_other_scenes_and_default_server_teardown(facade):
    env = facade._env
    env.offload = Mock()
    env.close()
    env.offload.assert_called_once_with(clear_cache=False)
    env.offload.reset_mock()
    facade.close()
    env.offload.assert_called_once_with(clear_cache=True)


def test_dense_arm_failure_invalidates_motion_history(facade):
    from robots.robotwin.rollout import ArmClient

    env = facade._env
    client = ArmClient(env, facade.get_env_meta())
    env.venv.envs[0].task.take_dense_action = Mock(
        side_effect=RuntimeError("motion failed")
    )
    with pytest.raises(RuntimeError, match="motion failed"):
        client.step_dense_arm("right", np.zeros((1, 6)), np.zeros((1, 6)))
    with pytest.raises(RuntimeError, match="history is unavailable"):
        _ = client.qpos_history


def test_r1_reports_which_arm_executed_each_action(r1_client):
    from components.tools.rollout.toolkit import RolloutToolkit
    from robots.robotwin.rollout import RoboTwinPrimitives

    client = r1_client
    sides = ("left", "right")
    kit = RolloutToolkit(
        adapter=RoboTwinPrimitives,
        instructions="test",
        runtime_kwargs={"env": client},
    )
    try:
        actions = [
            {"action": "set_gripper", "arm": arm, "opening": 0.5} for arm in sides
        ]
        result = kit.execute_tool("execute_actions", {"actions": actions})
        assert [item["arm"] for item in result.data["results"]] == list(sides)
    finally:
        kit.close()


@pytest.mark.parametrize(
    "method,kind,value",
    [
        ("step", "ee", np.zeros(14)),
        ("step", "qpos", np.full(14, np.nan)),
        ("chunk_step", "ee", np.zeros((0, 16))),
        ("chunk_step", "qpos", np.full((2, 14), np.inf)),
        ("chunk_step", "other", np.zeros((1, 16))),
    ],
)
def test_invalid_targets_never_reach_the_native_task(facade, method, kind, value):
    from rpent.utils.rpc import LocalRpcClient

    client = RoboTwinEnvClient(
        LocalRpcClient(facade), expected_meta=facade.get_env_meta()
    )
    for endpoint in (client, facade, facade._env):
        with pytest.raises(ValueError):
            getattr(endpoint, method)(value, action_type=kind)
    assert not facade._env.venv.envs[0].task.executed
    assert len(client.qpos_history) == 1


def test_rpc_preserves_distinct_single_and_chunk_layouts(facade):
    with pytest.raises(ValueError):
        facade.step(np.zeros((1, 14)))
    with pytest.raises(ValueError):
        facade.chunk_step(np.zeros(14))
    assert not facade._env.venv.envs[0].task.executed
