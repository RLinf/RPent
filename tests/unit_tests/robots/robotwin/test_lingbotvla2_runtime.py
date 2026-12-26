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


"""LingBot-VLA 2.0 deployment and RoboTwin's EEF16 execution path."""

import sys
from argparse import ArgumentParser
from contextlib import closing
from threading import Event, Thread
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from components.models.lingbot.client import LingBotVLAClient, LingBotWebSocketTransport
from components.models.lingbot.contracts import vla_runtime_contract
from components.models.lingbotvla2.contracts import robotwin_runtime_contract
from robots.robotwin import robot_spec
from robots.robotwin.primitives import RoboTwinPrimitives
from rpent.components.models.backends import select_am
from rpent.components.models.platforms import ROBOTWIN_QPOS
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.config import get_repo_root
from rpent.utils.daemon import ProcessDaemon


def _args(*extra):
    parser = ArgumentParser()
    robot_spec.get_robot_spec().add_cli_args(parser, False)
    parser.set_defaults(output_dir=None, memory_dir=None)
    return parser.parse_args(
        ["--task-name", "beat_block_hammer", "--seed", "7", *extra]
    )


def test_v2_uses_the_same_ee_workflow_as_default_lingbot(monkeypatch):
    monkeypatch.setenv("LINGBOT_MODEL_PATH", "/v1")
    spec = robot_spec.get_robot_spec()
    default = _args()
    assert select_am(default, "robotwin").backend == "lingbot"
    args = _args("--am-backend", "lingbotvla2", "--am-endpoint", "ws://worker:8116")
    config = spec.parse_config(args)
    assert config.task_desc["policy_name"] == "lingbotvla2_robotwin_eef"
    assert config.task_desc["action_layout"] == "eef16"
    assert "lingbot_act" in spec.resolve_dashboard(args)["primitives"]
    for variant in ("system", "user"):
        prompt = spec.prompts.render(variant, variables=config.prompt_vars)
        assert prompt == spec.prompts.render(
            variant, variables=spec.parse_config(default).prompt_vars
        )
    assert "lingbot_act" in spec.prompts.render("system", variables=config.prompt_vars)


def test_v2_local_options_are_exclusive_to_local_v2():
    option = ("--lingbotvla2-norm-path", "/stats.json")
    for extra in (
        (),
        ("--am-backend", "lingbotvla2", "--am-endpoint", "ws://worker:8116"),
    ):
        with pytest.raises(ValueError, match="lingbotvla2-norm-path"):
            select_am(_args(*extra, *option), "robotwin")


def test_v2_local_checkpoint_only_needs_the_model_interpreter(monkeypatch, tmp_path):
    checkpoint = tmp_path / "hf_ckpt"
    checkpoint.mkdir()
    monkeypatch.delenv("LINGBOTVLA2_NORM_PATH", raising=False)
    monkeypatch.delenv("LINGBOTVLA2_ROBOT_CONFIG", raising=False)
    options = ("--am-backend", "lingbotvla2", "--am-checkpoint", str(checkpoint))
    with pytest.raises(ValueError, match="--am-python"):
        select_am(_args(*options), "robotwin")

    args = _args(*options, "--am-python", sys.executable)
    am = select_am(args, "robotwin")
    assert am.checkpoint == str(checkpoint)
    assert am.root == get_repo_root()
    assert am.model_arguments == ()


def test_v2_norm_option_takes_precedence_over_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("LINGBOTVLA2_ROBOT_CONFIG", raising=False)
    monkeypatch.setenv("LINGBOTVLA2_NORM_PATH", str(tmp_path / "missing.json"))
    stats = tmp_path / "custom.json"
    stats.touch()
    args = _args(
        "--am-backend",
        "lingbotvla2",
        "--am-checkpoint",
        str(tmp_path),
        "--am-python",
        sys.executable,
        "--lingbotvla2-norm-path",
        str(stats),
    )
    assert select_am(args, "robotwin").model_arguments == ("--norm-path", str(stats))


@pytest.mark.parametrize("custom_config", [False, True])
def test_v2_worker_launch_and_owned_environment_rollback(
    monkeypatch, tmp_path, custom_config
):
    checkpoint = tmp_path / "hf_ckpt"
    checkpoint.mkdir()
    stats = tmp_path / "norm.json"
    config = tmp_path / "eef.yaml"
    stats.touch()
    config.touch()
    monkeypatch.setenv("LINGBOT_MODEL_PATH", "/v1")
    monkeypatch.delenv("LINGBOTVLA2_MODEL_PATH", raising=False)
    monkeypatch.delenv("LINGBOTVLA2_ROBOT_CONFIG", raising=False)
    monkeypatch.setenv("LINGBOTVLA2_NORM_PATH", str(stats))
    extra = ("--lingbotvla2-robot-config", str(config)) if custom_config else ()
    args = _args(
        "--am-backend",
        "lingbotvla2",
        "--am-root",
        str(tmp_path),
        "--am-python",
        sys.executable,
        "--am-cuda-device",
        "2",
        *extra,
    )
    with pytest.raises(ValueError, match="LINGBOTVLA2_MODEL_PATH"):
        select_am(args, "robotwin")
    monkeypatch.setenv("LINGBOTVLA2_MODEL_PATH", str(checkpoint))
    stopped = []
    env = SimpleNamespace(stop=lambda: stopped.append("env"))
    monkeypatch.setattr(robot_spec, "_spawn_env_server", lambda *a: (env, object()))

    def fail_start(worker):
        assert worker.cwd == str(tmp_path.resolve())
        assert worker.subprocess_env["CUDA_VISIBLE_DEVICES"] == "2"
        assert worker.cmd[:3] == [
            sys.executable,
            "-m",
            "components.models.lingbotvla2.server",
        ]
        for key, value in (
            ("--model-path", checkpoint),
            ("--norm-path", stats),
            ("--use-length", 50),
        ):
            assert worker.cmd[worker.cmd.index(key) + 1] == str(value)
        if custom_config:
            assert worker.cmd[worker.cmd.index("--robot-config") + 1] == str(config)
        else:
            assert "--robot-config" not in worker.cmd
        assert {"--robotwin-eef", "--parent-watch"} <= set(worker.cmd)
        raise OSError("worker launch failed")

    monkeypatch.setattr(ProcessDaemon, "start", fail_start)
    with pytest.raises(RuntimeError, match="worker launch failed"):
        robot_spec.get_robot_spec().init_runtime(
            args, tmp_path, NullDashboardEventSink(), None
        )
    assert stopped == ["env"]


def test_external_v2_rejects_http_before_waiting_for_server(monkeypatch, tmp_path):
    def unexpected_wait(*args, **kwargs):
        pytest.fail("HTTP endpoint reached WebSocket readiness check")

    monkeypatch.setattr("websockets.sync.client.connect", unexpected_wait)
    args = _args("--am-backend", "lingbotvla2", "--am-endpoint", "http://worker:8116")
    with pytest.raises(RuntimeError, match="ws://"):
        robot_spec.get_robot_spec().init_runtime(
            args, tmp_path, NullDashboardEventSink(), {"vla"}
        )


def test_default_lingbot_keeps_legacy_endpoint_and_tcp_probe(monkeypatch, tmp_path):
    probes = []

    def wait(host, port, daemon, *, timeout_s):
        probes.append((host, port, daemon))

    monkeypatch.setattr(robot_spec, "_wait_for_tcp", wait)
    monkeypatch.setattr(
        LingBotWebSocketTransport,
        "get_server_metadata",
        lambda self: vla_runtime_contract(),
    )
    owned, runtime = robot_spec.get_robot_spec().init_runtime(
        _args("--am-endpoint", "http://worker:8116"),
        tmp_path,
        NullDashboardEventSink(),
        {"vla"},
    )
    assert owned == []
    assert probes == [("worker", 8116, None)]
    assert isinstance(runtime["model"], LingBotVLAClient)


def _wire_array(array):
    return {
        b"__ndarray__": True,
        b"data": array.tobytes(),
        b"dtype": array.dtype.str,
        b"shape": list(array.shape),
    }


@pytest.fixture
def websocket():
    from websockets.sync.server import serve

    worker = SimpleNamespace(
        metadata=robotwin_runtime_contract(),
        actions=np.arange(50 * 16, dtype=np.float32).reshape(50, 16),
        requests=[],
        closed=Event(),
    )

    def handle(connection):
        connection.send(msgpack.packb(worker.metadata))
        for request in connection:
            worker.requests.append(msgpack.unpackb(request))
            connection.send(
                msgpack.packb(
                    {
                        "action": _wire_array(worker.actions),
                        "server_timing": {"infer_ms": 1},
                    }
                )
            )
        worker.closed.set()

    with serve(handle, "127.0.0.1", 0) as server:
        host, port = server.socket.getsockname()
        worker.address = f"{host}:{port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield worker
    thread.join(timeout=2)


def test_external_v2_rejects_joint_control(websocket, tmp_path):
    websocket.metadata["control"] = ROBOTWIN_QPOS
    args = _args("--am-backend", "lingbotvla2", "--am-endpoint", websocket.address)
    with pytest.raises(RuntimeError, match="qpos"):
        robot_spec.get_robot_spec().init_runtime(
            args, tmp_path, NullDashboardEventSink(), {"vla"}
        )
    assert websocket.closed.wait(2)
    assert websocket.requests == []


def test_lingbot_act_sends_ee_observation_and_executes_v2_chunk(websocket, tmp_path):
    cameras = {
        role: np.full((2, 3, 3), i, dtype=np.uint8)
        for i, role in enumerate(("head", "left_wrist", "right_wrist"))
    }

    info = {
        "episode_status": {
            "take_action_cnt": 0,
            "step_lim": 100,
            "eval_success": False,
        },
        "robot_state": {
            "left_eef_pose": np.arange(7),
            "left_gripper": 7,
            "right_eef_pose": np.arange(8, 15),
            "right_gripper": 15,
            "qpos_target14": np.zeros(14),
        },
    }

    def chunk_step(chunk, *, action_type, return_all_frames):
        assert action_type == "ee"
        np.testing.assert_array_equal(chunk, websocket.actions)
        return {}, None, None, None, {**info, "executed_actions": len(chunk)}

    env = SimpleNamespace(
        last_info=info,
        get_task_language=lambda: "native instruction",
        render_camera=cameras.__getitem__,
        chunk_step=chunk_step,
    )
    args = _args(
        "--am-backend", "lingbotvla2", "--am-endpoint", f"ws://{websocket.address}"
    )
    owned, runtime = robot_spec.get_robot_spec().init_runtime(
        args, tmp_path, NullDashboardEventSink(), {"vla"}
    )
    with closing(runtime["model"]):
        assert owned == []
        assert runtime["policy_backend"] == "lingbotvla2"
        assert runtime["policy_kind"] == "vla"
        primitives = RoboTwinPrimitives(
            env=env, seed=7, check_cancelled=lambda: None, **runtime
        )
        result = primitives.lingbot_act(chunks=1, prompt="planner suggestion")
        assert result.data["executed_steps"] == 50
        assert result.data["agent_prompt_ignored"]
    assert websocket.closed.wait(2)
    (payload,) = websocket.requests
    assert payload == {
        "task": "native instruction",
        "observation.state": _wire_array(np.arange(16, dtype=np.float32)),
        "observation.images.cam_high": _wire_array(cameras["head"]),
        "observation.images.cam_left_wrist": _wire_array(cameras["left_wrist"]),
        "observation.images.cam_right_wrist": _wire_array(cameras["right_wrist"]),
    }
