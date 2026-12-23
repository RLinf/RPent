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

"""DROID motion RPC boundaries and native environment lifecycle."""

from __future__ import annotations

import sys
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from robots.robolab import env_server
from robots.robolab.env_client import RoboLabEnvClient
from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer


def test_http_ack_pairs_native_observation_and_pose(plant):
    facade = env_server.RoboLabEnvFacade(plant, plant.meta)
    with HttpRpcServer(("127.0.0.1", 0), facade._dispatch) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            with HttpRpcClient(f"http://127.0.0.1:{server.server_port}") as rpc:
                env = RoboLabEnvClient(rpc, expected_meta=plant.meta)
                initial = env.motion_state()
                plan = env.solve_ik(
                    [0.03, 0, 0.3], [0, 1, 0, 0], expected_state_id=initial["state_id"]
                )
                assert not plant.actions
                result = env.apply_joint_target(
                    [*plan["joint_positions_rad"], 1], state=initial
                )
                assert result["accepted"] and result["executed_steps"] == 1
                assert env.motion_state()["control_steps"] == 1
                assert env.last_info == result["state"]["task_status"]
                assert env.last_obs["states"][0] == pytest.approx(0.03)
                assert env.last_obs["main_images"][0, 0, 0] == 1
        finally:
            server.shutdown()
            thread.join()


def test_replay_after_step_and_reset_cannot_write(plant):
    env = plant.connect()
    initial = env.motion_state()
    action = [*plant.joints, 0]
    env.step(action)
    assert env.motion_state()["control_steps"] == 1
    for reset in (False, True):
        if reset:
            env.reset()
            assert env.motion_state()["episode_id"] != initial["episode_id"]
        stale = plant.facade.apply_joint_target(
            action, expected_state_id=initial["state_id"]
        )
        assert not stale["accepted"] and stale["reason"] == "stale_state"
        assert stale["executed_steps"] == 0 and len(plant.actions) == int(not reset)


@pytest.mark.parametrize(
    "values", [[3.0] * 7 + [1], [0] * 7 + [0.5], [0] * 6, [float("nan")] * 8]
)
def test_reject_invalid_joint_command_before_native_step(plant, values):
    env = plant.connect()
    reply = env.apply_joint_target(values, state=env.motion_state())
    assert not reply["accepted"] and reply["executed_steps"] == 0
    assert not plant.actions and env.motion_state()["control_steps"] == 0


@pytest.mark.parametrize(
    "fault", ["timeout", "count", "episode", "observation", "image"]
)
@pytest.mark.parametrize(
    ("tool", "args"),
    [("move_delta", {"dxyz": [0.03, 0, 0]}), ("set_gripper", {"gripper": 1})],
)
def test_unknown_write_requires_reset_before_any_further_motion(
    toolkit, plant, monkeypatch, fault, tool, args
):
    call = plant.call

    def corrupt(method, *args, **kwargs):
        reply = call(method, *args, **kwargs)
        if method == "env.apply_joint_target" and len(plant.actions) == 2:
            if fault == "timeout":
                raise TimeoutError("lost reply")
            if fault == "count":
                reply["executed_steps"] = 0
            if fault == "episode":
                reply["state"]["episode_id"] = "other"
            if fault == "observation":
                del reply["obs"]
            if fault == "image":
                del reply["obs"]["wrist_images"]
        return reply

    monkeypatch.setattr(plant, "call", corrupt)
    result = toolkit.execute_tool(tool, args)
    assert result.execution_uncertain and result.data["steps_used"] == 1
    assert "state_capture_error" in result.data
    assert len(plant.actions) == 2 and len(toolkit.state.records()) == 1
    assert toolkit.execute_tool("view_env_state", {}).data["step"] == 0
    env = toolkit.env
    for write, values in [(env.step, np.zeros(8)), (env.chunk_step, np.zeros((1, 8)))]:
        with pytest.raises(RuntimeError, match="reset required"):
            write(values)
    assert len(plant.actions) == 2
    env.reset()
    assert toolkit.execute_tool("move_delta", {"dxyz": [0, 0, 0.01]}).data[
        "tool_result"
    ]["ok"]


def test_state_change_before_solve_never_records_mixed_snapshot(toolkit, plant):
    plant.step(np.asarray([[*plant.joints, 0]]))
    result = toolkit.execute_tool("move_delta", {"dxyz": [0, 0, 0.01]})
    assert result.data["stop_reason"] == "stale_state"
    assert "env.apply_joint_target" not in plant.calls
    assert len(toolkit.state.records()) == 1


def test_unknown_motion_protocol_is_not_a_legacy_endpoint(plant, monkeypatch):
    call = plant.call

    def changed(method, *args, **kwargs):
        result = call(method, *args, **kwargs)
        if method == "env.reset":
            result["_rpent_droid_motion"] = 2
        return result

    monkeypatch.setattr(plant, "call", changed)
    with pytest.raises(ValueError, match="protocol"):
        plant.connect()


def test_native_step_config(monkeypatch, tmp_path):
    pytest.importorskip("omegaconf")
    monkeypatch.setitem(
        sys.modules,
        "robots.robolab.rlinf_env",
        SimpleNamespace(DroidRoboLabEnv=SimpleNamespace),
    )
    env = env_server.make_env("BananaInBowlTask", 0, "cuda:0", str(tmp_path))
    assert env.num_envs == 1
    assert not env.cfg.video_cfg.save_video
    assert not env.cfg.auto_reset and env.cfg.max_episode_steps is None
    assert "native_step_limit" not in env.cfg.init_params


@pytest.mark.parametrize("borrowed", [True, False])
def test_startup_failure_releases_only_owned_ray(monkeypatch, tmp_path, borrowed):
    events = []
    ray = SimpleNamespace(
        is_initialized=lambda: borrowed,
        init=lambda **kwargs: events.append("init"),
        shutdown=lambda: events.append("shutdown"),
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "env_server",
            "--task",
            "BananaInBowlTask",
            "--port",
            "1234",
            "--output-dir",
            str(tmp_path),
        ],
    )

    def fail(*args):
        raise RuntimeError("actor failed")

    monkeypatch.setattr(env_server, "make_env", fail)
    with pytest.raises(RuntimeError, match="actor failed"):
        env_server.main()
    assert events == ([] if borrowed else ["init", "shutdown"])


@pytest.mark.parametrize(
    ("tool", "args", "steps"),
    [("move_delta", {"dxyz": [0, 0, 0.01]}, 0), ("set_gripper", {"gripper": 1}, 4)],
)
def test_state_change_after_ik_rejects_write(
    plant, make_toolkit, monkeypatch, tool, args, steps
):
    plant.finger_angles = [0.0]
    toolkit = make_toolkit()
    call = plant.call

    def advance_after_solve(method, *args, **kwargs):
        reply = call(method, *args, **kwargs)
        if method == "env.solve_ik":
            plant.step(np.array([[*plant.joints, 0]]))
        return reply

    monkeypatch.setattr(plant, "call", advance_after_solve)
    result = toolkit.execute_tool(tool, args)
    assert result.data["stop_reason"] == "stale_state"
    assert result.data["steps_used"] == steps
    assert len(plant.actions) == steps + 1 and len(toolkit.state.records()) == 1
    if tool == "set_gripper":
        assert result.data["retract_count"] == 0 and result.data["step_budget"] == 25
