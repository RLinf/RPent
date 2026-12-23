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

"""DROID motion acknowledgements, state identity and service ownership."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robots.robolab import env_server
from robots.robolab.env_client import RoboLabEnvClient


def test_http_step_pairs_pose_and_observation_and_rejects_replay(
    plant, make_server_and_client
):
    facade = env_server.RoboLabEnvFacade(plant, plant.meta)
    with make_server_and_client(facade, "http") as rpc:
        env = RoboLabEnvClient(rpc, expected_meta=plant.meta)
        initial = env.motion_state()
        plan = env.solve_ik(
            [0.03, 0, 0.3], [0, 1, 0, 0], expected_state_id=initial["state_id"]
        )
        assert not plant.actions
        action = [*plan["joint_positions_rad"], 1]
        reply = env.apply_joint_target(action, state=initial)
        assert reply["accepted"] and reply["executed_steps"] == 1
        assert env.motion_state()["control_steps"] == 1
        assert env.last_obs["main_images"][0, 0, 0] == 1
        assert env.last_obs["states"][0] == pytest.approx(0.03)
        assert env.last_info == reply["state"]["task_status"]

        env.reset()
        stale = env.apply_joint_target(action, state=initial)
        assert not stale["accepted"] and stale["reason"] == "stale_state"
        assert stale["executed_steps"] == 0 and not plant.actions


@pytest.mark.parametrize(
    "values", [[3.0] * 7 + [1], [0] * 7 + [0.5], [float("nan")] * 8]
)
def test_invalid_joint_targets_do_not_step(plant, values):
    env = plant.connect()
    reply = env.apply_joint_target(values, state=env.motion_state())
    assert reply["reason"] == "invalid_joint_target" and not plant.actions


@pytest.mark.parametrize(
    ("fault", "tool", "args"),
    [
        ("timeout", "set_gripper", {"gripper": 1}),
        ("count", "move_delta", {"dxyz": [0.03, 0, 0]}),
        ("episode", "move_delta", {"dxyz": [0.03, 0, 0]}),
        ("image", "move_delta", {"dxyz": [0.03, 0, 0]}),
    ],
)
def test_unconfirmed_write_requires_reset(toolkit, plant, fault, tool, args):
    def corrupt(reply):
        if len(plant.actions) != 2:
            return
        if fault == "timeout":
            raise TimeoutError("lost reply")
        if fault == "count":
            reply["executed_steps"] = 0
        elif fault == "episode":
            reply["state"]["episode_id"] = "other"
        elif fault == "image":
            del reply["obs"]["wrist_images"]

    plant.after_rpc["env.apply_joint_target"] = corrupt
    result = toolkit.execute_tool(tool, args)
    assert result.execution_uncertain and result.data["steps_used"] == 1
    assert len(toolkit.state.records()) == 1
    env = toolkit.env
    with pytest.raises(RuntimeError, match="reset required"):
        env.step(np.zeros(8))
    with pytest.raises(RuntimeError, match="reset required"):
        env.chunk_step(np.zeros((1, 8)))
    assert len(plant.actions) == 2
    env.reset()
    recovered = toolkit.execute_tool("move_delta", {"dxyz": [0, 0, 0.01]})
    assert recovered.data["tool_result"]["ok"]


def test_stale_pose_before_ik_never_writes(toolkit, plant):
    plant.step(np.asarray([[*plant.joints, 0]]))
    result = toolkit.execute_tool("move_delta", {"dxyz": [0, 0, 0.01]})
    assert result.data["stop_reason"] == "stale_state"
    assert "env.apply_joint_target" not in plant.calls
    assert len(toolkit.state.records()) == 1


@pytest.mark.parametrize(
    ("tool", "args", "steps"),
    [("move_delta", {"dxyz": [0, 0, 0.01]}, 0), ("set_gripper", {"gripper": 1}, 4)],
)
def test_state_change_after_ik_rejects_write(plant, make_toolkit, tool, args, steps):
    plant.finger_angles = [0.0]

    def advance_after_solve(_):
        plant.step(np.array([[*plant.joints, 0]]))

    plant.after_rpc["env.solve_ik"] = advance_after_solve
    toolkit = make_toolkit()
    result = toolkit.execute_tool(tool, args)
    assert result.data["stop_reason"] == "stale_state"
    assert result.data["steps_used"] == steps
    assert len(plant.actions) == steps + 1 and len(toolkit.state.records()) == 1
    if tool == "set_gripper":
        assert result.data["retract_count"] == 0 and result.data["step_budget"] == 25


def test_unknown_motion_protocol_is_rejected(plant):
    plant.after_rpc["env.reset"] = lambda obs: obs.update(_rpent_droid_motion=2)
    with pytest.raises(ValueError, match="protocol"):
        plant.connect()


@pytest.mark.parametrize("borrowed", [True, False])
def test_startup_failure_releases_only_owned_ray(monkeypatch, tmp_path, borrowed):
    events = []
    ray = SimpleNamespace(
        is_initialized=lambda: borrowed,
        init=lambda **kwargs: events.append("init"),
        shutdown=lambda: events.append("shutdown"),
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    argv = [
        "env_server",
        "--task=BananaInBowlTask",
        "--port=1234",
        f"--output-dir={tmp_path}",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    def fail(*, cfg, num_envs, **kwargs):
        assert num_envs == 1 and not cfg.video_cfg.save_video
        assert not cfg.auto_reset and cfg.max_episode_steps is None
        raise RuntimeError("actor failed")

    monkeypatch.setitem(
        sys.modules, "robots.robolab.rlinf_env", SimpleNamespace(DroidRoboLabEnv=fail)
    )
    with pytest.raises(RuntimeError, match="actor failed"):
        env_server.main()
    assert events == ([] if borrowed else ["init", "shutdown"])
