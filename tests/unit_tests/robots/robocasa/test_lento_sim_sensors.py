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

"""Read-only proprioception and calibrated three-camera captures."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robocasa.lento.sensors import read_pad_contacts, torso_state
from robots.robocasa.lento.kinematics_utils import (
    native_base_velocity_action,
    planar_coordinates,
)
from robots.robocasa.lento.observation import (
    CAMERA_NAMES,
    build_semantic_map_input,
    prepare_boundary_capture,
)
from tests.unit_tests.robots.robocasa.test_lento_motion_parallel import mobile_state


def test_pad_filter(monkeypatch):
    names = [
        "gripper0_right_finger1_pad_collision",
        "gripper0_right_finger2_pad_collision",
        "mobilebase0_support",
        "robot0_hand",
        "wall",
        "drawer",
    ]
    contacts = [
        SimpleNamespace(geom1=a, geom2=b, dist=dist, pos=np.array([1.0, 2.0, 3.0]))
        for a, b, dist in [
            (0, 2, 0),
            (3, 0, 0),
            (0, 4, 0),
            (0, 5, 0.01),
            (1, 5, np.nan),
            (1, 5, 0),
            (0, 5, 0),
            (5, 1, 0),
        ]
    ]
    model = SimpleNamespace(geom_bodyid=np.arange(6), body_weldid=[1, 1, 2, 3, 0, 5])
    sim = SimpleNamespace(
        model=SimpleNamespace(
            _model=model, geom_id2name=names.__getitem__, body_id2name=names.__getitem__
        ),
        data=SimpleNamespace(
            _data=SimpleNamespace(contact=contacts, ncon=len(contacts))
        ),
    )

    def force(_m, _d, i, buf):
        buf[0] = 0.02 if i == 5 else 1.0

    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mj_contactForce=force))
    raw = read_pad_contacts(sim, "episode", 7)
    assert (
        raw["schema_version"] == "rpent.pad_contacts.v1" and raw["control_steps"] == 7
    )
    pads = raw["contacts"]
    assert len(pads["left"]) == len(pads["right"]) == 1
    assert pads["left"] == pads["right"]
    assert "drawer" not in str(raw)
    assert read_pad_contacts(sim, "different", 7)["contacts"] != pads


def _torso_env():
    model = SimpleNamespace(
        joint_name2id=lambda _: 0,
        jnt_type=[2],
        jnt_limited=[True],
        jnt_range=[[0.0, 0.365]],
        get_joint_qpos_addr=lambda _: 0,
        get_joint_qvel_addr=lambda _: 0,
    )
    robot = SimpleNamespace(
        robot_model=SimpleNamespace(
            naming_prefix="robot0_", base=SimpleNamespace(naming_prefix="mobilebase0_")
        ),
        part_controllers={"torso": SimpleNamespace(position_limits=[[0.0], [0.34]])},
    )
    data = SimpleNamespace(qpos=[0.1], qvel=[0.01])
    return SimpleNamespace(sim=SimpleNamespace(model=model, data=data), robots=[robot])


def test_prismatic_limits_intersect_controller_range():
    env = _torso_env()
    model = env.sim.model
    state = torso_state(env)["state"]
    assert state["limits_m"] == [0.0, 0.34] and state["position_m"] == 0.1
    model.jnt_type = [3]
    with pytest.raises(ValueError, match="prismatic"):
        torso_state(env)


def test_mobile_pivot_and_axes():
    state = mobile_state(x=0.5, yaw=np.pi / 2)
    for probe in state["probes"]:
        pose = probe["world_from_base"]
        pose[:3, 3] += pose[:3, :3] @ np.array([0.1, 0.05, 0.0])
    assert np.allclose(
        planar_coordinates(state, state["world_from_base"]), [0.5, 0, np.pi / 2]
    )
    assert np.allclose(
        native_base_velocity_action(state, [0.1, 0, 0.2]), [0, -0.1, 0.2]
    )
    state["drive"]["gain"][0] = 0
    with pytest.raises(ValueError, match="dynamics"):
        native_base_velocity_action(state, [0.1, 0, 0.2])


def snapshot(steps=0):
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    return {
        "episode_id": "ep",
        "observation_id": f"obs{steps}",
        "control_steps": steps,
        "terminated": False,
        "truncated": False,
        "episode_terminated": False,
        "robot": {
            "eef_pos": np.array([0.0, 0.0, 0.1]),
            "eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "base_pos": np.zeros(3),
            "base_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "gripper_qpos": np.array([0.02, -0.02]),
            "world_from_arm_base": np.eye(4),
            "torso": mobile_state()["torso"]["state"],
            "contact": {
                "schema_version": "rpent.pad_contacts.v1",
                "contacts": {"left": [], "right": []},
                "control_steps": steps,
            },
        },
        "cameras": {
            cam: {
                "rgb_bottom_up": rgb,
                "depth_buffer_bottom_up": np.array(
                    [[0.0, 0.5, 1.0], [0.25, 0.5, 0.75]], np.float32
                ),
                "calibration": {
                    "depth_near": 0.1,
                    "depth_far": 10.0,
                    "intrinsic": np.eye(3),
                    "extrinsic_cam2world": np.eye(4),
                },
            }
            for cam in CAMERA_NAMES
        },
    }


def test_calibrated_views_and_map():
    raw = snapshot()
    raw["task_progress"] = {"distance": 0.4}
    capture = prepare_boundary_capture(raw)
    assert "task_progress" not in str(capture)
    arrays = capture["arrays"]
    assert tuple(arrays) == ("agentview", "wrist", "navview")
    frame = build_semantic_map_input(capture["step_state"], arrays).frames[0]
    assert frame.rgb[0, 0, 0] == 9
    assert frame.depth_meters[1, 0] == pytest.approx(0.1)
    assert np.allclose(frame.world_xyz[1, 0], [0.05, 0.15, 0.1])
    raw["cameras"]["wrist"]["depth_buffer_bottom_up"][0, 0] = 1.1
    with pytest.raises(ValueError, match="depth"):
        prepare_boundary_capture(raw)


def test_snapshot_reads_arm_base_without_forward_kinematics(monkeypatch):
    from components.sim.robocasa.env_server import RoboCasaEnvFacade

    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace())
    env, xmat = _torso_env(), np.arange(18.0).reshape(2, 9)
    env.sim.model.body_name2id = {"robot0_link0": 1}.__getitem__
    env.sim.model._model, env.sim.render = None, lambda **_: (0, 0)
    env.sim.data.body_xpos, env.sim.data.body_xmat = np.arange(6.0).reshape(2, 3), xmat
    env.sim.data._data = SimpleNamespace(ncon=0)
    env.timestep, env.horizon = 0, 10
    env._get_observations = lambda force_update: {
        "robot0_" + k: k
        for k in ("eef_pos", "eef_quat", "gripper_qpos", "base_pos", "base_quat")
    }
    facade = object.__new__(RoboCasaEnvFacade)
    facade.env, facade._episode_id, facade._control_steps = env, "ep", 0
    facade._done = facade._stepped_success = False
    facade.get_camera_meta = lambda *_: {}
    facade.robot_model_state = lambda: pytest.fail("snapshot ran forward kinematics")
    robot = facade.sensor_snapshot()["robot"]
    assert robot["base_pos"] == "base_pos" and robot["base_quat"] == "base_quat"
    pose = robot["world_from_arm_base"]
    assert np.array_equal(pose[:3, 3], [3.0, 4.0, 5.0])
    assert np.array_equal(pose[:3, :3], xmat[1].reshape(3, 3))


def test_client_checks_episode_and_step_boundaries():
    from robots.robocasa.env_client import RoboCasaEnvClient

    meta = {"task_name": "T", "split": "target", "seed": 1, "camera_h": 2}
    server = {"episode_id": "ep", "control_steps": 0, "ack": 1, "truncated": False}

    class Rpc:
        def call(self, method, args=(), timeout_s=None):
            if method == "env.step":
                assert args[1:] == (server["episode_id"], server["control_steps"])
                server["control_steps"] = server["ack"]
                info = {"episode_terminated": False}
                info["TimeLimit.truncated"] = server["truncated"]
                return {}, 0.0, False, {**info, **self.call("env.task_status")}
            replies = {"env.get_env_meta": {**meta, "camera_w": 2}, "env.reset": {}}
            return replies.get(
                method, {k: server[k] for k in ("episode_id", "control_steps")}
            )

    client = RoboCasaEnvClient(Rpc(), expected_meta={**meta, "camera_w": 2})
    with pytest.raises(RuntimeError, match="active"):
        client.step_lento(np.zeros(12))
    assert client.sensor_snapshot()["episode_id"] == "ep"
    client.step_lento(np.zeros(12))
    assert client.control_steps == 1 and client.task_status()["control_steps"] == 1
    assert client.get_task_feedback()["control_steps"] == 1
    server["ack"] = 3
    with pytest.raises(RuntimeError, match="ep/2, found ep/3"):
        client.step_lento(np.zeros(12))
    with pytest.raises(RuntimeError, match="ep/1, found ep/3"):
        client.get_task_feedback()
    server["episode_id"] = "other"
    with pytest.raises(RuntimeError, match="found other/3"):
        client.sensor_snapshot()
    client.reset()
    server.update(episode_id="ep2", control_steps=0, ack=1, truncated=True)
    client.sensor_snapshot()
    client.step_lento(np.zeros(12))
    with pytest.raises(RuntimeError, match="active"):
        client.step_lento(np.zeros(12))
