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

"""Offline checks at the Isaac sensor, controller and calibration boundaries."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robodojo.access import CAMERAS
from components.sim.robodojo.env_facade import RoboDojoEnvFacade
from components.sim.robodojo.lento.sensors import asset_hashes
from robots.robodojo.env_client import ExecutionSyncError, RoboDojoEnvClient
from robots.robodojo.lento import tcp_calibration as tcp


def test_urdf_only_normalizes_line_endings(tmp_path):
    (tmp_path / "meshes").mkdir()
    for name in tcp.CALIBRATION_HASHES:
        (tmp_path / name).write_bytes(b"a\r\nb")
    hashes = asset_hashes(tmp_path)
    assert hashes["X5A.urdf"] == hashlib.sha256(b"a\nb").hexdigest()
    for name in ("meshes/link7.STL", "meshes/link8.STL", "robot_config.yml"):
        assert hashes[name] == hashlib.sha256(b"a\r\nb").hexdigest()
    (tmp_path / "X5A.urdf").write_bytes(b"a\nb")
    assert hashes == asset_hashes(tmp_path)


def test_tcp_basis_and_round_trip():
    native = [1, 2, 3, 1, 0, 0, 0]
    pose = tcp.tcp_from_native(native)
    np.testing.assert_allclose(pose[:3, 3], [1.145, 2, 3])
    np.testing.assert_array_equal(pose[:3, 2], [1, 0, 0])
    np.testing.assert_array_equal(pose[:3, 1], [0, 1, 0])
    np.testing.assert_allclose(tcp.native_from_tcp(pose), native)
    rotated = tcp.tcp_from_native([1, 2, 3, 0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(rotated[:3, 3], [1, 2.145, 3])
    np.testing.assert_allclose(
        tcp.tcp_from_native(tcp.native_from_tcp(rotated)), rotated, atol=1e-10
    )


def test_calibration_requires_both_links_and_geometry():
    links = {"left": "link6", "right": "link6"}
    versions = {"x5_asset_sha256": dict(tcp.CALIBRATION_HASHES)}
    tcp.validate_calibration({"ee_links": links}, versions)
    with pytest.raises(ValueError, match="link6"):
        tcp.validate_calibration({"ee_links": {**links, "left": "hand"}}, versions)
    versions["x5_asset_sha256"]["meshes/link8.STL"] = "changed"
    with pytest.raises(ValueError, match="link8"):
        tcp.validate_calibration({"ee_links": links}, versions)


@pytest.fixture
def scene(make_agent, make_native):
    env, plans = make_native()
    manager = env.robot_manager
    for robot, entity in zip(manager.robot_list, manager.robot_key, strict=True):
        robot.ee_link_name = "link6"
        robot.gripper_joints_name = entity.joint_names = ["finger1", "finger2"]
        entity.data.joint_pos = np.array([[0.01, 0.02]])
    env.dt = 0.01
    env.obs_manager = SimpleNamespace(
        collect_interval=5,
        desc_manager=SimpleNamespace(get_one_description=lambda: ["pick up"]),
    )
    env.success = False
    env.is_success = lambda env_idx: env.success
    vision = {
        cam: {
            "color": np.zeros((2, 4, 3), np.uint8),
            "depth": np.ones((2, 4)),
            "intrinsic_matrix": [[4, 0, 2], [0, 4, 1], [0, 0, 1]],
            "extrinsic_matrix": np.eye(4),
        }
        for cam in CAMERAS
    }
    vision["cam_head"]["distance_to_image_plane"] = np.array([[2, 0, -1, np.nan]] * 2)
    env.get_obs = lambda env_idx: {"vision": vision}
    actions = []

    def apply(action, kind, *, eval_fair):
        assert kind == "joint" and not eval_fair
        actions.append(action)
        env.take_action_cnt[0] += 1

    agent = make_agent(
        env, slot=SimpleNamespace(env=env, apply_action=apply), fresh_reset=True
    )
    facade = RoboDojoEnvFacade(agent)

    def call(name, kwargs=None, **options):
        return facade._rpc[name](**(kwargs or {}))

    client = RoboDojoEnvClient(
        SimpleNamespace(call=call), expected_meta={}, record_vpp2_history=False
    )
    return SimpleNamespace(
        env=env, agent=agent, facade=facade, client=client, actions=actions, plans=plans
    )


def test_optical_frames_and_measured_state(scene):
    spec = scene.client.control_spec()
    assert spec["frequency_hz"] == 20
    assert spec["ee_links"] == {"left": "link6", "right": "link6"}
    raw = scene.client.sensor_snapshot()
    assert [c["camera"] for c in raw["cameras"]] == [
        "head",
        "left_wrist",
        "right_wrist",
    ]
    head, left, _ = raw["cameras"]
    assert head["rgb"].shape == (512, 512, 3)
    np.testing.assert_array_equal(head["world_from_camera"], np.diag([1, -1, -1, 1]))
    np.testing.assert_array_equal(
        head["intrinsics"], [[512, 0, 256], [0, 1024, 256], [0, 0, 1]]
    )
    assert head["depth"][0, 0] == 2 and not head["depth"][:, 128:].any()
    assert np.all(left["depth"] == 1)
    model = raw["robot"]
    assert model["left_finger_positions_m"] == [0.01, 0.02]
    assert model["arm_qpos_real12"] == [0] * 12
    np.testing.assert_allclose(model["qpos_target14"], [0.4] * 6 + [0.7] * 6 + [0, 0.5])


def test_start_joints_are_hypothetical(scene):
    client = scene.client
    before = client.sensor_snapshot()
    kwargs = {"episode_id": client.episode_id, "expected_step": 0}
    target = [1, 2, 4, 1, 0, 0, 0]
    client.plan_arm_path("left", target, start_joints=[0.2] * 6, **kwargs)
    assert scene.plans[0]["curr_joint_pos"] == [0.2] * 6
    assert scene.plans[0]["target_ee_pose"] == [0, 0, 1, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="limits"):
        client.plan_arm_path("left", target, start_joints=[4] * 6, **kwargs)
    assert client.sensor_snapshot()["robot"] == before["robot"]
    assert not scene.actions and len(scene.plans) == 1


@pytest.mark.parametrize(
    ("index", "value"), [(0, -4), (11, 4), (12, -0.1), (13, 1.1), (0, np.nan)]
)
def test_both_arms_validated_before_step(scene, index, value):
    action = [0.0] * 14
    action[index] = value
    with pytest.raises(ValueError):
        scene.facade.step_dual_arm(
            action, episode_id=scene.agent.episode_id, expected_step=0
        )
    assert not scene.actions


def test_epoch_count_and_terminal_guards(scene):
    env = scene.client
    env.sensor_snapshot()
    action = np.arange(14).tolist()
    action = [i / 20 for i in action]
    epoch = env.episode_id
    for ep, step in (("stale", 0), (epoch, 1)):
        with pytest.raises(ValueError, match="expected"):
            scene.facade.step_dual_arm(action, episode_id=ep, expected_step=step)
    scene.env.success = True
    assert not env.sensor_snapshot()["task_success"]
    ack = env.step_dual_arm(action, episode_id=epoch, expected_step=0)
    assert env.control_steps == 1 and ack["task_success"]
    assert ack["episode_status"] == {"step": 1, "step_limit": 10, "remaining_steps": 9}
    np.testing.assert_array_equal(
        np.concatenate(list(scene.actions[0].values())), action
    )
    with pytest.raises(RuntimeError, match="episode ended"):
        scene.facade.step_dual_arm(action, episode_id=epoch, expected_step=1)
    assert len(scene.actions) == 1


def test_episode_replacement_is_not_a_new_capture(scene):
    scene.client.sensor_snapshot()
    scene.agent._new_epoch()
    with pytest.raises(ExecutionSyncError):
        scene.client.sensor_snapshot()
    scene.agent.eval_fair = True
    assert "env.task_status" not in RoboDojoEnvFacade(scene.agent)._rpc


def test_fixed_layout_bootstrap_and_close_without_training_seeds(
    agent_module, monkeypatch
):
    resets, closed = [], []
    seed_manager = SimpleNamespace(config={}, init_eval=lambda: None)
    slot = SimpleNamespace(env=SimpleNamespace(seed_manager=seed_manager))

    def bootstrap(self, *args, **kwargs):
        self._init_reset_state_ids()
        self.venv = SimpleNamespace(
            envs=[slot], reset=lambda env_seeds: resets.append(env_seeds)
        )

    def close(self, clear_cache):
        closed.append(clear_cache)
        self.venv = None

    monkeypatch.setattr(agent_module.RoboDojoEnv, "__init__", bootstrap)
    monkeypatch.setattr(agent_module.RoboDojoEnv, "close", close)
    env = agent_module.RoboDojoAgentEnv(None, meta={"layout": 8, "seed": 3})
    assert env.reset_state_ids.tolist() == [8]
    assert seed_manager.config["seed"] == 3 and resets == [[8]]
    env.close()
    env.close()
    assert closed == [True]
