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

"""Agent-only observation, policy shape and CLI configuration contracts."""

import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from components.models.awomo05.client import Awomo05Client
from components.models.vpp2.client import VPP2Client
from components.sim.robodojo import env_server
from components.sim.robodojo.env_facade import RoboDojoEnvFacade
from components.tools.flywheel.flywheel import read_frame, resolve_action_config
from components.tools.flywheel.reader import iter_trajectories
from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.robot_spec import FLYWHEEL_CONFIG
from robots.robodojo.toolkit import RoboDojoToolkit, _capture_robodojo_call
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture


def test_r1_jaw_width_tracks_moving_links_after_calibration(tmp_path, monkeypatch):
    from itertools import product

    from robots.robodojo import rollout_env

    urdf = tmp_path / "arm.urdf"
    urdf.write_text(
        '<robot><joint name="a" type="prismatic"><child link="f1"/></joint>'
        '<joint name="b" type="prismatic"><child link="f2"/></joint></robot>'
    )
    arms = ("left", "right")
    roots = [SimpleNamespace(GetPath=lambda arm=arm: "/env/0/" + arm) for arm in arms]
    stage = SimpleNamespace(Traverse=lambda: roots)
    context = SimpleNamespace(get_stage=lambda: stage)
    monkeypatch.setitem(
        sys.modules,
        "omni",
        SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context)),
    )
    monkeypatch.setitem(sys.modules, "omni.usd", sys.modules["omni"].usd)
    vertices = np.array(list(product((-0.01, 0.01), repeat=3)))
    monkeypatch.setattr(rollout_env, "_vertices_in_link", lambda *_: vertices)
    monkeypatch.setattr(
        rollout_env, "_support_surface", lambda *a, **kw: ("table", np.zeros(3))
    )

    half_gap = 0.03

    def pose(robot, link, ids, *, is_relative):
        assert not is_relative and ids == [0]
        if link == "base":
            return [[0, 0.2 if robot.arm_name == "left" else -0.2, 0, 1, 0, 0, 0]]
        return [[0, half_gap if link == "f1" else -half_gap, 0.1, 1, 0, 0, 0]]

    manager = SimpleNamespace(
        robot_list=[
            SimpleNamespace(
                type="target",
                arm_name=arm,
                base_link="base",
                ee_link_name="tcp",
                urdf_path=urdf,
                gripper_joints_name=["a", "b"],
            )
            for arm in arms
        ],
        robot_key=[
            SimpleNamespace(cfg=SimpleNamespace(prim_path=root.GetPath()))
            for root in roots
        ],
        scene=SimpleNamespace(env_prim_paths=["/env/0"]),
        get_real_endpose=lambda *a, **kw: [[0, 0, 0, 1, 0, 0, 0]],
        get_link_pose=pose,
    )
    env = SimpleNamespace(robot_manager=manager, scene_manager=None)
    tools = rollout_env.calibrate(env)["tools"]
    np.testing.assert_allclose(tools["left"]["offset_in_native_m"], [0, 0, 0.1])
    assert rollout_env.measure_jaws(env, tools) == pytest.approx(
        {"left": 40, "right": 40}
    )
    half_gap = 0.015
    assert rollout_env.measure_jaws(env, tools) == pytest.approx(
        {"left": 10, "right": 10}
    )


def test_server_arguments_reach_runtime_config():
    args = env_server.build_parser().parse_args(
        [
            "--task",
            "fill_pen_holder",
            "--layout",
            "8",
            "--random",
            "--env-cfg-type",
            "arx_x5",
            "--source-root",
            "/data/code",
            "--save-dir",
            "/data/output",
            "--cuda-device",
            "2",
            "--headless",
            "--max-episode-steps",
            "1200",
        ]
    )
    cfg = env_server.build_config(args)
    assert cfg.seed == 8 and not cfg.auto_reset
    assert cfg.task_config.task_name == "fill_pen_holder"
    assert cfg.task_config.source_root == "/data/code"
    assert cfg.task_config.save_dir == "/data/output"
    assert cfg.task_config.cuda_device == 2
    assert cfg.task_config.headless and cfg.task_config.random
    assert cfg.task_config.max_episode_steps == 1200
    assert (
        env_server.build_config(
            env_server.build_parser().parse_args([])
        ).task_config.source_root
        is None
    )
    with pytest.raises(ValueError, match="one environment"):
        env_server.build_config(
            env_server.build_parser().parse_args(["--num-envs", "2"])
        )


def _install_fake_bridge(monkeypatch, *, fail_on: str | None = None):
    events: list[tuple] = []
    instances: list[object] = []

    class FakeSeedManager:
        def __init__(self) -> None:
            self.config: dict[str, object] = {}

        def init_eval(self, completed_layout_ids=()) -> None:
            self.seed_list = [
                i for i in range(24) if i not in (completed_layout_ids or ())
            ]
            self.seed_info = {i: f"layout_{i}" for i in self.seed_list}
            events.append(("init_eval", dict(self.config)))
            if fail_on == "init_eval":
                raise RuntimeError("init_eval boom")

    class FakeVectorEnv:
        def __init__(self, *, task_config, n_envs, env_seeds) -> None:
            self.task_config = task_config
            self.n_envs = n_envs
            self.env_seeds = env_seeds
            self.seed_manager = FakeSeedManager()
            self.envs = [
                SimpleNamespace(
                    env=SimpleNamespace(
                        seed_manager=self.seed_manager, take_action_cnt=[0]
                    )
                )
            ]
            self.closed_calls: list[bool] = []
            events.append(("init", dict(task_config), n_envs, list(env_seeds)))
            instances.append(self)

        def reset(self, env_idx=None, *, env_seeds) -> None:
            events.append(("reset", env_idx, list(env_seeds)))
            if fail_on == "reset":
                raise RuntimeError("reset boom")

        def get_obs(self) -> list[dict]:
            return [
                {
                    "full_image": np.zeros((2, 2, 3), dtype=np.uint8),
                    "state": np.zeros(14, dtype=np.float32),
                    "instruction": "test",
                }
            ]

        def close(self, clear_cache: bool = True) -> None:
            self.closed_calls.append(clear_cache)
            events.append(("close", clear_cache))

    pkg = ModuleType("robodojo_runtime")
    bridge = ModuleType("robodojo_runtime.bridge")
    bridge.VectorEnv = FakeVectorEnv
    pkg.bridge = bridge
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge)
    return events, instances


def test_r1_random_resets_exclude_evaluation_layouts_only_for_training(
    agent_module, monkeypatch
):
    _install_fake_bridge(monkeypatch)
    seeds = []
    monkeypatch.setitem(
        sys.modules, "env.seeding", SimpleNamespace(seed_everywhere=seeds.append)
    )
    args = env_server.build_parser().parse_args(
        [
            "--task",
            "fill_pen_holder",
            "--random",
        ]
    )
    env = agent_module.RoboDojoAgentEnv(
        env_server.build_config(args),
        meta={
            "mode": "r1",
            "random": True,
            "task": args.task,
            "layout": 0,
            "seed": 10000,
        },
    )
    try:
        manager = env.env.seed_manager
        assert manager.config["seed"] == 1
        assert manager.seed_list == [0, 1, 2, 3]
        assert list(manager.seed_info.values()) == [
            f"layout_{i}" for i in range(20, 24)
        ]
        env.select_trial(2, 2)
        assert manager.config["seed"] == 2
        assert manager.seed_info[0] == "layout_0" and len(manager.seed_list) == 24
        assert seeds == [10000, 2]
    finally:
        env.close()


def test_agent_env_init_wires_vector_env_and_seed_manager(agent_module, monkeypatch):
    events, instances = _install_fake_bridge(monkeypatch)
    args = env_server.build_parser().parse_args(
        [
            "--task",
            "fill_pen_holder",
            "--layout",
            "8",
            "--seed",
            "3",
        ]
    )
    cfg = env_server.build_config(args)

    env = agent_module.RoboDojoAgentEnv(
        cfg,
        meta={"task": args.task, "layout": args.layout, "seed": args.seed},
    )

    assert len(instances) == 1
    venv = instances[0]
    expected_task_config = dict(cfg.task_config)
    assert venv.task_config == expected_task_config
    assert events == [
        ("init", expected_task_config, 1, [8]),
        ("init_eval", {"seed": 3}),
        ("reset", None, [8]),
    ]
    assert env._fresh_reset is True
    assert env._closed is False

    env.close()
    assert env._closed is True
    assert venv.closed_calls == [True]


@pytest.mark.parametrize("fail_on", ["init_eval", "reset"])
def test_agent_env_init_closes_on_setup_failure(agent_module, monkeypatch, fail_on):
    events, instances = _install_fake_bridge(monkeypatch, fail_on=fail_on)
    cfg = env_server.build_config(env_server.build_parser().parse_args([]))

    with pytest.raises(RuntimeError, match=f"{fail_on} boom"):
        agent_module.RoboDojoAgentEnv(
            cfg,
            meta={"task": "put_bottles_into_dustbin", "layout": 2, "seed": 5},
        )

    assert len(instances) == 1
    assert instances[0].closed_calls == [True]
    assert events[-1] == ("close", True)


def test_r1_reuses_isaac_for_seed_changes_and_stops_on_task_change(
    agent_module, monkeypatch, fake_env, tmp_path
):
    from robots.robodojo import rollout as r1
    from robots.robodojo import rollout_env
    from rpent.components.env.scene import SceneCache
    from rpent.utils.rpc import LocalRpcClient

    events, scenes = _install_fake_bridge(monkeypatch)
    launches = []
    tools = {
        arm: {"offset_in_native_m": [0, 0, 0], "rotation_to_native": np.eye(3)}
        for arm in ("left", "right")
    }
    frame = {
        "base_xyz": [0, 0, 0],
        "base_rotation": np.eye(3),
        "table_top_xyz": [0, 0, 0],
    }
    monkeypatch.setattr(r1, "require_isaac_eula", lambda: None)
    monkeypatch.delenv("ROBODOJO_SOURCE_ROOT", raising=False)
    sys.modules["robodojo_runtime"].source_root = lambda: tmp_path
    config = tmp_path / "task" / "RoboDojo" / "config"
    config.mkdir(parents=True)
    for name in ("bottles", "pens"):
        (config / f"{name}.yml").touch()
    monkeypatch.setattr(
        rollout_env,
        "calibrate",
        lambda env: {"coordinate_calibration": frame, "tools": tools},
    )
    monkeypatch.setattr(rollout_env, "measure_jaws", lambda env, tools: {"left": 30.0})

    def start(args, directory):
        launches.append(directory)
        env = env_server.make_env(args)
        observed = fake_env()
        env.get_native_obs = observed.get_obs
        env.get_motion_state = observed.get_motion_state
        env.get_status = observed.get_status
        env.get_task_language = observed.get_task_language
        rpc = LocalRpcClient(rollout_env.EpisodeFacade(env))
        return SimpleNamespace(stop=env.close, poll=lambda: None), rpc

    monkeypatch.setattr(r1, "_spawn_r1_env_server", start)
    cache = SceneCache()
    for name, layout, seed in [("bottles", 2, 1), ("bottles", 7, 0), ("pens", 0, 2)]:
        with r1.open_episode(
            {"task_name": name, "layout": layout, "seed": seed}, cache=cache
        ) as kit:
            assert kit.init_state_id == layout
            assert kit.adapter.jaw_mm() == {"left": 30.0}
        if seed == 1:
            with (
                pytest.raises(ValueError, match="unknown RoboDojo task"),
                r1.open_episode({"task_name": "missing"}, cache=cache),
            ):
                pytest.fail("an invalid task must not replace the active scene")
        assert launches[-1].is_dir()
    assert len(scenes) == 2
    assert [e[1]["seed"] for e in events if e[0] == "init_eval"] == [1, 0, 2]
    assert [e[2] for e in events if e[0] == "reset"] == [[2], [7], [0]]
    assert [s.closed_calls for s in scenes] == [[True], []]
    cache.close()
    assert scenes[1].closed_calls == [True]
    assert all(not directory.exists() for directory in launches)


def test_r1_releases_failed_isaac_startup(monkeypatch, caplog):
    from robots.robodojo import rollout as r1

    daemon, rpc = Mock(), Mock()
    daemon.poll.return_value = 1

    def start(args, directory):
        daemon.log_path = directory / "robodojo_env_server.log"
        daemon.log_path.write_bytes(
            b"old output" + b"." * 8192 + b"failed to load scene"
        )
        return daemon, rpc

    monkeypatch.setattr(r1, "_spawn_r1_env_server", start)
    with pytest.raises(RuntimeError, match="exited") as caught:
        r1.EpisodeScene(env_server.build_parser().parse_args([]))
    assert "failed to load scene" in caplog.text and "old output" not in caplog.text
    assert "failed to load scene" not in str(caught.value)
    assert not daemon.log_path.exists()
    daemon.stop.assert_called_once()
    rpc.close.assert_called_once()


def test_spawn_r1_env_server_stops_daemon_and_facade_guards_jaws(monkeypatch, tmp_path):
    from robots.robodojo import rollout as r1
    from robots.robodojo import rollout_env

    bad_daemon = Mock()
    monkeypatch.setattr(r1.robot_spec, "_runtime_overrides", lambda _args: {})
    monkeypatch.setattr(r1, "ProcessDaemon", lambda *a, **kw: bad_daemon)
    monkeypatch.setattr(
        r1, "make_rpc_client", Mock(side_effect=RuntimeError("connect failed"))
    )
    with pytest.raises(RuntimeError, match="connect failed"):
        r1._spawn_r1_env_server(env_server.build_parser().parse_args([]), tmp_path)
    bad_daemon.start.assert_called_once()
    bad_daemon.stop.assert_called_once()

    dummy_env = SimpleNamespace(
        env=object(),
        eval_fair=False,
        select_trial=Mock(return_value={"ok": True}),
    )
    ep_facade = rollout_env.EpisodeFacade(dummy_env)
    with pytest.raises(RuntimeError, match="env.calibrate"):
        ep_facade._measure_jaws()
    monkeypatch.setattr(rollout_env, "calibrate", lambda _env: {"tools": {"left": {}}})
    monkeypatch.setattr(rollout_env, "measure_jaws", lambda _env, _t: {"left": 25.0})
    ep_facade._calibrate()
    assert ep_facade._measure_jaws() == {"left": 25.0}
    ep_facade._select_trial(0, 0)
    with pytest.raises(RuntimeError, match="env.calibrate"):
        ep_facade._measure_jaws()


def test_policy_vectors_map_to_native_keys(agent_module):
    action = agent_module._policy_action(np.arange(14))
    assert list(action) == [
        "left_arm_joint_state",
        "right_arm_joint_state",
        "left_ee_joint_state",
        "right_ee_joint_state",
    ]
    assert [v.tolist() for v in action.values()] == [
        list(range(6)),
        list(range(6, 12)),
        [12],
        [13],
    ]
    assert agent_module._policy_action(action) is action


@pytest.mark.parametrize(
    "action",
    [
        np.zeros((1, 14)),
        np.zeros(13),
        np.zeros((50, 14)),
        np.full(14, np.nan),
    ],
)
def test_policy_shape_fails_before_motion(agent_module, make_agent, action):
    agent = make_agent(SimpleNamespace())
    with pytest.raises(ValueError, match="shape"):
        agent.step_native(action)


def test_camera_and_language_preserve_rpc_contract(make_agent):
    frames = []
    camera = {
        "color": np.zeros((2, 3, 3), dtype=np.uint8),
        "depth": np.ones((2, 3)),
        "intrinsic_matrix": np.eye(3),
        "extrinsic_matrix": np.eye(4),
    }
    env = SimpleNamespace(
        get_obs=lambda env_idx: {"vision": {"cam_head": camera}, "state": {}},
        obs_manager=SimpleNamespace(
            desc_manager=SimpleNamespace(
                get_one_description=lambda: ["Pick the object."],
            )
        ),
    )
    agent = make_agent(env, recorder=SimpleNamespace(record=frames.append))
    facade = env_server.RoboDojoEnvFacade(agent)
    meta = facade.get_camera_meta("cam_head")
    assert (meta["height"], meta["width"]) == (2, 3)
    np.testing.assert_array_equal(meta["intrinsic_matrix"], np.eye(3))
    np.testing.assert_array_equal(meta["extrinsic_matrix"], np.eye(4))
    rgb, depth = facade.render_camera("cam_head", depth=True)
    assert rgb.shape == (2, 3, 3) and depth.shape == (2, 3)
    assert (
        facade.get_obs()["instruction"]
        == facade.get_task_language()
        == "Pick the object."
    )
    assert len(frames) == 1
    with pytest.raises(IndexError):
        agent._sub_env(1)
    with pytest.raises(ValueError, match="unknown camera"):
        facade.get_camera_meta("missing")


class _Scene:
    def __init__(self):
        self.take_action_cnt = [0]
        self.step_lim = 99
        self.end_flag = [False]
        self.robot_manager = SimpleNamespace(
            robot_list=[
                SimpleNamespace(type="target", arm_name=f"{arm}_arm")
                for arm in ("left", "right")
            ]
        )
        self.executed = []
        self.frames = []
        self.reset_count = 0
        self.obs = {"state": {}, "vision": {}, "score": 100}
        for arm in ("left", "right"):
            self.obs["state"].update(
                {
                    f"{arm}_ee_pose": np.array([0, 0, 1.0, 1, 0, 0, 0]),
                    f"{arm}_ee_joint_state": np.array([0.2]),
                    f"{arm}_arm_joint_state": np.zeros(6),
                }
            )
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            self.obs["vision"][camera] = {
                "color": np.zeros((2, 2, 3), dtype=np.uint8),
                "depth": np.ones((2, 2)),
                "intrinsic_matrix": np.eye(3),
                "extrinsic_matrix": np.eye(4),
            }
        self.obs_manager = SimpleNamespace(
            desc_manager=SimpleNamespace(get_one_description=lambda: ["pick bottle"])
        )

    def reset(self, **kwargs):
        self.reset_count += 1

    def get_obs(self, env_idx=0):
        return self.obs

    def is_success(self, env_idx=0):
        return False

    def get_motion_state(self):
        state = self.obs["state"]
        return {
            "targets": {
                name: value.tolist()
                for name, value in state.items()
                if name.endswith("_joint_state")
            },
            **{
                f"{arm}_gripper": float(state[f"{arm}_ee_joint_state"][0])
                for arm in ("left", "right")
            },
        }

    def apply_action(self, action, action_type, *, eval_fair):
        self.executed.append((deepcopy(action), action_type))
        self.take_action_cnt[0] += 1
        count = self.take_action_cnt[0]
        z = [1, 1, 0.9, 0.96, 0.96][count - 1]
        for arm in ("left", "right"):
            self.obs["state"][f"{arm}_ee_pose"][2] = z
        for camera in self.obs["vision"].values():
            camera["color"].fill(count)


@pytest.fixture
def scene(make_agent, agent_module, monkeypatch):
    scene = _Scene()
    scene.agent = make_agent(
        scene,
        meta={"mode": "dev", "layout": 0},
        slot=SimpleNamespace(env=scene, apply_action=scene.apply_action),
        recorder=SimpleNamespace(record=lambda obs: scene.frames.append(deepcopy(obs))),
    )
    scene.agent.venv.reset = scene.reset
    scene.agent.get_motion_state = scene.get_motion_state
    monkeypatch.setattr(agent_module._SafetyMonitor, "check", lambda self, env: [])
    monkeypatch.setattr(agent_module, "_reward_details", lambda *a: {"reward": 0.5})
    monkeypatch.setattr(
        agent_module,
        "_status",
        lambda env, monitor: {
            "step": env.take_action_cnt[0],
            "step_limit": env.step_lim,
        },
    )
    return scene


@pytest.mark.parametrize("capture", [False, True])
def test_camera_sync_is_limited_to_captured_steps(scene, monkeypatch, capture):
    previous_vision = deepcopy(scene.obs["vision"])
    for camera in previous_vision.values():
        camera["color"].fill(255)
    reads = 0

    def get_obs(env_idx=0):
        nonlocal previous_vision, reads
        reads += 1
        obs = deepcopy(scene.obs)
        obs["vision"], previous_vision = previous_vision, obs["vision"]
        return obs

    monkeypatch.setattr(scene, "get_obs", get_obs)
    response = scene.agent.step_native(np.zeros(14), capture=capture)
    assert len(scene.executed) == len(scene.frames) == 1
    if capture:
        before = response["before_observation"]
        after = response["result"][0]
        for obs, value in ((before, 0), (after, 1), (scene.frames[0], 1)):
            for camera in obs["vision"].values():
                np.testing.assert_array_equal(
                    camera["color"], np.full((2, 2, 3), value)
                )
    else:
        assert reads == 1

    reads = 0
    scene.agent.get_obs()
    assert reads == 1


@pytest.mark.parametrize(
    ("eval_fair", "action_kind"),
    [(False, "joint"), (True, "ee")],
)
def test_capture_call_preserves_native_action_and_observations(
    scene, eval_fair, action_kind, make_server_and_client
):
    scene.agent.eval_fair = eval_fair
    scene.agent.meta["mode"] = "eval-fair" if eval_fair else "dev"
    facade = RoboDojoEnvFacade(scene.agent)

    if action_kind == "joint":
        command = {
            "left_arm_joint_state": np.arange(6, dtype=np.float32),
            "right_ee_joint_state": np.array([0.4], dtype=np.float64),
        }
    else:
        command = {"left_ee_pose": np.array([0, 0, 0.9, 1, 0, 0, 0])}
    action_type = "ee" if action_kind == "ee" else "joint"
    with make_server_and_client(facade, "socket") as rpc:
        client = RoboDojoEnvClient(rpc, expected_meta=scene.agent.get_env_meta())
        if eval_fair:
            assert scene.reset_count == 0
            assert client.last_obs["instruction"] == "pick bottle"
        frame_count = len(scene.frames)
        response = _capture_robodojo_call(client, "step", command)
    obs, reward, done, info = response["result"]
    assert reward == (0.0 if eval_fair else 0.5)
    assert done is False
    assert info["status"] == {"step": 1, "step_limit": 99}
    np.testing.assert_equal(client.last_obs, obs)
    assert len(scene.frames) == frame_count + 1
    ((native_action, native_type),) = scene.executed
    (step,) = response["steps"]
    assert native_type == action_type
    assert step["action"]["format"] == f"robodojo.action.{action_type}"
    np.testing.assert_equal(step["action"]["data"], native_action)
    for key, value in native_action.items():
        assert step["action"]["data"][key].dtype == value.dtype
    assert step["result"]["format"] == "robodojo.step_result"
    assert step["result"]["data"] == {"reward": reward, "done": done, "info": info}
    np.testing.assert_equal(step["after_observation"]["data"], obs)
    for payload, value in (
        (response["before_observation"], 0),
        (step["after_observation"], 1),
    ):
        assert payload["format"] == "robodojo.observation"
        assert ("score" in payload["data"]) is not eval_fair
        for camera in payload["data"]["vision"].values():
            assert camera["color"].dtype == np.uint8
            np.testing.assert_array_equal(camera["color"], np.full((2, 2, 3), value))


@pytest.fixture
def scene_rpc(scene):
    facade = RoboDojoEnvFacade(scene.agent)

    def call(method, *, args=(), kwargs=None, **options):
        return deepcopy(facade._rpc[method](*args, **(kwargs or {})))

    return SimpleNamespace(call=call)


@pytest.mark.parametrize(
    ("backend", "fault"),
    [
        ("vpp2", None),
        ("awomo05", None),
        ("awomo05", "delivery"),
        ("vpp2", "missing_obs"),
    ],
)
def test_policy_capture_keeps_confirmed_actions(
    scene, scene_rpc, tmp_path, monkeypatch, backend, fault
):
    scene.step_lim = 3
    is_vpp2 = backend == "vpp2"
    instruction = "lift the bottle" if is_vpp2 else "pick bottle"
    observed_steps = []
    if fault == "missing_obs":
        step_native = scene.agent.step_native

        def drop_second_observation(*args, **kwargs):
            response = step_native(*args, **kwargs)
            if scene.take_action_cnt[0] == 2:
                response["result"] = (None, *response["result"][1:])
            return response

        monkeypatch.setattr(scene.agent, "step_native", drop_second_observation)

    def model_call(method, *, args=(), **options):
        if method == "vla.predict":
            assert args[0]["instruction"] == instruction
            return np.zeros((32, 16), dtype=np.float32)
        if method == "vla.get_action":
            return [scene.get_motion_state()["targets"]] * 8
        if method == "vla.update_obs":
            obs, step = args
            assert obs["instruction"] == instruction
            observed_steps.append(step)
            if fault == "delivery" and step == 2:
                raise RuntimeError("model feedback failed")

    client = RoboDojoEnvClient(
        scene_rpc, expected_meta=scene.agent.get_env_meta(), record_vpp2_history=is_vpp2
    )
    policy = (VPP2Client if is_vpp2 else Awomo05Client)(
        SimpleNamespace(call=model_call)
    )
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": client, "vla_client": policy, "vla_backend": backend},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path,
    )
    name = f"{backend}_act"
    arguments = {"instruction": instruction} if is_vpp2 else {}
    state = toolkit.state
    state.start_task(instruction="pick bottle", config=Payload("json", {}))
    tool_id = state.register_tool_call(
        planner_id=state.register_planner(backend="api"),
        name=name,
        arguments=Payload("json", arguments),
    )
    with ToolCallCapture(state, tool_id).bind():
        feedback = toolkit.execute_tool(name, arguments)
    toolkit.close()

    assert feedback.is_error is bool(fault)
    call = state.get_tool_call(tool_id)
    result = call.raw_result.data["data"]
    actions = state.action_records()
    (prediction,) = state.prediction_records()
    assert prediction.instruction == instruction
    assert prediction.action_ids == [action.action_id for action in actions]
    assert (
        result["executed_actions"]
        == len(scene.executed)
        == len(actions)
        == (2 if fault else 3)
    )
    for action, (native, kind) in zip(actions, scene.executed, strict=True):
        assert action.source == "vla" and action.tool_call_id == tool_id
        assert action.action.format == f"robodojo.action.{kind}"
        np.testing.assert_equal(action.action.data, native)
    assert call.after_observation_id == actions[-1].after_observation_id
    assert observed_steps == ([] if is_vpp2 else [0, 1, 2])
    if fault:
        assert result["stop_reason"] == "synchronization_lost"
        assert result["execution_uncertain"] is False
        if fault == "missing_obs":
            payload = state.get_observation(call.after_observation_id).payload
            assert (
                payload.data is None and payload.missing[""].reason == "capture_failed"
            )
            assert "no observation" in result["error"]
        else:
            assert "model feedback failed" in result["error"]
    else:
        assert result["stop_reason"] == "budget_exhausted"
        if backend == "awomo05":
            state.end_task(status="completed", stop_reason="finish")
            root = state.save_planner_trajectory()
            first = next(iter_trajectories(root))["actions"][0]
            config = resolve_action_config(FLYWHEEL_CONFIG, first["action"]["format"])
            frame = read_frame(root, first, instruction, config)
            np.testing.assert_allclose(frame["action"], [*np.zeros(12), 0.2, 0.2])
            np.testing.assert_array_equal(
                frame["observation.images.cam_high"], np.zeros((2, 2, 3))
            )


def test_gripper_capture_stops_at_the_last_confirmed_action(
    scene, scene_rpc, tmp_path, monkeypatch
):
    slot = scene.agent._sub_env()
    apply_action = slot.apply_action

    def fail_on_second_action(action, action_type, *, eval_fair):
        apply_action(action, action_type, eval_fair=eval_fair)
        if len(scene.executed) == 2:
            raise RuntimeError("native step failed")

    monkeypatch.setattr(slot, "apply_action", fail_on_second_action)
    client = RoboDojoEnvClient(scene_rpc, expected_meta=scene.agent.get_env_meta())
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": client},
        state_output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    state = toolkit.state
    state.start_task(instruction="Open.", config=Payload("json", {}))
    args = {"arm": "left", "val": 1.0, "steps": 3}
    call = state.register_tool_call(
        planner_id=None, name="set_gripper", arguments=Payload("json", args)
    )
    try:
        with ToolCallCapture(state, call).bind():
            result = toolkit.execute_tool("set_gripper", args)
    finally:
        toolkit.close()
    assert result.is_error and len(scene.executed) == 2
    (confirmed,) = state.action_records()
    assert confirmed.tool_call_id == call and confirmed.source == "tool_computed"
    assert (
        state.get_tool_call(call).missing["after_observation_id"].reason
        == "capture_failed"
    )


@pytest.mark.parametrize(
    ("method", "stopped"),
    [
        ("step", "budget"),
        ("step_joint_update", "native_noop"),
    ],
)
def test_unexecuted_actions_are_not_recorded(
    scene, scene_rpc, tmp_path, monkeypatch, method, stopped
):
    scene.agent.eval_fair = True
    scene.agent.meta["mode"] = "eval-fair"
    if stopped == "native_noop":
        monkeypatch.setattr(
            scene.agent._sub_env(), "apply_action", lambda *a, **kw: None
        )

    client = RoboDojoEnvClient(scene_rpc, expected_meta=scene.agent.get_env_meta())
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": client},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "state",
        eval_fair=True,
    )
    if stopped == "budget":
        scene.step_lim = scene.take_action_cnt[0]
    state = toolkit.state
    state.start_task(instruction="pick bottle", config=Payload("json", {}))
    tool_id = state.register_tool_call(
        planner_id=state.register_planner(backend="api"),
        name="set_gripper",
        arguments=Payload("json", {"arm": "left", "val": 1.0}),
    )
    with ToolCallCapture(state, tool_id).bind():
        if method == "step":
            result = toolkit._primitives.env.step(np.zeros(14))
            assert result[3]["executed_actions"] == 0
        else:
            result = toolkit._primitives.env.step_joint_update("left", gripper=1.0)
            assert result["executed_actions"] == 0

    toolkit.close()
    assert scene.executed == []
    assert state.action_records() == []
    call = state.get_tool_call(tool_id)
    assert call.before_observation_id is None
    assert call.after_observation_id is None


def action():
    return [0.1] * 12 + [0.25, 0.75]


@pytest.mark.parametrize("eval_fair", [False, True])
@pytest.mark.parametrize("expected_step", [None, 0])
def test_server_terminal_guard_never_updates_controller_targets(
    boundary, monkeypatch, eval_fair, expected_step
):
    b = boundary
    b.agent.eval_fair = eval_fair
    if eval_fair:
        monkeypatch.setattr(
            b.agent, "get_status", type(b.agent).get_status.__get__(b.agent)
        )
        b.native.is_success = lambda **kw: pytest.fail("success queried in eval-fair")
    monkeypatch.setattr(
        b.agent, "get_motion_state", lambda: pytest.fail("terminal targets read")
    )
    b.native.end_flag[0] = True
    for operation in (
        lambda: b.facade.step(action(), expected_step=expected_step),
        lambda: b.facade.step_joint_update(
            "right", gripper=0.5, expected_step=expected_step
        ),
    ):
        receipt = operation()
        info = receipt[3] if isinstance(receipt, tuple) else receipt
        assert info["executed_actions"] == 0 and info["truncated"]
        assert not info["terminated"]
        if isinstance(receipt, tuple):
            assert "status" in info and "episode_status" not in info
        else:
            assert "episode_status" in info and "status" not in info
        if eval_fair:
            assert "success" not in info.get("status", info.get("episode_status"))
    assert not b.applied


def test_reset_episode_elides_only_initial_constructor_reset(make_agent, make_native):
    native, _ = make_native()
    agent = make_agent(
        native,
        meta={"task": "pick_bottle", "layout": 7},
        fresh_reset=True,
    )
    resets: list[list[int]] = []
    agent.venv.reset = lambda env_idx=None, *, env_seeds: resets.append(list(env_seeds))
    agent.get_native_obs = lambda: {"step": native.take_action_cnt[0]}

    # First step-0 reset after __init__ elides the redundant simulator reset.
    assert agent.reset_episode() == {"step": 0}
    assert resets == []
    assert agent._fresh_reset is False

    # A second explicit reset at step 0 must actually invoke venv.reset.
    assert agent.reset_episode() == {"step": 0}
    assert resets == [[7]]
    assert agent._fresh_reset is False

    # Subsequent reset after advancing steps also invokes venv.reset.
    native.take_action_cnt[0] = 3
    assert agent.reset_episode() == {"step": 3}
    assert resets == [[7], [7]]


def test_r1_open_episode_requests_r1_mode_meta(monkeypatch):
    from contextlib import contextmanager

    from robots.robodojo import rollout as r1

    seen_meta: list[dict] = []

    class FakeScene:
        def __init__(self, args):
            self.rpc = Mock()
            self.rpc.call.return_value = {"tools": {}}
            seen_meta.append(env_server.build_meta(args))

        def close(self):
            pass

    @contextmanager
    def fake_bind(*args, **kwargs):
        yield "kit"

    monkeypatch.setitem(
        sys.modules, "robodojo_runtime", SimpleNamespace(source_root=lambda: "/tmp/rd")
    )
    monkeypatch.setattr(r1, "validate_task", lambda name, root: None)
    monkeypatch.setattr(r1, "require_isaac_eula", lambda: None)
    monkeypatch.setattr(r1, "EpisodeScene", FakeScene)
    monkeypatch.setattr(
        r1,
        "RoboDojoEnvClient",
        lambda rpc, *, expected_meta, **kw: (seen_meta.append(expected_meta), Mock())[
            1
        ],
    )
    monkeypatch.setattr(r1, "bind_episode", fake_bind)
    with r1.open_episode({"task_name": "put_bottles_into_dustbin", "layout": 0}) as kit:
        assert kit == "kit"
    assert seen_meta[0]["mode"] == "r1"
    assert seen_meta[1]["mode"] == "r1"


def test_r1_move_and_gripper_report_ended_reason_when_episode_ends():
    from robots.robodojo.rollout import RoboDojoPrimitives
    from rpent.tools import ToolResult

    prim = object.__new__(RoboDojoPrimitives)
    prim._max_episode_steps = 10
    prim.env_steps = 9
    prim._success = False
    prim._cached_status = {"step": 9, "success": False}
    prim.infrastructure_error = None
    prim._on_failure = None
    prim.calibration = {
        "tools": {
            "left": {
                "offset_in_native_m": [0.0, 0.0, 0.0],
                "rotation_to_native": np.eye(3).tolist(),
            }
        }
    }
    from rpent.spatial.calibration import Coordinates

    prim.coordinates = Coordinates.from_control(
        {
            "coordinate_calibration": {
                "base_xyz": [0.0, 0.0, 0.0],
                "base_rotation": np.eye(3).tolist(),
                "table_top_xyz": [0.0, 0.0, 0.0],
            }
        }
    )
    prim._check_cancelled = lambda: None
    prim.native = SimpleNamespace(
        move_to=lambda **kw: ToolResult(
            data={
                "success": True,
                "episode_status": {"step": 10, "success": False},
            }
        ),
        set_gripper=lambda **kw: ToolResult(
            data={
                "completed": True,
                "episode_status": {"step": 10, "success": True},
            }
        ),
    )
    prim.env = SimpleNamespace(
        episode_ended=False,
        get_status=lambda: {"step": prim.env_steps, "success": prim._success},
        get_motion_state=lambda: {
            "left_eef_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "left_gripper": 0.9,
        },
    )

    move_res = prim.move_to("left", xyz=[0.5, 0.0, 0.0])
    assert move_res.data["status"] == "partial"
    assert move_res.data["reason"] == "truncated"

    prim.env_steps = 9
    prim._success = False
    prim._cached_status = {"step": 9, "success": False}
    grip_res = prim.set_gripper("left", 0.0)
    assert grip_res.data["status"] == "partial"
    assert grip_res.data["reason"] == "terminated"

    # F2: post-action feedback_error preserves execution_uncertain=False and reports reason="feedback_error".
    prim.env_steps = 0
    prim._success = False
    prim.infrastructure_error = None
    prim._cached_status = {"step": 0, "success": False}
    prim.native = SimpleNamespace(
        move_to=lambda **kw: ToolResult(
            data={
                "success": True,
                "stop_reason": "completed",
                "feedback_error": "get_motion_state timeout",
                "episode_status": {"step": 1, "success": False},
            },
            execution_uncertain=False,
        ),
    )
    fb_res = prim.move_to("left", xyz=[0.5, 0.0, 0.0])
    assert fb_res.data["status"] == "error"
    assert fb_res.data["reason"] == "feedback_error"
    assert prim.infrastructure_error is not None
    assert prim.infrastructure_error["execution_uncertain"] is False

    rgb, depth_m, _meta = prim._extract_capture(
        {
            "color": np.zeros((4, 4, 3), dtype=np.uint8),
            "intrinsic_matrix": np.eye(3),
            "extrinsic_matrix": np.eye(4),
        }
    )
    assert rgb.shape == (4, 4, 3) and depth_m is None
