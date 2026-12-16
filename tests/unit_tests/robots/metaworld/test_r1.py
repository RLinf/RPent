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

"""MetaWorld replay, gripper calibration, TCP control, and last-step precedence."""

import hashlib
import json
import platform
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.metaworld.indexed import (
    MAX_GRIPPER_STEPS,
    MAX_MOTION_STEPS,
    TASK_DESCRIPTIONS,
    IndexedScene,
)
from components.tools.r1 import geometry
from components.tools.r1.geometry import Coordinates, grasp_axes
from components.tools.r1.toolkit import R1Toolkit
from robots.metaworld.r1 import MetaWorldPrimitives, open_episode
from rpent.r1.scene import SceneCache


@pytest.fixture
def scene(request):
    pytest.importorskip("metaworld")
    pytest.importorskip("mujoco")
    kwargs = {"max_episode_steps": request.param} if hasattr(request, "param") else {}
    instance = IndexedScene("pick-place-v3", 49, **kwargs)
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.parametrize("seed", [True, -1, 2**32])
def test_invalid_benchmark_seed_fails_before_loading_the_scene(seed):
    with pytest.raises(ValueError, match="mt1_seed"):
        with open_episode({"task_name": "reach-v3", "mt1_seed": seed}):
            pytest.fail("invalid seed accepted")


def test_render_quality_respects_the_server_setting(monkeypatch):
    monkeypatch.setenv("RPENT_RENDER_QUALITY", "invalid")
    with pytest.raises(ValueError, match="render_quality"):
        with open_episode({"task_name": "reach-v3"}):
            pytest.fail("service setting ignored")


def test_invalid_scene_settings_fail_before_importing_metaworld():
    with pytest.raises(ValueError, match="render_quality"):
        IndexedScene("reach-v3", 0, render_quality="slow")
    with pytest.raises(ValueError, match="task"):
        IndexedScene([], 0)


def test_seeded_reset_matches_native_mt1(scene):
    import metaworld
    import mujoco

    # MT1 sampling can differ by one ULP across architectures. Require exact
    # equality to an independent native reset on every supported platform.
    benchmark = metaworld.MT1("pick-place-v3", seed=0)
    env = benchmark.train_classes["pick-place-v3"]()
    try:
        env.set_task(benchmark.train_tasks[49])
        env.seed(49)
        env.reset(seed=49)
        np.testing.assert_array_equal(scene.env._last_rand_vec, env._last_rand_vec)
        np.testing.assert_array_equal(scene.data.qpos, env.data.qpos)
    finally:
        env.close()

    # The original byte-level fixture was recorded with this simulator build.
    if (
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and mujoco.__version__ == "3.16.0"
    ):
        assert (
            hashlib.sha256(scene.env._last_rand_vec.astype("<f8").tobytes()).hexdigest()
            == "39062a007434a0e5876dadebafbd1e06252f78462a2abcb174aa8ce167ec4641"
        )
        assert (
            hashlib.sha256(scene.data.qpos.astype("<f8").tobytes()).hexdigest()
            == "dccaa738d2d526e2b1b8831dd2c6f8be4544f2cc11e5074598a3e10f09cc2703"
        )


def test_initial_state_and_frame(scene):
    replay = IndexedScene("pick-place-v3", 49)
    try:
        np.testing.assert_array_equal(
            scene.env._last_rand_vec, replay.env._last_rand_vec
        )
        np.testing.assert_array_equal(scene.data.qpos, replay.data.qpos)
    finally:
        replay.close()
    assert scene.env.curr_path_length == 0
    cal = scene.calibration()
    c = Coordinates.from_control(cal)
    point = np.array([0.12, 0.62, 0.15])
    np.testing.assert_allclose(c.points(point), [0.62, -0.12, 0.15])
    np.testing.assert_allclose(c.world_position(c.points(point)), point)
    assert c.table_height_m == pytest.approx(0.0, abs=1e-8)
    tool_rot = grasp_axes(cal["jaw_slide_axes_site"][0], cal["wrist_to_site_in_site"])
    hand_rot = np.asarray(scene.state()["hand_rotation"], dtype=np.float64)
    expected_rpy = geometry.rpy_of(c.orientation(hand_rot @ tool_rot))
    tk = R1Toolkit(
        runtime_kwargs={"env": scene, "sam3_client": None},
        primitives=MetaWorldPrimitives,
        instructions="",
        record_artifacts=False,
    )
    obs_result = tk.initial_observation()
    obs = obs_result.data["state"]
    assert obs["pose"]["orientation_rpy"] == expected_rpy
    assert obs["pose"]["orientation_rpy"] != [round(float(np.pi), 6), 0.0, 0.0]
    assert "finger_gap_cm" not in obs
    assert tk._primitives.robot_state()["finger_gap_m"] == pytest.approx(
        scene.state()["finger_gap_m"], abs=1e-4
    )
    assert tk._primitives.jaw_mm() > 0.0
    obs_text = json.dumps(obs_result.data, ensure_ascii=False)
    assert "000000" not in obs_text and "999999" not in obs_text
    for forbidden in ("model_env_steps", "native_total_steps", "init_settle_steps"):
        assert forbidden not in obs


def test_empty_gripper_and_lift(scene):
    for opening in (0, 1):
        grip = scene.set_gripper(opening)
        assert grip["status"] == "reached" and abs(grip["opening"] - opening) <= 0.05
        assert "opening_error" in grip and abs(grip["opening_error"]) <= 0.05
        assert grip["opening"] == round(grip["opening"], 3)
        delta = np.array([0.005, 0, 0.012])
        target = scene.pads().mean(axis=0) + delta
        move = scene.move_to(target)
        assert move["status"] == "reached" and move["position_error_m"] < 0.005
        assert move["position_error_m"] == round(move["position_error_m"], 4)
    obj = scene.data.body("obj").xpos.copy()
    assert scene.move_to(obj + [0, 0, 0.10])["status"] == "reached"
    assert scene.move_to(obj)["status"] == "reached"
    before_grasp = scene.env.curr_path_length
    grasp_res = scene.set_gripper(0)
    grasp_steps = scene.env.curr_path_length - before_grasp
    assert grasp_res["status"] == "partial" and grasp_res["reason"] == "blocked"
    assert 0 < grasp_steps < MAX_GRIPPER_STEPS - 10
    assert grasp_res["opening_error"] == round(grasp_res["opening_error"], 3)
    grasp = scene.data.body("obj").xpos.copy()
    start = scene.pads().mean(axis=0)
    move = scene.move_to(start + [0, 0, 0.10])
    assert move["position_error_m"] < 0.005
    displacement = scene.data.body("obj").xpos - grasp
    np.testing.assert_allclose(displacement, [0, 0, 0.10], atol=0.005)


def test_move_to_stall_early_stop(scene):
    obj = scene.data.body("obj").xpos.copy()
    before = scene.env.curr_path_length
    res = scene.move_to(obj + [0, 0, -0.20])
    used = scene.env.curr_path_length - before
    assert res["status"] == "partial" and res["reason"] == "stalled"
    assert 0 < used < MAX_MOTION_STEPS // 2


@pytest.mark.parametrize(
    ("success", "native_term"), [(True, False), (False, False), (False, True)]
)
def test_last_native_step(scene, monkeypatch, success, native_term):
    # Use the actual integrator; pin this test instance's horizon to 500 to test boundary precedence.
    scene.max_episode_steps = 500
    scene.env.max_path_length = 500
    original = scene.env.step

    def step(action):
        obs, reward, _term, trunc, info = original(action)
        return obs, reward, native_term, trunc, {**info, "success": success}

    monkeypatch.setattr(scene.env, "step", step)
    scene.env.curr_path_length = 499
    assert scene.advance(np.zeros(3))
    state = scene.state()
    assert state["terminated"] is success and state["truncated"] is (not success)
    assert state["env_steps"] == 500
    assert not scene.advance(np.zeros(3))


@pytest.mark.parametrize("scene", [500], indirect=True)
def test_batch_stops_mid_second_item_at_500(scene):
    tk = R1Toolkit(
        runtime_kwargs={"env": scene, "sam3_client": None},
        primitives=MetaWorldPrimitives,
        instructions="",
        record_artifacts=False,
    )
    scene.env.curr_path_length = 499
    target = (np.asarray(tk._robot_state()["pose"]["xyz"]) + [0, 0, 0.10]) * 100
    res = tk.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "set_gripper", "opening": 1},
                {"action": "move_to", "xyz": target.tolist()},
                {"action": "set_gripper", "opening": 0},
            ]
        },
    )
    assert res.data["executed_count"] == 2 and res.data["stopped_at"] == 1
    assert res.data["stop_reason"] == "truncated"
    assert "opening_error" in res.data["results"][0]
    assert "finger_gap_cm" not in res.data["final_state"]
    assert "jaw_mm" not in res.data["final_state"]
    res_text = json.dumps(res.data, ensure_ascii=False)
    assert "000000" not in res_text and "999999" not in res_text
    for forbidden in ("model_env_steps", "native_total_steps", "init_settle_steps"):
        assert forbidden not in res.data["results"][0]
        assert forbidden not in res.data["final_state"]
    assert scene.env.curr_path_length == 500 and scene.grip_command == -1.0


def test_horizon_exceeds_native_500(scene):
    assert scene.max_episode_steps == 10000
    assert scene.env.max_path_length == 10000
    scene.env.curr_path_length = 499
    for _ in range(3):
        assert scene.advance(np.zeros(3))
    state = scene.state()
    assert state["env_steps"] == 502
    assert state["truncated"] is False


def test_custom_horizon_and_cancellation(scene):
    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        scene.set_gripper(0, check_cancelled=cancel)
    assert scene.state()["env_steps"] == 0
    assert scene.renderer is None

    short = IndexedScene("pick-place-v3", 49, max_episode_steps=10)
    try:
        state = short.set_gripper(0)
        assert state["env_steps"] == 10 and state["truncated"]
        assert short.renderer is None
    finally:
        short.close()


@pytest.fixture
def sawyer_calibration():
    return {
        "coordinate_calibration": {
            "base_xyz": [1, 0, 0],
            "base_rotation": np.eye(3),
            "table_top_xyz": [0, 0, 0.1],
        },
        "jaw_slide_axes_site": [[1, 0, 0]],
        "wrist_to_site_in_site": [0, 0, 1],
    }


def test_corner_camera_preserves_pixel_centres_and_pinhole_axes():
    from components.sim.metaworld.camera import camera_meta, camera_pose

    model = SimpleNamespace(
        cam_fovy=[90],
        stat=SimpleNamespace(extent=2),
        vis=SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=5)),
    )
    data = SimpleNamespace(cam_xmat=[np.eye(3)], cam_xpos=[np.array([1, 2, 3])])
    meta = camera_meta(SimpleNamespace(model=model, data=data), 0, 4)
    np.testing.assert_allclose(
        meta["intrinsics"], [[2, 0, 1.5], [0, 2, 1.5], [0, 0, 1]]
    )
    np.testing.assert_allclose(camera_pose(meta) @ [1, 0, 1, 1], [2, 2, 2, 1])
    assert meta["clip_range"] == [0.02, 10]


def test_reuse_selects_the_new_benchmark_before_reset_without_a_renderer(
    monkeypatch, sawyer_calibration
):
    from unittest.mock import Mock

    from components.sim.metaworld import indexed

    name = "reach-v3"
    env = Mock(curr_path_length=0, max_path_length=indexed.NATIVE_HORIZON)
    benchmark = Mock(
        side_effect=lambda task, seed: SimpleNamespace(
            train_classes={task: lambda: env},
            train_tasks=[f"{seed}/{i}" for i in range(50)],
        )
    )
    monkeypatch.setattr(indexed, "_cached_mt1", benchmark)
    monkeypatch.setattr(IndexedScene, "calibration", lambda _: sawyer_calibration)

    def start(scene, limit):
        scene.env.max_path_length = limit
        scene.task_language = TASK_DESCRIPTIONS[name]
        scene.state = lambda: {
            "tcp_world": [1, 0, 0.1],
            "hand_rotation": np.eye(3),
            "opening": 1.0,
            "finger_gap_m": 0.05,
            "terminated": False,
            "env_steps": 0,
        }
        scene.frame = lambda _: {
            "rgb": np.zeros((3, 4, 3), np.uint8),
            "depth_m": np.ones((3, 4)),
            "intrinsic_K": np.eye(3),
            "extrinsic_cam2world": np.eye(4),
        }

    monkeypatch.setattr(IndexedScene, "_start", start)
    cache = SceneCache()
    try:
        for seed, trial in [(3, 49), (7, 0)]:
            with open_episode(
                {"task_name": name, "seed": trial, "mt1_seed": seed},
                cache=cache,
                max_episode_steps=12,
            ) as kit:
                assert isinstance(kit, R1Toolkit) and kit.init_state_id == trial
                env.set_task.assert_called_with(f"{seed}/{trial}")
                env.reset.assert_called_with(seed=trial)
                assert env.max_path_length == 12 and kit.tool_schemas()
        env.close.assert_not_called()
    finally:
        cache.close()
    env.close.assert_called_once_with()


def test_control_uses_world_targets_and_per_action_steps_without_renderer(
    sawyer_calibration,
):
    def move_to(xyz, check):
        check()
        np.testing.assert_allclose(xyz, [1.2, 0, 0.5])
        return {"env_steps": 4, "status": "reached", "terminated": False}

    def close(opening, check):
        check()
        assert opening == 0
        return {"env_steps": 6, "status": "partial", "terminated": True}

    env = SimpleNamespace(
        calibration=lambda: sawyer_calibration,
        move_to=move_to,
        set_gripper=close,
    )
    arm = MetaWorldPrimitives(env=env, check_cancelled=lambda: None)
    assert arm.move_to([0.2, 0, 0.5]).data == {"status": "reached", "env_steps": 4}
    result = arm.set_gripper(0)
    assert result.data == {"status": "partial", "reason": "terminated", "env_steps": 2}
    assert arm.env_steps == 6 and arm.native_success()
    assert arm.move_to([0, 0, 0]).is_error


def test_task_descriptions():
    assert len(TASK_DESCRIPTIONS) == 50


def test_mt50_registry():
    mw = pytest.importorskip("metaworld")
    assert set(TASK_DESCRIPTIONS) == set(mw.ALL_V3_ENVIRONMENTS)


def test_reuse_resets_task_without_leaking_previous_instructions():
    pytest.importorskip("metaworld")
    cache = SceneCache()
    task = {"task_name": "reach-v3", "seed": 0}
    try:
        with open_episode({**task, "task_language": "A"}, cache=cache) as first:
            scene = first._primitives.env
            assert scene.get_task_language() == "A"
            assert first.initial_observation().data["state"]["step"] == 0
            first.execute_tool(
                "execute_actions",
                {"actions": [{"action": "set_gripper", "opening": 0.5}]},
            )
        with open_episode({**task, "seed": 1}, cache=cache) as second:
            assert second._primitives.env is scene
            assert scene.state()["env_steps"] == 0
            assert second.init_state_id == 1
            assert scene.get_task_language() == TASK_DESCRIPTIONS["reach-v3"]
            assert len(second.initial_observation().images) == 2
    finally:
        cache.close()


def test_mt1_seed_selects_the_benchmark_on_both_open_and_reuse():
    mw = pytest.importorskip("metaworld")
    cache = SceneCache()
    task = {"task_name": "reach-v3", "seed": 2}
    held_out = mw.MT1(task["task_name"], seed=1000)
    native = held_out.train_classes[task["task_name"]]()
    try:
        native.set_task(held_out.train_tasks[2])
        native.seed(2)
        native.reset(seed=2)
        held_task = {**task, "mt1_seed": 1000}
        with open_episode(held_task, cache=cache) as first:
            scene = first._primitives.env
            assert first.init_state_id == 2
            np.testing.assert_array_equal(
                scene.env._last_rand_vec, native._last_rand_vec
            )
            np.testing.assert_array_equal(scene.data.qpos, native.data.qpos)
        with open_episode(task, cache=cache) as clean:
            assert clean._primitives.env is scene
            assert not np.array_equal(scene.env._last_rand_vec, native._last_rand_vec)
        with open_episode(held_task, cache=cache) as restored:
            assert restored._primitives.env is scene
            np.testing.assert_array_equal(
                scene.env._last_rand_vec, native._last_rand_vec
            )
            np.testing.assert_array_equal(scene.data.qpos, native.data.qpos)
    finally:
        native.close()
        cache.close()
