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

"""R1 needs calibrated observations while preserving the default LIBERO client."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from components.sim.libero import env_server
from components.sim.libero.calibration import ControlObservation
from robots.libero.rollout import LiberoEpisodePrimitives, open_episode
from rpent.components.env.scene import SceneCache
from rpent.robots.base import get_robot_spec


@pytest.mark.parametrize("plus", [False, True])
def test_calibration_rides_the_same_step_without_exposing_pixels(plus):
    context = SimpleNamespace(
        vopt=SimpleNamespace(sitegroup=np.ones(6), geomgroup=np.ones(6))
    )
    native = Mock()
    native.sim._render_context_offscreen = context
    native.step.return_value = (
        {"robot0_gripper_qpos": np.array([-0.03, 0.03]), "agentview_image": object()},
        1,
        True,
        {"step": 1},
    )
    measured = ControlObservation(native)
    controller = SimpleNamespace(
        name="OSC_POSE", input_min=-1, input_max=1, output_min=-0.1, output_max=0.1
    )
    gripper = SimpleNamespace(joints=["left", "right"])
    robot = SimpleNamespace(robot_model=SimpleNamespace(root_body="base"))
    world = np.eye(3)
    if plus:
        robot.eef_site_id = 0
        robot.robot_model.eef_name = "wrist"
        robot.gripper = gripper
        robot.controller = controller
        controller.use_delta = True
    else:
        robot.arms = ["right"]
        robot.eef_site_id = {"right": 0}
        robot.robot_model.eef_name = {"right": "wrist"}
        robot.gripper = {"right": gripper}
        robot.part_controllers = {"right": controller}
        controller.input_type = "delta"
        controller.input_ref_frame = "base"
        controller.origin_ori = np.diag([-1, -1, 1])
    native.env = _floor_scene()
    native.env.robots = [robot]
    sim = native.env.sim
    sim.model.joint_name2id = gripper.joints.index
    sim.model.jnt_range = np.array([[0.0, 0.04], [-0.04, 0.0]])
    sim.model.jnt_bodyid = [0, 0]
    sim.model.jnt_axis = np.array([[1, 0, 0], [-1, 0, 0]])
    sim.data.site_xpos = np.array([[1, 2, 3]])
    sim.data.site_xmat = np.array([world])
    sim.data.body_xpos = np.array([[1, 2, 2], [0, 0, 0], [0, 0, 0], [1, 2, 0]])
    sim.data.body_xmat = np.tile(np.eye(3), (4, 1, 1))
    sim.data.body_xmat[0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    measured.reset()
    assert not context.vopt.sitegroup.any()
    np.testing.assert_array_equal(context.vopt.geomgroup, [0, 1, 1, 0, 0, 0])
    action = np.zeros(7)
    observation, reward, done, info = measured.step(action)
    assert (reward, done, info) == (1, True, {"step": 1})
    assert set(observation) == {"control_state"}
    state = observation["control_state"]
    calibration = state["coordinate_calibration"]
    np.testing.assert_equal(calibration["base_xyz"], [1, 2, 0])
    np.testing.assert_equal(calibration["floor_top_xyz"], [0, 0, 0.1])
    assert state["finger_gap_m"] == 0.06
    assert state["max_finger_gap_m"] == pytest.approx(0.08)
    np.testing.assert_array_equal(state["xyz"], [1, 2, 3])
    np.testing.assert_array_equal(state["wrist_to_site_in_site"], [0, 0, 1])
    np.testing.assert_array_equal(state["jaw_slide_axes_site"], [[0, 1, 0], [0, -1, 0]])
    np.testing.assert_array_equal(
        state["control_to_world_rotation"], world if plus else controller.origin_ori
    )
    native.step.assert_called_once_with(action)


def _floor_scene():
    from scipy.spatial.transform import Rotation

    arena = SimpleNamespace(floor_body={"name": "floor"})
    model = SimpleNamespace(
        body_name2id=["wrist", "floor", "leg", "base"].index,
        nbody=4,
        body_parentid=[0, 0, 1, 0],
        ngeom=4,
        geom_bodyid=[2, 2, 1, 3],
        geom_type=[0, 6, 6, 6],
        geom_contype=[1, 1, 0, 1],
        geom_conaffinity=[0] * 4,
        geom_size=np.ones((4, 3)),
    )
    data = SimpleNamespace(
        geom_xmat=[
            np.eye(3),
            Rotation.from_euler("x", 0.4).as_matrix(),
            np.eye(3),
            np.eye(3),
        ],
        geom_xpos=[[0, 0, 0.1], [0, 0, 0.2], [0, 0, 0.3], [0, 0, 0.4]],
    )
    return SimpleNamespace(
        model=SimpleNamespace(mujoco_arena=arena),
        sim=SimpleNamespace(model=model, data=data),
    )


def test_floor_plane_is_not_a_table_or_a_tilted_obstacle():
    native = _floor_scene()
    arena, data = native.model.mujoco_arena, native.sim.data
    kind, point = ControlObservation._support_surface(native)
    assert kind == "floor"
    np.testing.assert_equal(point, [0, 0, 0.1])
    arena.table_body = arena.floor_body
    with pytest.raises(ValueError, match="support collision"):
        ControlObservation._support_surface(native)
    data.geom_xmat[1] = np.eye(3)
    kind, point = ControlObservation._support_surface(native)
    assert kind == "table"
    np.testing.assert_allclose(point, [0, 0, 1.2])


def test_rgbd_reads_surface_depth_without_blending_object_edges(monkeypatch):
    import sys

    modes = SimpleNamespace(mjDEPTH_ZEROFAR=1)
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mjtDepthMap=modes))
    native = Mock()
    rgb = np.ones((1, 4, 3), dtype=np.uint8)
    native.sim.render.return_value = rgb
    context = native.sim._render_context_offscreen
    native.sim.model.camera_name2id.return_value = 7
    context.con.readDepthMap = 0
    # A LIBERO-PRO frame and its metric depths from mujoco.Renderer.
    context.model.stat.extent = 1.0
    context.model.vis.map.znear = 0.01060981611847304
    context.model.vis.map.zfar = 530.490780726692

    def read_pixels(width, height, depth):
        assert (width, height, depth) == (4, 1, True)
        assert context.con.readDepthMap == modes.mjDEPTH_ZEROFAR
        return None, np.array(
            [[0.014167928, 0.013867073, 0.010038043, 0.0]], dtype=np.float32
        )

    context.read_pixels = read_pixels
    camera = ControlObservation(native)
    params = {"width": 4, "height": 1, "camera_name": "agentview"}
    assert camera.render(**params, depth=False) is rgb
    context.render.assert_not_called()
    image, measured = camera.render(**params, depth=True)
    assert image is rgb and context.con.readDepthMap == 0
    np.testing.assert_array_equal(
        measured,
        np.array([[0.7478194, 0.76402044, 1.054877, np.nan]], dtype=np.float32),
    )
    context.render.assert_called_once_with(4, 1, 7, segmentation=True)


@pytest.mark.parametrize("fail", [False, True])
def test_fast_textures_are_private_to_construction(monkeypatch, tmp_path, fail):
    import sys
    from io import BytesIO

    from PIL import Image

    from components.sim.libero.calibration import wrap_factory

    compiler = Mock()
    original = staticmethod(compiler)
    model = type("Model", (), {"from_xml_string": original})
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(MjModel=model))
    source = tmp_path / "table.png"
    Image.new("RGB", (64, 32)).save(source)
    xml = f'<texture file="{source}"/>'

    def factory():
        model.from_xml_string(xml)
        if fail:
            raise RuntimeError("scene error")

    create = wrap_factory(factory, 32)
    if fail:
        with pytest.raises(RuntimeError, match="scene error"):
            create()
    else:
        create()
    assert vars(model)["from_xml_string"] is original
    text, assets = compiler.call_args.args
    [(name, content)] = assets.items()
    assert name in text
    with Image.open(BytesIO(content)) as resized, Image.open(source) as original:
        assert resized.size == (32, 16) and original.size == (64, 32)
    assert list(tmp_path.iterdir()) == [source]


def test_fixture_seed_is_repeatable_and_local_to_reset(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(mjtRndFlag=SimpleNamespace(mjRND_REFLECTION=0)),
    )
    native = Mock()
    context = native.sim._render_context_offscreen
    context.vopt = SimpleNamespace(sitegroup=np.ones(6), geomgroup=np.ones(6))
    context.scn.flags = [1]
    native.reset.side_effect = lambda: np.random.uniform(size=2)
    measured = ControlObservation(native, fast_size=512)
    measured.seed(87)
    native.seed.assert_called_once_with(87)
    before = np.random.get_state()
    first = measured.reset()
    context.update_offscreen_size.assert_called_once_with(512, 512)
    assert context.model.vis.quality.offsamples == 0 and not context.scn.flags[0]
    np.testing.assert_array_equal(first, measured.reset())
    measured.seed(5)
    assert not np.array_equal(first, measured.reset())
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def _environment():
    control = {
        "coordinate_calibration": {
            "base_xyz": [0.1, 0.2, 0.3],
            "base_rotation": np.eye(3),
            "table_top_xyz": [0, 0, 0.4],
        },
        "jaw_slide_axes_site": [[1, 0, 0]],
        "wrist_to_site_in_site": np.array([0.0, 0.0, 0.1]),
        "finger_gap_m": 0.08,
        "max_finger_gap_m": 0.08,
        "rotation": np.eye(3),
        "xyz": np.array([0.5, 0.2, 0.6]),
        "input_min": -np.ones(6),
        "input_max": np.ones(6),
        "output_min": np.full(6, -0.05),
        "output_max": np.full(6, 0.05),
        "control_to_world_rotation": np.eye(3),
    }
    env = Mock()
    env.task_descriptions = ["lift the block"]
    env.reset.return_value = ({"control_state": [control]}, {})
    env.trial_ids = [1]
    return env


def test_episode_uses_existing_facade_and_releases_after_exception(monkeypatch):
    env = _environment()
    factory = Mock(return_value=env)
    monkeypatch.setattr(env_server, "make_env", factory)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with (
        pytest.raises(RuntimeError, match="stop here"),
        get_robot_spec("libero").open_episode(
            {"task": 2, "seed": 1}, max_episode_steps=50
        ) as kit,
    ):
        factory.assert_called_once_with(
            2, 1, "libero_spatial", 50, control_state=True, fast_render_size=512
        )
        env.reset.assert_called_once()
        assert not kit.solved()
        measured = kit.adapter.measure()
        np.testing.assert_allclose(measured.xyz, [0.4, 0, 0.3])
        assert kit.adapter.jaw_mm() == 80
        env.render_camera.assert_not_called()
        raise RuntimeError("stop here")
    env.env.close.assert_called_once_with()


def test_bad_mount_after_reset_is_a_simulator_error(monkeypatch):
    env = _environment()
    env.reset.return_value[0]["control_state"][0]["coordinate_calibration"].pop(
        "base_xyz"
    )
    monkeypatch.setattr(env_server, "make_env", lambda *a, **kw: env)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with pytest.raises(RuntimeError, match="calibration"), open_episode({"task": 0}):
        pytest.fail("invalid mount reached the agent")
    env.env.close.assert_called_once_with()


def test_pose_servo_skips_a_reached_target_and_stops_if_blocked(monkeypatch):
    env = _environment()
    no = np.array([False])
    env.step.return_value = (env.reset.return_value[0], np.zeros(1), no, no, {})
    monkeypatch.setattr(env_server, "make_env", lambda *a, **kw: env)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with open_episode({"task": 2}, max_episode_steps=50) as kit:
        arm = kit.adapter
        assert arm.move_to([0.4, 0, 0.3]).data["status"] == "reached"
        env.step.assert_not_called()
        result = arm.move_to([0.7, 0, 0.3]).data
        assert result["reason"] == "stalled"
        assert result["env_steps"] == env.step.call_count == 15
        # A 3 cm step spans 60% of the controller's 5 cm positive range.
        np.testing.assert_allclose(
            np.asarray(env.step.call_args.args[0]).reshape(-1),
            [0.6, 0, 0, 0, 0, 0, 0],
            atol=1e-8,
        )


def test_gripper_contact_and_rotated_controller_bounds(monkeypatch):
    env = _environment()
    observation = env.reset.return_value[0]
    control = observation["control_state"][0]
    control["control_to_world_rotation"] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    no = np.array([False])
    env.step.return_value = (observation, np.zeros(1), no, no, {})
    monkeypatch.setattr(env_server, "make_env", lambda *_, **kw: env)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with open_episode({"task": 2}) as kit:
        arm = kit.adapter
        assert arm.set_gripper(0.0).data["reason"] == "blocked"
        assert env.step.called and all(
            np.ravel(c.args[0])[-1] == 1 for c in env.step.call_args_list
        )
        assert arm.move_to([0.7, 0, 0.3]).data["reason"] == "stalled"
        np.testing.assert_allclose(
            np.ravel(env.step.call_args.args[0])[:3], [0, -0.6, 0], atol=1e-8
        )
        control["output_min"][:] = -0.001
        with pytest.raises(ValueError, match="bounds"):
            arm.move_to([0.7, 0, 0.3])


def test_render_quality_is_part_of_the_cached_scene(monkeypatch):
    monkeypatch.setattr(env_server, "_task_count", lambda suite: 10)
    make = Mock(side_effect=lambda *a, **kw: _environment())
    monkeypatch.setattr(env_server, "make_env", make)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    monkeypatch.setenv("RPENT_RENDER_QUALITY", " HIGH ")
    cache = SceneCache()
    try:
        for options in ({}, {"render_quality": "fast"}):
            with open_episode({"task": 2}, cache=cache, **options):
                pass
        assert [c.kwargs["fast_render_size"] for c in make.call_args_list] == [
            None,
            512,
        ]
    finally:
        cache.close()


def test_release_when_reset_fails(monkeypatch):
    env = _environment()
    env.reset.side_effect = RuntimeError("reset failed")
    monkeypatch.setattr(env_server, "make_env", Mock(return_value=env))
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with pytest.raises(RuntimeError, match="reset failed"), open_episode({"task": 0}):
        pytest.fail("reset must complete before the caller owns the session")
    env.env.close.assert_called_once_with()


@pytest.mark.parametrize(
    "options", [{"max_episode_steps": 0}, {"render_quality": "unknown"}]
)
def test_no_worker_created_for_invalid_options(monkeypatch, options):
    factory = Mock()
    monkeypatch.setattr(env_server, "make_env", factory)
    with pytest.raises(ValueError), open_episode({"task": 0}, **options):
        pytest.fail("invalid request")
    factory.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", None),
        ("init_state_id", []),
        ("seed", 1.5),
        ("seed", 2**32),
        ("task", True),
        ("task", None),
    ],
)
def test_invalid_trial_raises_before_starting_libero(monkeypatch, field, value):
    launch = Mock(side_effect=AssertionError("launched a worker"))
    monkeypatch.setattr(env_server, "make_env", launch)
    cache = SceneCache()
    with pytest.raises((ValueError, KeyError)):
        with open_episode({"task": 0, field: value}, cache=cache):
            pass
    assert cache.healthy
    launch.assert_not_called()


def test_depth_is_aligned_to_displayed_picture():
    env = Mock()
    env.last_obs = _environment().reset.return_value[0]
    env.last_obs["control_state"] = dict(
        env.last_obs["control_state"][0], finger_gap_m=0.04
    )
    env.render_camera.return_value = (
        np.array([[[10, 0, 0]], [[20, 0, 0]]]),
        np.array([[0.5], [1.0]]),
    )
    env.get_camera_meta.return_value = {"depth_near": 0.1, "depth_far": 1.0}
    primitives = LiberoEpisodePrimitives(env=env, check_cancelled=lambda: None)
    # #460 F5: opening normalizes by compiled max_finger_gap_m (0.08), not initial reset gap (0.04).
    assert primitives.measure().opening == pytest.approx(0.5)
    rgb, depth, _meta = primitives.capture("wrist")
    assert rgb[:, 0, 0].tolist() == [20, 10]
    assert np.isnan(depth[0, 0])
    assert depth[1, 0] == 0.5
    env.render_camera.assert_called_once_with(
        "robot0_eye_in_hand", 512, 512, depth=True
    )


def test_libero_and_r1_use_the_same_camera_frame():
    from rpent.spatial.projection import back_project_pixels, world_from_depth

    k = [[2, 0, 1], [0, 4, 0.5], [0, 0, 1]]
    extrinsic = [
        [0, -1, 0, 3],
        [1, 0, 0, -2],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    ]
    depth = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    rows, cols = np.indices(depth.shape)
    x = (cols - 1) * depth / 2
    y = (rows - 0.5) * depth / 4
    world = np.stack((3 - y, x - 2, depth + 1), axis=-1)
    np.testing.assert_allclose(
        world_from_depth(depth, k, extrinsic, camera_axes="opencv"), world, rtol=1e-13
    )
    np.testing.assert_allclose(
        back_project_pixels(
            depth, rows.ravel(), cols.ravel(), k, extrinsic, camera_axes="opencv"
        ),
        world.reshape(-1, 3),
    )


@pytest.mark.parametrize(
    ("success", "limited"), [(True, True), (True, False), (False, True)]
)
def test_episode_reports_one_terminal_reason(monkeypatch, success, limited):
    env = _environment()
    env.step.return_value = (
        env.reset.return_value[0],
        np.array([success]),
        np.array([success]),
        np.array([limited]),
        {},
    )
    monkeypatch.setattr(env_server, "make_env", lambda *a, **kw: env)
    monkeypatch.setenv("LIBERO_TYPE", "standard")
    with open_episode({"task": 2}, max_episode_steps=1 if limited else 2) as kit:
        action = {"action": "set_gripper", "opening": 0.0}
        data = kit.execute_tool("execute_actions", {"actions": [action, action]}).data
        assert env.step.call_count == 1
        assert data["final_state"]["truncated"] is (not success)
        assert kit.completion_result() == {
            "status": "completed",
            "success": success,
            "truncated": not success,
        }


@pytest.mark.parametrize(
    "variant,suffix,workers", [("pro", None, 1), ("pro", "all", 3), ("plus", None, 3)]
)
def test_scene_reuse_depends_on_the_bddl_file(monkeypatch, variant, suffix, workers):
    monkeypatch.setattr(env_server, "_task_count", lambda suite: 10)
    monkeypatch.setenv("LIBERO_TYPE", variant)
    monkeypatch.delenv("LIBERO_SUFFIX", raising=False)
    monkeypatch.delenv("LIBERO_PERTURBATION", raising=False)
    if suffix:
        monkeypatch.setenv("LIBERO_SUFFIX", suffix)
    monkeypatch.delenv("LIBERO_ROBOT_BASE", raising=False)
    created = []

    def create(task, seed, *args, **kwargs):
        env = _environment()
        env.seed = env.cfg.seed = seed
        created.append(env)
        return env

    monkeypatch.setattr(env_server, "make_env", create)
    cache = SceneCache()
    try:
        for seed in (1, 1, 6, 1):
            with open_episode({"task": 2, "seed": seed}, cache=cache):
                assert created[-1].cfg.seed == created[-1].seed == seed
        assert len(created) == workers
        monkeypatch.setenv("LIBERO_ROBOT_BASE", "Panda")
        with open_episode({"task": 2, "seed": 1}, cache=cache):
            pass
    finally:
        cache.close()
    assert len(created) == workers + 1
    assert sum(env.reset.call_count for env in created) == 5
    for env in created:
        env.env.close.assert_called_once()
