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


"""Offline DROID calibration, subtask and replay checks."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from robots.robolab import absolute_ik, r1
from robots.robolab.absolute_ik import (
    _FAST_KIT_FLAGS as RL_FAST_KIT_FLAGS,
)
from robots.robolab.absolute_ik import (
    RoboLabEpisode,
    RoboLabEpisodeRuntime,
    _apply_fast_render_cfg,
    _apply_single_env_physx_cfg,
    episode_status,
    require_isaac_eula,
)
from robots.robolab.geometry import inner_pad_center, root_control_action
from robots.robolab.r1 import RoboLabPrimitives, open_episode
from rpent.r1.scene import SceneCache
from rpent.r1.server import EpisodeService, OpenRequest


@pytest.fixture
def droid():
    motion = {
        "status": {
            "step": 0,
            "success": False,
            "truncated": False,
            "terminated": False,
            "score": 0.25,
        },
        "tcp_world_xyz": [0, 0, 0.2],
        "flange_world_xyz": [0, 0, 0.1],
        "flange_quaternion_wxyz": [1, 0, 0, 0],
        "opening": 0.5,
        "pad_centres_world_m": [[0.01, 0, 0.2], [-0.01, 0, 0.2]],
    }
    return SimpleNamespace(
        get_env_meta=lambda: {
            "cameras": ["wrist_cam"],
            "native_max_episode_steps": 100,
        },
        get_motion_state=lambda: motion,
        coordinate_calibration=lambda: {
            "coordinate_calibration": {
                "base_xyz": [0, 0, 0],
                "base_rotation": np.eye(3),
                "table_top_xyz": [0, 0, 0],
            },
            "left_to_right_in_flange": [1, 0, 0],
            "flange_to_tcp_in_flange": [0, 0, 0.1],
        },
    )


@pytest.mark.parametrize(
    ("width", "limit", "native", "expected"),
    [
        (640, None, False, 640),
        (768, None, False, 640),
        (1920, 1024, False, 1024),
        (1920, 1024, True, 1920),
    ],
)
def test_robolab_wrist_view_without_sam3_uses_the_requested_limit(
    droid, width, limit, native, expected
):
    from components.tools.r1.toolkit import bind_episode

    _add_camera(droid, width)
    with bind_episode(
        RoboLabPrimitives,
        droid,
        Path(r1.__file__).parent / "prompts/r1.md",
        init_state_id=1,
        max_episode_steps=120,
        image_size=limit,
        native_image_size=native,
    ) as kit:
        instructions, _ = kit.render_prompts()
        assert "back_project" in instructions and "segment" not in instructions
        [image] = kit.initial_observation().images
        with Image.open(BytesIO(image)) as view:
            assert view.size == (expected, expected * 9 // 16)


def _add_camera(droid, width=64):
    shape = (width * 9 // 16, width)
    frame = {
        "color": np.zeros((*shape, 3), dtype=np.uint8),
        "distance_to_image_plane": np.ones(shape, dtype=np.float32),
        "intrinsic_matrix": np.eye(3),
        "camera_to_world": np.eye(4),
    }
    droid.get_task_language = lambda: "Open the drawer"
    droid.get_obs = lambda: {
        "status": droid.get_motion_state()["status"],
        "vision": {"wrist_cam": frame},
    }


@pytest.mark.parametrize("record", [False, True])
def test_action_snapshot_uses_post_render_verdict(droid, tmp_path, record):
    from components.tools.r1.toolkit import bind_episode

    _add_camera(droid)
    motion = droid.get_motion_state()
    initial = droid.get_obs

    def step(xyz, quat, opening, expected_step):
        motion["status"] = dict(motion["status"], step=expected_step + 1)
        motion["opening"] = opening
        return motion

    def render():
        frame = initial()
        if motion["status"]["step"]:
            frame["status"] = dict(
                motion["status"],
                truncated=True,
                score=0,
                env_end_reason="physics_diverged",
            )
        return frame

    droid.step_to, droid.get_obs = step, render
    with bind_episode(
        RoboLabPrimitives,
        droid,
        Path(r1.__file__).parent / "prompts/r1.md",
        init_state_id=1,
        max_episode_steps=100,
        record_artifacts=record,
        output_dir=tmp_path,
    ) as kit:
        kit.initial_observation()
        previous = kit._primitives.latest_snapshot
        response = kit.execute_tool(
            "execute_actions",
            {
                "actions": [{"action": "set_gripper", "opening": 0}],
                "observe": "wrist_cam",
            },
        ).data
        if record:
            # Skip video export. This test checks the saved steps.
            kit._primitives.frames.clear()
            assert not kit._state.get(0).truncated
            assert kit._state.get(1).truncated
        assert previous.state["env_steps"] == 0 and not previous.truncated
        assert kit.truncated and kit.completion_result()["truncated"]
        assert response["final_state"]["truncated"]
        assert (
            response["status"] == "stopped" and response["stop_reason"] == "truncated"
        )


def test_render_divergence_finishes_the_current_request(rt, droid, monkeypatch):
    from fastapi import HTTPException

    from rpent.r1.server import ExecuteRequest

    _add_camera(droid)
    frame = droid.get_obs()
    frame["status"] = dict(
        frame["status"], truncated=True, score=0, env_end_reason="physics_diverged"
    )
    droid.get_obs = lambda: frame
    monkeypatch.setattr(r1, "RoboLabEpisodeRuntime", lambda **_: rt)
    rt.open_episode = Mock(return_value=droid)
    service = EpisodeService("robolab", open_episode, timeout_s=30, options={})
    try:
        request = OpenRequest(task={"task_name": "BananaInBowlTask", "seed": 1})
        opening = service.open(request, False, "test")
        assert opening["done"] and opening["truncated"]
        assert not opening["success"] and opening["progress_score"] == 0
        with pytest.raises(HTTPException) as exc:
            service.execute("test", ExecuteRequest(name="view_env"), False)
        assert exc.value.status_code == 409
    finally:
        service.close()


@pytest.mark.parametrize(
    "failure", ["disconnect", "open", "reset", "divergence", "camera"]
)
def test_worker_never_restarts_kit_after_losing_a_scene(
    rt, droid, monkeypatch, failure
):
    from fastapi import HTTPException

    _add_camera(droid)
    rt._app.close = shutdown = Mock()
    rt.open_episode = Mock(return_value=droid)
    launch = Mock(return_value=rt)
    monkeypatch.setattr(r1, "RoboLabEpisodeRuntime", launch)
    service = EpisodeService("robolab", open_episode, timeout_s=30, options={})
    req = OpenRequest(task={"task_name": "BananaInBowlTask", "seed": 1})
    try:
        if failure != "open":
            service.open(req, False, "first")
            service.drop_session("first")
        if failure in ("open", "reset"):
            rt.open_episode.side_effect = RuntimeError("bad scene")
            with pytest.raises(RuntimeError, match="bad scene"):
                service.open(req, False, "lost")
        elif failure == "camera":
            droid.get_obs = Mock(side_effect=RuntimeError("bad camera"))
            with pytest.raises(RuntimeError, match="bad camera"):
                service.open(req, False, "lost")
        else:
            service.open(req, False, "lost")
            if failure == "divergence":
                rt._scene_failed = True
                assert service.drop_session("lost")["ok"]
            else:
                service.discard("lost")

        assert service.health()["active_sessions"] == 0
        shutdown.assert_not_called()
        if failure in ("disconnect", "camera"):
            assert service.health()["healthy"]
            _add_camera(droid)
            service.open(req, False, "next")
        else:
            assert not service.health()["healthy"]
            with pytest.raises(HTTPException) as error:
                service.open(req, False, "next")
            assert error.value.status_code == 503
        launch.assert_called_once()
    finally:
        service.close()
    shutdown.assert_called_once_with()


def test_divergence_on_unwind_requires_restart(rt, droid, monkeypatch):
    _add_camera(droid)
    monkeypatch.setattr(r1, "RoboLabEpisodeRuntime", Mock(return_value=rt))
    rt.open_episode = Mock(return_value=droid)
    cache = SceneCache()
    try:
        with (
            pytest.raises(RuntimeError, match="lost"),
            open_episode({"task_name": "BananaInBowlTask", "seed": 1}, cache=cache),
        ):
            rt._scene_failed = True
            raise RuntimeError("lost")
        assert not cache.healthy
    finally:
        cache.close()


@pytest.fixture
def lab_service(rt, droid, monkeypatch):
    """Use the real scene lifecycle with a stand-in for the Isaac runtime."""
    _add_camera(droid)
    monkeypatch.setattr(r1, "RoboLabEpisodeRuntime", lambda **kw: rt)
    monkeypatch.setattr(absolute_ik, "RoboLabEpisode", Mock(return_value=droid))
    cfg = SimpleNamespace(
        scene=SimpleNamespace(
            **{name: SimpleNamespace(data_types=[]) for name in r1.CAMERAS}
        ),
        sim=SimpleNamespace(dt=0.02),
        decimation=2,
        episode_length_s=1.0,
        instruction="Open the drawer",
    )
    env = SimpleNamespace(
        cfg=cfg,
        scene={name: Mock() for name in r1.CAMERAS},
        action_manager=Mock(),
        reset=Mock(),
        reset_eval_state=Mock(),
        sim=Mock(),
        close=Mock(),
        max_episode_length=100,
    )
    env.action_manager.get_term.return_value.cfg.controller.ik_params = {}
    native = Mock()
    native.create_env.return_value = (env, cfg)
    native.parse_env_cfg.return_value = cfg
    native.instruction_text = str
    for module in (
        "robolab.constants",
        "robolab.registrations.droid.auto_env_registrations_abs_ik",
        "robolab.core.environments.config",
        "robolab.core.environments.runtime",
        "robolab.core.world.world_state",
        "robolab.core.task.instruction",
        "omni",
    ):
        monkeypatch.setitem(sys.modules, module, native)
    monkeypatch.setitem(sys.modules, "omni.usd", native.usd)
    service = EpisodeService("robolab", open_episode, timeout_s=30, options={})
    try:
        yield service, native, env
    finally:
        service.close()


@pytest.mark.parametrize("failure", [FileNotFoundError, KeyError, ValueError])
def test_invalid_lab_task_does_not_unload_the_previous_scene(lab_service, failure):
    from fastapi import HTTPException

    service, native, env = lab_service
    bad = OpenRequest(task={"task_name": "MissingTask", "seed": 0})
    lookup = (
        native.auto_register_droid_abs_ik_envs
        if failure is FileNotFoundError
        else native.parse_env_cfg
    )
    previous = None
    for seed in (0, 1):
        lookup.side_effect = failure("unknown")
        with pytest.raises(HTTPException) as error:
            service.open(bad, False, "missing")
        assert error.value.status_code == 422 and service.health()["healthy"]
        if previous is None:
            native.clear_output_dir.assert_called_once_with()
            assert not Path(native.set_output_dir.call_args.args[0]).exists()
        else:
            native.set_output_dir.assert_called_with(previous)
        lookup.side_effect = None
        good = OpenRequest(task={"task_name": "BananaInBowlTask", "seed": seed})
        service.open(good, False, "ok")
        service.drop_session("ok")
        previous = native.set_output_dir.call_args.args[0]
        env.reset.assert_called_with(seed=seed)
    native.create_env.assert_called_once()
    env.close.assert_not_called()


@pytest.mark.parametrize("failure", [ValueError, KeyError])
def test_failed_lab_calibration_is_not_a_bad_task(lab_service, failure):
    service, native, env = lab_service
    absolute_ik.RoboLabEpisode.side_effect = failure("missing table")
    request = OpenRequest(task={"task_name": "BananaInBowlTask", "seed": 1})
    with pytest.raises(RuntimeError, match="missing table") as error:
        service.open(request, False, "broken")
    assert isinstance(error.value.__cause__, failure)
    assert not service.health()["healthy"]
    env.close.assert_called_once_with()
    assert not Path(native.set_output_dir.call_args.args[0]).exists()


def test_bad_jaw_calibration_after_reset_stops_the_worker(lab_service, droid):
    service, _, env = lab_service
    calibration = droid.coordinate_calibration()
    calibration["left_to_right_in_flange"] = [0, 0, 1]
    droid.coordinate_calibration = lambda: calibration
    request = OpenRequest(task={"task_name": "BananaInBowlTask", "seed": 1})
    with pytest.raises(RuntimeError, match="not perpendicular"):
        service.open(request, False, "broken")
    env.close.assert_called_once_with()
    assert not service.health()["healthy"]


@pytest.fixture
def wrist_episode(rt, monkeypatch):
    robot, camera, wrist = Mock(), Mock(), Mock()
    robot.body_names = [
        "panda_link0",
        "base_link",
        "left_inner_finger",
        "right_inner_finger",
    ]
    robot.joint_names = ["finger_joint"]
    robot.data = SimpleNamespace(
        body_pos_w=np.array(
            [[[1, 0, 0], [1, 0, 0.1], [1, 0.02, 0.2], [1, -0.02, 0.2]]]
        ),
        body_quat_w=np.tile([1.0, 0, 0, 0], (1, 4, 1)),
        joint_pos=np.zeros((1, 1)),
        root_pos_w=np.array([[1.0, 0, 0]]),
        root_quat_w=np.array([[1.0, 0, 0, 0]]),
    )
    camera.data.output = {
        "rgb": np.zeros((1, 9, 16, 4), np.uint8),
        "distance_to_image_plane": np.ones((1, 9, 16, 1)),
    }
    camera.data.intrinsic_matrices = np.eye(3)[None]
    env = SimpleNamespace(
        scene={"robot": robot, "wrist_cam": camera},
        cfg=Mock(),
        get_env_results=lambda: [{"success": None}],
    )
    wrist.GetParent.return_value.GetName.return_value = "base_link"
    wrist.GetLocalTransformation.return_value = np.eye(4)
    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(UsdGeom=SimpleNamespace(Xformable=lambda p: p)),
    )
    monkeypatch.setattr(absolute_ik, "_prim", lambda *a, **kw: wrist)
    monkeypatch.setattr(absolute_ik, "_pad_offsets", lambda _: np.zeros((2, 3)))
    monkeypatch.setattr(absolute_ik, "_table_top", lambda *a, **kw: np.zeros(3))
    return RoboLabEpisode(
        env, "Pick", {"max_episode_steps": 10}, ("wrist_cam",), runtime=rt
    )


def test_wrist_follows_live_flange_and_world_target_is_sent_once(rt, wrist_episode):
    episode = wrist_episode
    rt.step = Mock()
    episode.step_to([1.2, 0, 0.3], [1, 0, 0, 0], 0.1, 0)
    with pytest.raises(ValueError, match="step mismatch"):
        episode.step_to([1.2, 0, 0.3], [1, 0, 0, 0], 0.1, 0)
    assert rt.step.call_count == 1
    np.testing.assert_allclose(rt.step.call_args.args[0][:3], [0.2, 0, 0.3])
    episode.robot.data.body_pos_w[0, 1, 1] = 0.4
    frame = episode.get_obs()["vision"]["wrist_cam"]
    np.testing.assert_allclose(frame["camera_to_world"][:3, 3], [1, 0.4, 0.1])
    assert frame["color"].shape == (9, 16, 3)
    assert frame["distance_to_image_plane"].shape == (9, 16)


@pytest.mark.parametrize("field", ["joint_pos", "body_quat_w", "body_pos_w"])
def test_divergence_preserves_wrist_pose_and_stops_the_scene(rt, wrist_episode, field):
    episode = wrist_episode
    stable = episode.get_motion_state()
    wrist = episode.get_obs()["vision"]["wrist_cam"]["camera_to_world"]
    data = getattr(episode.robot.data, field)
    data[0] = 0 if field == "body_quat_w" else np.nan
    if field == "joint_pos":
        episode.get_motion_state()
    observation = episode.get_obs()
    np.testing.assert_equal(
        observation["vision"]["wrist_cam"]["camera_to_world"], wrist
    )
    assert observation["status"]["env_end_reason"] == "physics_diverged"
    state = episode.get_motion_state()
    np.testing.assert_equal(state["tcp_world_xyz"], stable["tcp_world_xyz"])
    assert state["status"]["truncated"] and not state["status"]["success"]
    assert state["status"]["env_end_reason"] == "physics_diverged" and rt.failed


def test_absolute_target_uses_the_root_frame_and_mirrored_pad_faces():
    axes = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    action = root_control_action(
        np.array([1.0, 0.1, 0.2]), axes, 0.2, np.array([1.0, 0.0, 0.0]), axes
    )
    np.testing.assert_allclose(action, [0.1, 0, 0.2, 1, 0, 0, 0, 1])
    pads = np.array(
        [
            [x, y, z]
            for x in (0.0, 0.01)
            for y, z in ((-0.01, 0), (0.01, 0), (0.01, 0.02), (-0.01, 0.02))
        ]
    )
    point = inner_pad_center(
        pads, [[0, 1, 2, 3], [7, 6, 5, 4]], np.array([0.05, 0, 0.01])
    )
    np.testing.assert_allclose(point, [0.01, 0, 0.01])


def test_droid_moves_the_pad_midpoint_and_holds_it_while_closing(droid):
    motion = droid.get_motion_state()

    def step(xyz, quat, opening, expected_step):
        assert expected_step == motion["status"]["step"]
        motion["status"]["step"] += 1
        motion.update(
            flange_world_xyz=xyz,
            flange_quaternion_wxyz=quat,
            tcp_world_xyz=xyz + [0, 0, 0.1],
            opening=opening,
        )
        return motion

    droid.step_to = step
    arm = RoboLabPrimitives(env=droid, check_cancelled=lambda: None)
    assert arm.move_to([0.05, 0, 0.2]).data["status"] == "reached"
    assert arm.set_gripper(0).data["status"] == "reached"
    np.testing.assert_allclose(motion["flange_world_xyz"], [0.05, 0, 0.1])
    assert motion["opening"] == 0


def test_divergent_droid_truncates_and_forgets_progress(droid):
    motion = droid.get_motion_state()

    def diverge(*args, **kwargs):
        motion["status"].update(
            step=1, env_end_reason="physics_diverged", truncated=True
        )
        return motion

    droid.step_to = diverge
    arm = RoboLabPrimitives(env=droid, check_cancelled=lambda: None)
    assert arm.move_to([0.05, 0, 0.2]).data["reason"] == "truncated"
    assert arm.env_steps == 1 and arm.progress() == 0 and not arm.native_success()


def test_shoulder_selection_is_checked_before_launch(monkeypatch):
    task = {"task_name": "BananaInBowlTask", "seed": 3}
    monkeypatch.delenv("RPENT_ROBOLAB_RANDOMIZE_SHOULDER", raising=False)
    assert r1._shoulder_camera(task) == "over_shoulder_left_camera"
    assert r1._shoulder_camera(
        dict(task, shoulder_camera="random")
    ) == r1._shoulder_camera(dict(task, randomize_shoulder_camera=True))
    with (
        pytest.raises(ValueError, match="shoulder_camera"),
        open_episode(dict(task, shoulder_camera="unknown")),
    ):
        pytest.fail("Invalid camera started a scene")


def test_reuse_extends_and_restores_isaac_time_without_losing_the_r1_cutoff(rt):
    rt._step_dt = 0.02
    rt._native_episode_length_s = 8.0
    cfg = SimpleNamespace()
    rt._set_horizon(cfg, 1000)
    assert cfg.episode_length_s == 20.0
    rt._set_horizon(cfg, 50)
    assert cfg.episode_length_s == 8.0
    assert episode_status(50, 50, None)["truncated"]
    assert not episode_status(50, 50, True)["truncated"]


def test_unconfirmed_motion_does_not_claim_a_native_termination(droid):
    def lost(*args, **kwargs):
        raise ConnectionError("lost reply")

    droid.step_to = lost
    arm = RoboLabPrimitives(env=droid, check_cancelled=lambda: None)
    assert arm.progress() == 0.25
    with pytest.raises(ConnectionError, match="lost reply"):
        arm.set_gripper(0.9)
    state = arm.robot_state()
    assert arm.ended and arm.infrastructure_error and state["state_stale"]
    assert not state["terminated"] and not state["truncated"]
    assert arm.progress() == 0.0


def test_robolab_single_env_physx_shrinks_1gib_buffers_without_touching_solver() -> (
    None
):
    physx = SimpleNamespace(
        gpu_temp_buffer_capacity=2**30,
        gpu_heap_capacity=2**30,
        gpu_collision_stack_size=2**30,
        gpu_max_rigid_contact_count=2**23,
        gpu_max_rigid_patch_count=5 * 2**15,
        gpu_found_lost_pairs_capacity=2**21,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**21,
        gpu_max_soft_body_contacts=2**20,
        gpu_max_particle_contacts=2**20,
        gpu_max_num_partitions=8,
        solver_type=1,
        bounce_threshold_velocity=0.2,
        friction_offset_threshold=0.04,
        enable_stabilization=True,
    )
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1),
        sim=SimpleNamespace(physx=physx),
    )
    _apply_single_env_physx_cfg(cfg)
    assert physx.gpu_temp_buffer_capacity == 16 * 1024**2
    assert physx.gpu_heap_capacity == physx.gpu_collision_stack_size == 32 * 1024**2
    assert physx.gpu_max_rigid_contact_count == 2**19
    assert physx.gpu_max_num_partitions == 4
    assert physx.solver_type == 1
    assert physx.bounce_threshold_velocity == pytest.approx(0.2)
    assert physx.friction_offset_threshold == pytest.approx(0.04)
    assert physx.enable_stabilization is True

    # Already-smaller buffer capacities must never be inflated, and num_envs > 1 is untouched.
    small_physx = SimpleNamespace(gpu_heap_capacity=2**20)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=1),
            sim=SimpleNamespace(physx=small_physx),
        )
    )
    assert small_physx.gpu_heap_capacity == 2**20

    multi_physx = SimpleNamespace(gpu_heap_capacity=2**30)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=16),
            sim=SimpleNamespace(physx=multi_physx),
        )
    )
    assert multi_physx.gpu_heap_capacity == 2**30


def test_robolab_fast_render_cfg_preserves_nrd_denoiser_and_shrinks_dlss_and_viewer() -> (
    None
):
    assert not any("texturestreaming" in f.lower() for f in RL_FAST_KIT_FLAGS)
    render_cfg = SimpleNamespace(
        rendering_mode=None,
        dlss_mode=1,
        enable_dl_denoiser=True,
        enable_dlssg=True,
        enable_global_illumination=True,
        enable_reflections=True,
        enable_ambient_occlusion=True,
        enable_shadows=True,
    )
    viewer_cfg = SimpleNamespace(resolution=(1280, 720))
    cfg = SimpleNamespace(
        sim=SimpleNamespace(render=render_cfg),
        viewer=viewer_cfg,
    )
    _apply_fast_render_cfg(cfg)
    assert render_cfg.rendering_mode == "balanced"
    assert render_cfg.dlss_mode == 0
    assert type(render_cfg.dlss_mode) is int
    assert render_cfg.enable_dl_denoiser is True
    assert render_cfg.enable_global_illumination is True
    assert render_cfg.enable_dlssg is False
    assert render_cfg.enable_reflections is False
    assert render_cfg.enable_ambient_occlusion is False
    assert render_cfg.enable_shadows is True
    assert viewer_cfg.resolution == (64, 64)


@pytest.fixture
def rt(monkeypatch):
    app = SimpleNamespace(update=lambda: None, close=lambda: None)
    launcher = SimpleNamespace(AppLauncher=lambda **kw: SimpleNamespace(app=app))
    monkeypatch.setitem(sys.modules, "isaaclab.app", launcher)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setattr("robots.robolab.absolute_ik.require_isaac_eula", lambda: None)
    return RoboLabEpisodeRuntime()


def test_robolab_reset_scene_restores_ik_lambda_and_resets_recorders(rt) -> None:
    rt._render_dirty = False
    calls: list[tuple[str, Any]] = []
    ik_params = {"lambda_val": 0.25}
    term_cfg = SimpleNamespace(controller=SimpleNamespace(ik_params=ik_params))
    fake_env = SimpleNamespace(
        reset_eval_state=lambda: calls.append(("reset_eval_state", None)),
        reset=lambda seed=None: calls.append(("reset", seed)),
        action_manager=SimpleNamespace(
            get_term=lambda name: (
                SimpleNamespace(cfg=term_cfg) if name == "arm_action" else None
            )
        ),
        recorder_manager=SimpleNamespace(
            clear=lambda: calls.append(("recorder_clear", None)),
            _terms={
                "subtask": SimpleNamespace(
                    subtask_state_machines=[
                        SimpleNamespace(
                            subtasks=[1, 2],
                            reset=lambda: calls.append(("sm_reset", None)),
                        )
                    ],
                    reset=lambda env_ids=None: calls.append(
                        (
                            "subtask_reset",
                            list(env_ids or []),
                        )
                    ),
                    infos=[{"score": 0.8}],
                    _final_infos=[{"score": 0.8}],
                )
            },
        ),
    )
    rt._scene = fake_env

    rt._reset_scene(42)

    assert ik_params["lambda_val"] == pytest.approx(0.01)
    assert ("recorder_clear", None) in calls
    assert ("reset_eval_state", None) in calls
    assert ("reset", 42) in calls
    assert ("subtask_reset", [0]) in calls
    assert fake_env.recorder_manager._terms["subtask"].infos[0]["score"] == 0.0
    assert rt._render_dirty is True


def test_robolab_reset_scene_restores_articulation_targets_ik_controller_and_predicate_state(
    monkeypatch,
    rt,
) -> None:
    class _FakeTensor:
        def __init__(self, vals: list[float]) -> None:
            self.vals = list(vals)

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.vals)

        def zero_(self) -> _FakeTensor:
            self.vals = [0.0 for _ in self.vals]
            return self

    pos_targets: list[list[float]] = []
    vel_targets: list[list[float]] = []
    eff_targets: list[list[float]] = []
    ik_resets: list[bool] = []
    proc_act = _FakeTensor([1.5, -2.0])
    fake_art = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=_FakeTensor([0.1, 0.2, 0.3]),
            default_joint_vel=_FakeTensor([0.0, 0.0, 0.0]),
        ),
        set_joint_position_target=lambda t: pos_targets.append(list(t.vals)),
        set_joint_velocity_target=lambda t: vel_targets.append(list(t.vals)),
        set_joint_effort_target=lambda t: eff_targets.append(list(t.vals)),
    )
    fake_ws_mod = SimpleNamespace(
        _global_world=SimpleNamespace(_predicate_state={"latched_goal": {"done": True}})
    )
    monkeypatch.setitem(sys.modules, "robolab.core.world.world_state", fake_ws_mod)

    rt._render_dirty = False
    rt._scene = SimpleNamespace(
        scene=SimpleNamespace(articulations={"robot": fake_art}),
        reset_eval_state=lambda: None,
        reset=lambda seed=None: None,
        action_manager=SimpleNamespace(
            get_term=lambda name: SimpleNamespace(
                cfg=SimpleNamespace(
                    controller=SimpleNamespace(ik_params={"lambda_val": 0.05})
                ),
                _ik_controller=SimpleNamespace(reset=lambda: ik_resets.append(True)),
                _processed_actions=proc_act,
            )
        ),
        recorder_manager=None,
    )

    rt._reset_scene(7)

    assert pos_targets == [[0.1, 0.2, 0.3]]
    assert vel_targets == [[0.0, 0.0, 0.0]]
    assert eff_targets == [[0.0, 0.0, 0.0]]
    assert ik_resets == [True]
    assert proc_act.vals == [0.0, 0.0]
    assert fake_ws_mod._global_world._predicate_state == {}


def test_robolab_resets_only_the_requested_subtask_history():
    from robots.robolab.absolute_ik import (
        _read_subtask_score,
        _reset_subtask_tracker,
    )

    called_reset = []
    sm0 = SimpleNamespace(get_total_score=lambda: 0.75, subtasks=["s1", "s2"])
    sm1 = SimpleNamespace(get_total_score=lambda: 0.5, subtasks=["s1", "s2"])
    term = SimpleNamespace(
        subtask_state_machines=[sm0, sm1],
        reset=lambda env_ids=None: called_reset.append(list(env_ids)),
        infos=[{"score": 0.75}, {"score": 0.5}],
        _final_infos=[{"score": 0.75}, {"score": 0.5}],
        _last_error_infos=[{"err": 1}, {"err": 2}],
        _last_error_scores=[0.75, 0.5],
    )
    fake_env = SimpleNamespace(
        recorder_manager=SimpleNamespace(_terms={"record_subtask_completion": term})
    )
    assert _read_subtask_score(fake_env, 0) == pytest.approx(0.75)
    _reset_subtask_tracker(fake_env, [0])
    assert called_reset == [[0]]
    assert term.infos[0]["score"] == 0.0 and term.infos[0]["total"] == 2
    assert term.infos[1] == {"score": 0.5}
    assert term._final_infos[0] is None and term._final_infos[1] == {"score": 0.5}
    assert term._last_error_infos[0] is None and term._last_error_infos[1] == {"err": 2}
    assert term._last_error_scores[0] == 0.0 and term._last_error_scores[1] == 0.5


def test_requires_accepted_isaac_terms(monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    with pytest.raises(RuntimeError, match="EULA"):
        with open_episode({"task_name": "BananaInBowlTask", "seed": 0}):
            pytest.fail("opened without acceptance")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "Y")
    require_isaac_eula()


def test_stage_reset_failure_is_fatal_and_still_releases_scratch(monkeypatch, rt):
    rt._scene = SimpleNamespace(close=Mock())
    rt._scratch = scratch = Mock()
    monkeypatch.setitem(sys.modules, "robolab.core.environments.runtime", Mock())
    monkeypatch.setitem(sys.modules, "robolab.core.world.world_state", Mock())
    omni = Mock()
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni.usd)
    rt._app.update = Mock(side_effect=RuntimeError("stage reset failed"))
    with pytest.raises(RuntimeError, match="stage reset failed"):
        rt.release_scene()
    assert rt.failed
    scratch.cleanup.assert_called_once_with()


def test_release_scene_closes_all_resources_on_teardown_error(monkeypatch, rt):
    calls = []
    rt._scene = SimpleNamespace(close=lambda: calls.append("close"))
    rt._scratch = SimpleNamespace(cleanup=lambda: calls.append("scratch"))

    def end_episode(env):
        calls.append("end")
        raise RuntimeError("native cleanup failed")

    monkeypatch.setitem(
        sys.modules,
        "robolab.core.environments.runtime",
        SimpleNamespace(end_episode=end_episode),
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.world.world_state",
        SimpleNamespace(clear_world_cache=lambda: calls.append("world")),
    )
    with pytest.raises(RuntimeError, match="native cleanup failed"):
        rt.release_scene()
    rt.release_scene()
    assert calls == ["end", "close", "world", "scratch"]
