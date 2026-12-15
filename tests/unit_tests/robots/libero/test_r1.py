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
from robots.libero.r1 import LiberoEpisodePrimitives, open_episode


def test_calibration_rides_the_same_step_without_exposing_pixels(monkeypatch):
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
    monkeypatch.setattr(measured, "_control_state", lambda: {"xyz": [1, 2, 3]})
    measured.reset()
    assert not context.vopt.sitegroup.any()
    np.testing.assert_array_equal(context.vopt.geomgroup, [0, 1, 1, 0, 0, 0])
    action = np.zeros(7)
    observation, reward, done, info = measured.step(action)
    assert (reward, done, info) == (1, True, {"step": 1})
    assert observation == {"control_state": {"xyz": [1, 2, 3], "finger_gap_m": 0.06}}
    native.step.assert_called_once_with(action)


def test_fixture_seed_is_repeatable_and_local_to_reset():
    native = Mock()
    native.sim._render_context_offscreen = SimpleNamespace(
        vopt=SimpleNamespace(sitegroup=np.ones(6), geomgroup=np.ones(6))
    )
    native.reset.side_effect = lambda: np.random.uniform(size=2)
    measured = ControlObservation(native)
    measured.seed(87)
    native.seed.assert_called_once_with(87)
    before = np.random.get_state()
    first = measured.reset()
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
        open_episode({"task": 2, "seed": 1}, max_episode_steps=50) as kit,
    ):
        factory.assert_called_once_with(
            2, 1, "libero_spatial", 50, control_state=True, fast_render_size=512
        )
        env.reset.assert_called_once()
        assert not kit.solved()
        measured = kit._primitives.measure()
        np.testing.assert_allclose(measured.xyz, [0.4, 0, 0.3])
        assert kit._primitives.jaw_mm() == 80
        env.render_camera.assert_not_called()
        raise RuntimeError("stop here")
    env.env.close.assert_called_once_with()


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


def test_depth_is_aligned_to_displayed_picture():
    env = Mock()
    env.last_obs = _environment().reset.return_value[0]
    env.last_obs["control_state"] = env.last_obs["control_state"][0]
    env.render_camera.return_value = (
        np.array([[[10, 0, 0]], [[20, 0, 0]]]),
        np.array([[0.5], [1.0]]),
    )
    env.get_camera_meta.return_value = {"depth_near": 0.1, "depth_far": 1.0}
    primitives = LiberoEpisodePrimitives(env=env, check_cancelled=lambda: None)
    rgb, depth, _meta = primitives.capture("wrist")
    assert rgb[:, 0, 0].tolist() == [20, 10]
    assert np.isnan(depth[0, 0])
    assert depth[1, 0] == pytest.approx(0.1 / (1 - 0.5 * 0.9))
    env.render_camera.assert_called_once_with(
        "robot0_eye_in_hand", 512, 512, depth=True
    )


def test_libero_and_r1_use_the_same_depth_and_camera_frame():
    from robots.libero.env_client import metric_depth
    from rpent.utils.projection import back_project_pixels, world_from_depth

    meta = {
        "depth_near": 0.1,
        "depth_far": 10,
        "intrinsic_K": [[2, 0, 1], [0, 4, 0.5], [0, 0, 1]],
        "extrinsic_cam2world": [
            [0, -1, 0, 3],
            [1, 0, 0, -2],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        ],
    }
    raw = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    expected = 0.1 / (1.0 - raw * 0.99)
    np.testing.assert_array_equal(metric_depth(raw[..., None], meta), expected)
    np.testing.assert_array_equal(metric_depth(expected, {}), expected)
    depth = metric_depth(raw, meta, dtype=np.float64)
    np.testing.assert_allclose(depth, 0.1 / (1.0 - raw.astype(np.float64) * 0.99))
    rows, cols = np.indices(depth.shape)
    x = (cols - 1) * depth / 2
    y = (rows - 0.5) * depth / 4
    world = np.stack((3 - y, x - 2, depth + 1), axis=-1)
    np.testing.assert_allclose(world_from_depth(depth, meta), world, rtol=1e-13)
    np.testing.assert_allclose(
        world_from_depth(depth, meta, dtype=np.float32), world, rtol=1e-6
    )
    np.testing.assert_allclose(
        back_project_pixels(depth, rows, cols, meta), world.reshape(-1, 3)
    )
