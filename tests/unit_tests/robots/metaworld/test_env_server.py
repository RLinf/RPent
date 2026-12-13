# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MetaWorld simulator validation, EGL setup, and facade lifecycle."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import call as mock_call

import numpy as np
import pytest

from components.sim.metaworld import env_server
from components.sim.metaworld.config import validate
from components.sim.metaworld.env_server import MetaWorldEnvFacade


def _make_facade(
    *,
    max_episode_steps: int = 2,
    native_env: object | None = None,
) -> MetaWorldEnvFacade:
    env = MetaWorldEnvFacade.__new__(MetaWorldEnvFacade)
    env._terminated = env._truncated = env._success = False
    env._steps = 0
    env._closed = False
    env._video_writer = None
    env._video_dir = None
    env._meta = {
        "task": "reach-v3",
        "seed": 0,
        "max_episode_steps": max_episode_steps,
        "camera": "corner2",
    }
    if native_env is None:
        mock_env = Mock()
        mock_env.step.return_value = ({}, 0.0, False, False, {"success": False})
        env._env = mock_env
        env.get_obs = lambda **kwargs: {}
    else:
        env._env = native_env
    return env


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "missing"},
        {"seed": -1},
        {"max_episode_steps": 0},
        {"max_episode_steps": 501},
        {"camera": "missing"},
    ],
)
def test_launch_validation(kwargs):
    settings = {
        "task": "reach-v3",
        "seed": 0,
        "max_episode_steps": 500,
        "camera": "corner2",
    }
    settings.update(kwargs)
    with pytest.raises(ValueError):
        validate(**settings)


@pytest.mark.parametrize("backend", [None, "egl", "osmesa"])
@pytest.mark.parametrize("device", [None, 3])
def test_server_maps_device_before_environment_construction(
    monkeypatch, backend, device
):
    if backend is None:
        monkeypatch.delenv("MUJOCO_GL", raising=False)
    else:
        monkeypatch.setenv("MUJOCO_GL", backend)
    events = []
    monkeypatch.setattr(
        "rpent.utils.egl.configure_egl_device", lambda d: events.append(("egl", d))
    )
    env = Mock()

    def construct(*args):
        events.append(("construct",))
        return env

    monkeypatch.setattr(env_server, "MetaWorldEnvFacade", construct)
    monkeypatch.setattr(
        sys,
        "argv",
        ["env"] + ([] if device is None else ["--cuda-device", str(device)]),
    )
    env_server.main()
    expected = (
        [("egl", device)] if device is not None and backend in (None, "egl") else []
    )
    assert events == [*expected, ("construct",)]
    env.serve.assert_called_once()
    env.close.assert_called_once()


def test_reading_proprioception_does_not_build_privileged_stacked_observations():
    native = SimpleNamespace(
        get_endeff_pos=Mock(return_value=np.array([1.0, 2.0, 3.0])),
        data=SimpleNamespace(
            body=lambda name: SimpleNamespace(
                xpos=np.array([0.0, 0.0, 0.05 if name == "leftclaw" else 0.0])
            )
        ),
        _get_obs=Mock(side_effect=AssertionError("changes the native frame history")),
    )
    env = _make_facade(native_env=SimpleNamespace(unwrapped=native))
    obs = env.get_obs(include_images=False)
    np.testing.assert_array_equal(obs["eef_position"], [1, 2, 3])
    assert obs["gripper_opening"] == 0.5
    native._get_obs.assert_not_called()


def test_out_of_range_action_is_rejected_before_float32_rounding():
    env = _make_facade(max_episode_steps=10)
    with pytest.raises(ValueError):
        env.step([np.nextafter(1.0, 2.0), 0.0, 0.0, 0.0])
    env._env.step.assert_not_called()


def test_reset_reseeds_native_env_before_resampling():
    env = _make_facade()
    env._meta["seed"] = 7
    env.reset()
    assert env._env.mock_calls == [mock_call.unwrapped.seed(7), mock_call.reset()]


@pytest.mark.parametrize(
    "action",
    [
        [0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1.01],
        [float("nan"), 0, 0, 0],
    ],
)
def test_invalid_actions_do_not_advance_native_simulation(action):
    env = _make_facade()
    with pytest.raises(ValueError):
        env.step(action)
    env._env.step.assert_not_called()


def test_budget_and_success_stop_subsequent_actions():
    env = _make_facade()
    assert not env.step([0, 0, 0, 0])[3]
    assert env.step([0, 0, 0, 0])[3]
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0, 0])
    assert env._env.step.call_count == 2
    env = _make_facade()
    env._env.step.return_value = ({}, 1.0, False, False, {"success": True})
    assert env.step([0, 0, 0, 0])[2]
    assert env.is_success()
    with pytest.raises(RuntimeError):
        env.step([0, 0, 0, 0])


def test_recording_failure_does_not_skip_renderer_or_environment_cleanup():
    events = []

    def failed_video_close():
        events.append("video")
        raise OSError("encoder failed")

    env = _make_facade()
    env._video_writer = Mock(close=Mock(side_effect=failed_video_close))
    env._renderer = Mock(close=Mock(side_effect=lambda: events.append("renderer")))
    env._env = Mock(close=Mock(side_effect=lambda: events.append("env")))
    with pytest.raises(OSError, match="encoder failed"):
        env.close()
    env.close()
    assert events == ["video", "renderer", "env"]
    assert env._video_writer is None


@pytest.mark.parametrize("missing_camera", [False, True])
def test_constructor_cleans_up_without_hiding_startup_errors(
    monkeypatch, missing_camera
):
    native = Mock()
    native.close.side_effect = OSError("cleanup also failed")
    renderer = Mock(side_effect=ValueError("renderer creation failed"))
    monkeypatch.setitem(
        sys.modules,
        "gymnasium",
        SimpleNamespace(
            registry={"Meta-World/MT1": object()}, make=Mock(return_value=native)
        ),
    )
    monkeypatch.setitem(sys.modules, "metaworld", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(
            Renderer=renderer,
            mj_name2id=Mock(return_value=-1 if missing_camera else 0),
            mjtObj=SimpleNamespace(mjOBJ_CAMERA=0),
        ),
    )
    message = (
        "absent from the native model" if missing_camera else "renderer creation failed"
    )
    with pytest.raises(ValueError, match=message):
        MetaWorldEnvFacade("reach-v3", 0, 10, "corner2")
    native.close.assert_called_once()
    if missing_camera:
        renderer.assert_not_called()
