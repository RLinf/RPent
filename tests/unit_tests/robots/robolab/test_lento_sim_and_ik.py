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

"""Native pose, calibration and redundant joint limit behavior."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robolab.env_server import main, make_env
from robots.robolab.lento.joint_control import (
    RoboLabJointControl,
    native_episode_length_s,
    resolve_ik_candidate,
)
from robots.robolab.lento.sensors import RoboLabSensors
from robots.robolab.lento.tcp_calibration import (
    ASSET_SHA256,
    native_from_tcp,
    tcp_from_native,
    validate_asset,
)

LIMITS = np.tile([-1.0, 1.0], (7, 1))
JAC = np.eye(6, 7)


def test_nominal_tcp_round_trip_and_asset_identity(tmp_path):
    assert (
        ASSET_SHA256
        == "f555695465687548a1bd31b5e3f30385182d476a67c17080b7820ad0ef747e41"
    )
    asset = tmp_path / "other.usd"
    asset.write_bytes(b"uncalibrated")
    with pytest.raises(ValueError, match="asset"):
        validate_asset(asset)
    goal = [0, 1, 0, 0]
    pos, q = native_from_tcp([0, 0, 0.2], goal)
    np.testing.assert_allclose(pos, [0, 0, 0.336878], atol=1e-10)
    tcp, orientation = tcp_from_native(pos, q)
    np.testing.assert_allclose(tcp, [0, 0, 0.2], atol=1e-10)
    np.testing.assert_allclose(
        Rotation.from_quat(orientation).apply([0, 0, 1]), [0, 0, -1], atol=1e-10
    )


def test_native_camera_configuration_preserves_other_channels():
    cams = [SimpleNamespace(data_types=["rgb"]) for _ in range(2)]
    cfg = SimpleNamespace(
        scene=SimpleNamespace(over_shoulder_left_camera=cams[0], wrist_cam=cams[1])
    )
    RoboLabSensors.configure(cfg)
    for camera in cams:
        assert (camera.width, camera.height) == (512, 288) and camera.data_types == [
            "rgb",
            "depth",
        ]


@pytest.mark.parametrize(
    ("target", "mode"), [(0.99, "proactive_nullspace"), (1.05, "nullspace_escape_s1.0")]
)
def test_nullspace_preserves_first_order_displacement(target, mode):
    q = np.zeros(7)
    q[6] = 0.97
    candidate = q.copy()
    candidate[0], candidate[6] = 0.05, target
    resolved, info = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert info["mode"] == mode and resolved[6] < target
    np.testing.assert_allclose(JAC @ (resolved - q), JAC @ (candidate - q))


def test_recover_inward_but_report_outward_drift():
    q = np.zeros(7)
    q[1] = -1.02
    target = q.copy()
    target[1] = -1.01
    recovered, info = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert info["mode"] == "inward_recovery" and recovered[1] == -1
    target[1] = -1.05
    rejected, info = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert rejected is None
    assert info["violated_joints"] == [
        {
            "joint": "panda_joint2",
            "bound": "lower",
            "limit_rad": [-1.0, 1.0],
            "current_rad": -1.02,
            "candidate_rad": -1.05,
            "excess_rad": pytest.approx(0.05),
        }
    ]


@pytest.mark.parametrize(
    ("margin", "mode"), [(0.0, "weighted_dls_s1.0"), (0.01, "box_projected_progress")]
)
def test_limit_sliding_requires_cartesian_progress(margin, mode):
    q = np.zeros(7)
    q[5] = 1.0 - margin
    candidate = q.copy()
    candidate[0] = 0.1 if not margin else 0
    candidate[5] += 0.05
    resolved, info = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert info["mode"] == mode and resolved[5] <= 1
    assert np.linalg.norm(JAC @ (candidate - resolved)) < np.linalg.norm(
        JAC @ (candidate - q)
    )


class ActorEnv:
    max_episode_length = 6000

    def __init__(self, cfg, adapted=False, **kwargs):
        self.cfg, self.adapted = cfg, adapted
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def actors(monkeypatch):
    created = []

    def create(**kwargs):
        env = ActorEnv(**kwargs)
        created.append(env)
        return env

    monkeypatch.setitem(
        sys.modules,
        "rlinf.envs.sim.robolab.robolab_env",
        SimpleNamespace(RoboLabEnv=create),
    )
    monkeypatch.setitem(
        sys.modules,
        "robots.robolab.lento.rlinf_env",
        SimpleNamespace(AdaptedRoboLabEnv=lambda **kw: create(adapted=True, **kw)),
    )
    return created


def test_default_actor_does_not_request_extensions(actors, tmp_path):
    env = make_env("BananaInBowlTask", 0, "cpu", str(tmp_path))
    assert env.cfg.max_episode_steps is None
    assert env.cfg.video_cfg.save_video is False
    assert not env.adapted and "native_step_limit" not in env.cfg.init_params


@pytest.mark.parametrize("steps", [17, 6000])
def test_actor_adapters_and_native_limit(actors, tmp_path, steps, monkeypatch):
    monkeypatch.setattr(ActorEnv, "max_episode_length", steps)
    env = make_env("BananaInBowlTask", 0, "cpu", str(tmp_path), max_episode_steps=steps)
    assert env.adapted and env.cfg.init_params.native_step_limit == steps
    assert env.cfg.max_episode_steps is None
    assert env.cfg.video_cfg.save_video is False
    assert not env.closed


@pytest.mark.parametrize("step_dt", [1 / 15, 1 / 60, 0.1])
def test_native_episode_length_rounds_to_the_step_limit(step_dt):
    for steps in (1, 17, 450, 6000):
        assert math.ceil(native_episode_length_s(steps, step_dt) / step_dt) == steps


@pytest.mark.parametrize("found", [450, 6001])
def test_mismatched_actor_is_closed(actors, tmp_path, monkeypatch, found):
    monkeypatch.setattr(ActorEnv, "max_episode_length", found)
    with pytest.raises(RuntimeError, match="Expected 6000 native RoboLab steps"):
        make_env("BananaInBowlTask", 0, "cpu", str(tmp_path), max_episode_steps=6000)
    assert actors[0].closed


@pytest.mark.parametrize("borrowed", [True, False])
def test_startup_failure_releases_only_owned_ray(
    actors, monkeypatch, tmp_path, borrowed
):
    events = []

    def init(**options):
        assert options["address"] == "local" and not options["include_dashboard"]
        path = Path(options["_temp_dir"])
        assert path.parent == Path("/tmp") and path.is_dir()
        events.append(path)

    def shutdown():
        assert actors[0].closed and events[0].is_dir()
        events.append("shutdown")

    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(is_initialized=lambda: borrowed, init=init, shutdown=shutdown),
    )
    monkeypatch.setattr(ActorEnv, "max_episode_length", 450)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "env_server",
            "--task",
            "BananaInBowlTask",
            "--output-dir",
            str(tmp_path),
            "--port",
            "1234",
            "--lento-extensions",
        ],
    )
    with pytest.raises(RuntimeError, match="native RoboLab steps"):
        main()
    assert actors[0].closed
    if borrowed:
        assert events == []
    else:
        assert events[1:] == ["shutdown"] and not events[0].exists()


def test_actor_context_requires_reset_before_reading_or_solving():
    context = {"episode_id": None, "control_steps": 0, "task_status": {}}
    sensors = object.__new__(RoboLabSensors)
    motion = object.__new__(RoboLabJointControl)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        sensors.capture(context=context)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        motion.state(context=context)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        motion.solve(
            context=context,
            xyz=[0, 0, 0],
            quaternion_xyzw=[0, 1, 0, 0],
            expected_state_id="old",
        )
