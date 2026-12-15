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

"""Offline tests for the SO-101 env worker against a scripted RLinf env."""

from __future__ import annotations

import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

from robots.so101 import env_server
from robots.so101.runtime_config import CONTROL

REST = np.array([0.0, -1.7, 1.6, 1.1, 0.0])
LIMIT = np.array([1.91, 1.75, 1.69, 1.66, 2.79])
CAMERA = np.zeros((4, 4, 3), dtype=np.uint8)


class FakeArm:
    """SO101Arm stand-in whose joints settle ``sag`` short of each target."""

    def __init__(self, env: FakeSO101Env) -> None:
        self.env = env
        self.poses: list[tuple[np.ndarray, float, float]] = []

    def get_state(self) -> SimpleNamespace:
        self.env.bus_reads += 1
        return SimpleNamespace(
            arm_joint_position=self.env.joints.copy(),
            gripper_position=np.array([self.env.gripper]),
        )

    def move_to_pose(self, target, duration, *, max_velocity):
        target = np.asarray(target, dtype=np.float64)
        self.poses.append((target, duration, max_velocity))
        self.env.joints = target[:5] - self.env.sag
        self.env.gripper = float(target[5])


class FakeSO101Env:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            joint_limit_low=-LIMIT,
            joint_limit_high=LIMIT,
            reset_joint_qpos=list(REST),
            reset_joint_speed=0.5,
        )
        self.task_description = "pick"
        self.observation_space = {
            "frames": SimpleNamespace(
                spaces={"wrist_1": SimpleNamespace(shape=CAMERA.shape)}
            )
        }
        self.sag = np.zeros(5)
        self.joints = REST.copy()
        self.gripper = 0.5
        self.camera_reads = 0
        self.bus_reads = 0
        self.rests = 0
        self.rest_error: Exception | None = None
        self._arm = FakeArm(self)

    def _get_observation(self) -> dict:
        self.camera_reads += 1
        return {
            "state": {
                "arm_joint_position": self.joints.astype(np.float32),
                "gripper_position": np.array([self.gripper], dtype=np.float32),
            },
            "frames": {"wrist_1": CAMERA},
        }

    def go_to_rest(self) -> None:
        if self.rest_error is not None:
            raise self.rest_error
        self.rests += 1
        self.joints = REST - self.sag


class FakeRealWorldEnv:
    """Batched RealWorldEnv stand-in over one FakeSO101Env."""

    def __init__(self, cfg, *, num_envs, seed_offset, total_num_processes, worker_info):
        self.raw = FakeSO101Env()
        self.env = SimpleNamespace(envs=[SimpleNamespace(unwrapped=self.raw)])
        self.steps: list[np.ndarray] = []
        self.closed = False
        self.truncate_after: int | None = None

    def _observation(self) -> dict:
        states = np.append(self.raw.joints, self.raw.gripper).astype(np.float32)
        return {
            "states": states[None],
            "main_images": CAMERA[None],
            "task_descriptions": ["pick"],
        }

    def reset(self):
        self.raw.go_to_rest()
        return self._observation(), {}

    def step(self, actions, auto_reset=True):
        self.steps.append(np.asarray(actions).copy())
        self.raw.joints = np.clip(actions[0, :5], -LIMIT, LIMIT)
        self.raw.gripper = float(actions[0, 5])
        truncated = self.truncate_after is not None and len(self.steps) >= (
            self.truncate_after
        )
        return (
            self._observation(),
            0.0,
            np.array([False]),
            np.array([truncated]),
            {},
        )

    def close(self) -> None:
        self.closed = True


class FakeWorker:
    def __init__(self) -> None:
        self.worker_info = None
        self.warnings: list[str] = []

    def log_warning(self, message: str) -> None:
        self.warnings.append(message)


@pytest.fixture
def worker(monkeypatch):
    modules = {
        "rlinf": types.ModuleType("rlinf"),
        "rlinf.envs": types.ModuleType("rlinf.envs"),
        "rlinf.envs.real": types.ModuleType("rlinf.envs.real"),
        "rlinf.envs.real.env": types.ModuleType("rlinf.envs.real.env"),
        "rlinf.scheduler": types.ModuleType("rlinf.scheduler"),
    }
    modules["rlinf.envs.real.env"].RealWorldEnv = FakeRealWorldEnv
    modules["rlinf.scheduler"].Worker = FakeWorker
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    cfg = SimpleNamespace(
        env=SimpleNamespace(eval=SimpleNamespace(main_image_key="wrist_1"))
    )
    worker = env_server._create_worker_class()(cfg, dict(CONTROL))
    worker.reset()
    return worker


def _raw(worker) -> FakeSO101Env:
    return worker.env.raw


def test_relative_moves_build_on_the_commanded_target_not_the_sag(worker):
    _raw(worker).sag = np.array([0.0, 0.03, 0.0, 0.0, 0.0])

    worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
    result = worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))

    target = _raw(worker)._arm.poses[-1][0]
    np.testing.assert_allclose(target[:5], REST + [0.1, 0, 0, 0, 0])
    assert result["ok"] is True
    assert result["joint_error_rad"] == pytest.approx(0.03)


def test_primitive_moves_read_only_the_servo_bus(worker):
    camera_reads = _raw(worker).camera_reads
    result = worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
    worker.set_gripper(1.0)
    worker.go_to_rest()
    # The toolkit takes the one camera snapshot the planner sees.
    assert _raw(worker).camera_reads == camera_reads
    assert "observation" not in result
    assert result["robot_state"]["joint_position"][0] == pytest.approx(REST[0] + 0.05)


def test_a_camera_failure_returns_the_last_observation(worker):
    """A stale frame plus an error keeps the worker alive for the client."""
    first = worker.get_observation()

    def fail():
        raise RuntimeError("no fresh frame")

    _raw(worker)._get_observation = fail
    second = worker.get_observation()

    assert "no fresh frame" in second["error"]
    np.testing.assert_array_equal(second["states"], first["states"])


def test_a_step_failure_returns_an_error_instead_of_killing_the_worker(worker):
    def fail(*args, **kwargs):
        raise RuntimeError("camera stalled")

    worker.env.step = fail
    result = worker.chunk_step(np.zeros((1, 6), dtype=np.float32))

    assert "camera stalled" in result["error"]
    assert result["steps_executed"] == 0


def test_a_failed_trajectory_makes_the_next_hold_use_measured_joints(worker):
    arm = _raw(worker)._arm
    worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
    measured = REST + [0.02, 0, 0, 0, 0]

    def fault(target, duration, *, max_velocity):
        _raw(worker).joints = measured.copy()
        raise RuntimeError("servo overload")

    arm.move_to_pose = fault
    result = worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
    assert result["ok"] is False
    assert "overload" in result["refused"]
    del arm.move_to_pose

    worker.set_gripper(0.2)
    np.testing.assert_allclose(arm.poses[-1][0][:5], measured)


def test_settling_error_beyond_tolerance_is_reported(worker):
    _raw(worker).sag = np.full(5, 0.08)
    result = worker.move_joint_delta(np.zeros(5))
    assert result["ok"] is False
    assert result["joint_error_rad"] == pytest.approx(0.08)


def test_gripper_moves_hold_the_commanded_joints(worker):
    _raw(worker).sag = np.full(5, 0.02)
    worker.set_gripper(1.0)
    worker.set_gripper(0.2)
    for target, _duration, _speed in _raw(worker)._arm.poses:
        np.testing.assert_allclose(target[:5], REST)
    assert _raw(worker)._arm.poses[-1][0][5] == 0.2


def test_gripper_travel_stretches_the_trajectory(worker):
    worker.set_gripper(1.0)

    _pose, duration, _speed = _raw(worker)._arm.poses[-1]
    # The fake starts half open, so half of a full stroke remains.
    expected = 0.5 * CONTROL["gripper_full_travel_s"]
    assert duration == pytest.approx(expected)


def test_absolute_targets_use_the_reset_speed_limited_trajectory(worker):
    target = np.array([0.3, -1.0, 1.0, 0.5, 0.2])
    worker.goto_joints(target)

    pose, duration, speed = _raw(worker)._arm.poses[-1]
    np.testing.assert_allclose(pose[:5], target)
    assert pose[5] == 0.5  # the measured gripper opening is kept
    assert duration == CONTROL["min_duration_s"]
    assert speed == _raw(worker).config.reset_joint_speed
    assert worker.env.steps == []


def test_targets_beyond_the_limits_are_rejected_without_motion(worker):
    result = worker.goto_joints(np.array([0.0, 0.0, 1.8, 0.0, 0.0]))
    assert result["ok"] is False
    assert "elbow_flex" in result["refused"]
    assert _raw(worker)._arm.poses == []


def test_relative_moves_are_clipped_to_the_limits(worker):
    worker.goto_joints(np.array([1.9, 0.0, 0.0, 0.0, 0.0]))
    result = worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
    assert result["clipped_to_joint_limits"] is True
    assert _raw(worker)._arm.poses[-1][0][0] == pytest.approx(LIMIT[0])


def test_policy_chunk_steps_every_action_and_becomes_the_held_target(worker):
    actions = np.zeros((3, 6), dtype=np.float32)
    actions[:, 0] = [0.1, 0.2, 2.5]
    result = worker.chunk_step(actions)

    assert result["steps_executed"] == len(worker.env.steps) == 3
    assert result["observation"]["states"].shape == (6,)
    assert result["terminated"] is False and result["truncated"] is False
    worker.set_gripper(0.0)
    assert _raw(worker)._arm.poses[-1][0][0] == pytest.approx(LIMIT[0])


def test_policy_chunk_stops_when_rlinf_ends_the_episode(worker):
    worker.env.truncate_after = 2
    actions = np.zeros((4, 6), dtype=np.float32)
    actions[:, 0] = [0.1, 0.2, 0.3, 0.4]

    result = worker.chunk_step(actions)

    assert result["steps_executed"] == len(worker.env.steps) == 2
    assert result["truncated"] is True
    worker.set_gripper(0.0)
    # The held target is the last action actually sent.
    assert _raw(worker)._arm.poses[-1][0][0] == pytest.approx(0.2)


def test_an_unexpected_rlinf_observation_layout_is_reported(worker):
    original = _raw(worker)._get_observation

    def renamed():
        observation = original()
        observation["state"]["gripper_opening"] = observation["state"].pop(
            "gripper_position"
        )
        return observation

    _raw(worker)._get_observation = renamed
    result = worker.get_observation()
    assert "state keys changed" in result["error"]


def test_observation_without_the_main_camera_is_reported(worker):
    original = _raw(worker)._get_observation
    _raw(worker)._get_observation = lambda: {**original(), "frames": {}}
    result = worker.get_observation()
    assert "wrist_1" in result["error"]


def test_primitives_explain_a_missing_hardware_arm(worker):
    del _raw(worker)._arm
    result = worker.get_robot_state()
    assert result["ok"] is False
    assert "hardware arm" in result["error"]


def test_a_bus_read_failure_is_reported_without_killing_the_worker(worker):
    arm = _raw(worker)._arm
    original = arm.get_state

    def fail():
        raise RuntimeError("serial bus")

    arm.get_state = fail
    try:
        state = worker.get_robot_state()
        moved = worker.move_joint_delta(np.array([0.05, 0.0, 0.0, 0.0, 0.0]))
        gripper = worker.set_gripper(0.3)
    finally:
        arm.get_state = original

    assert state["ok"] is False and "serial bus" in state["error"]
    assert moved["ok"] is False and "serial bus" in moved["refused"]
    assert gripper["ok"] is False and "serial bus" in gripper["refused"]
    assert worker.get_robot_state()["joint_position"] == pytest.approx(list(REST))


def test_a_reset_failure_is_returned_without_killing_the_worker(worker):
    def fail():
        raise RuntimeError("reset motor")

    worker.env.reset = fail
    result = worker.reset()

    assert "reset motor" in result["error"]


def test_robot_state_reads_the_bus_without_the_camera(worker):
    camera_reads = _raw(worker).camera_reads
    state = worker.get_robot_state()
    assert _raw(worker).camera_reads == camera_reads
    assert state["joint_position"] == pytest.approx(list(REST))
    assert state["gripper_position"] == 0.5


def test_close_parks_the_arm_before_releasing_it(worker):
    rests = _raw(worker).rests
    worker.close_env()
    assert _raw(worker).rests == rests + 1
    assert worker.env.closed


def test_close_releases_the_arm_even_when_parking_fails(worker):
    _raw(worker).rest_error = RuntimeError("servo fault")
    worker.close_env()
    assert worker.env.closed
    assert "servo fault" in worker.warnings[0]


class _FakeCamera:
    """A camera whose public frame call must never be used by previews."""

    def __init__(self, name: str, age_s: float, frame=None) -> None:
        self.name = name
        self._latest_frame = (
            None if frame is None else (time.monotonic() - age_s, frame)
        )

    def get_frame(self, *args, **kwargs):
        raise AssertionError("previews must not drain the capture queue")


def test_preview_frames_come_from_the_cache_only():
    fresh = np.full((4, 5, 3), 7, dtype=np.uint8)
    stale = np.zeros((4, 5, 3), dtype=np.uint8)
    frames = env_server._cached_frames(
        [_FakeCamera("wrist_1", 0.05, fresh), _FakeCamera("view_1", 5.0, stale)],
        max_age=0.5,
    )

    assert list(frames) == ["wrist_1"]
    assert frames["wrist_1"].tolist() == fresh.tolist()
    assert frames["wrist_1"] is not fresh  # a copy, so callers cannot mutate it


def test_preview_frames_skip_a_camera_that_never_produced_one():
    assert env_server._cached_frames([_FakeCamera("wrist_1", 0.0)], max_age=0.5) == {}


def test_main_print_config_does_not_launch_a_worker(monkeypatch, capsys):
    from omegaconf import OmegaConf

    runtime = SimpleNamespace(rlinf=OmegaConf.create({"env": {"eval": {"seed": 7}}}))
    monkeypatch.setattr(
        sys, "argv", ["env_server", "--task-description", "pick", "--print-config"]
    )
    monkeypatch.setattr(env_server, "select_ray_cluster", lambda address: None)

    def load(_path, *, task_description):
        assert task_description == "pick"
        return runtime

    assert (
        env_server.main(
            create_worker_class=lambda: pytest.fail("must not launch"),
            load_runtime_config=load,
        )
        == 0
    )
    assert "seed: 7" in capsys.readouterr().out


def test_main_requires_a_task_description(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["env_server", "--print-config"])
    monkeypatch.setattr(env_server, "select_ray_cluster", lambda address: None)
    with pytest.raises(SystemExit) as exc:
        env_server.main(
            create_worker_class=lambda: pytest.fail("must not launch"),
            load_runtime_config=lambda *_a, **_k: pytest.fail("no config"),
        )
    assert exc.value.code == 2


def test_select_ray_cluster_pins_a_local_cluster(monkeypatch):
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    env_server.select_ray_cluster(None)
    assert env_server.os.environ["RAY_ADDRESS"] == "local"
    env_server.select_ray_cluster("head:6380")
    assert env_server.os.environ["RAY_ADDRESS"] == "head:6380"
