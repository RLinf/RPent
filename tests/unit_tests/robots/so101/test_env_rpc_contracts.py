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

"""Offline tests for the SO-101 RPC client and server facade."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from robots.so101.contracts import env_meta
from robots.so101.env_client import SO101ChunkExecutionError, SO101EnvClient
from robots.so101.env_server import SO101EnvFacade


def _observation(value: float) -> dict:
    return {
        "states": np.full(6, value, dtype=np.float32),
        "main_images": np.zeros((4, 4, 3), dtype=np.uint8),
        "task_descriptions": "pick",
    }


class FakeRpcClient:
    """Record calls and answer like the SO-101 env server."""

    def __init__(self, meta: dict | None = None) -> None:
        self.meta = env_meta() if meta is None else meta
        self.calls: list[tuple[str, tuple, dict, float | None]] = []

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        self.calls.append((method, args, kwargs or {}, timeout_s))
        if method == "env.get_env_meta":
            return self.meta
        if method in {"env.reset", "env.get_observation"}:
            return _observation(0.0)
        if method == "env.chunk_step":
            return {"observation": [_observation(1.0), _observation(2.0)]}
        if method == "env.get_robot_state":
            return {
                "joint_position": [0.0] * 5,
                "joint_limits": {
                    "low": [-1.91, -1.75, -1.69, -1.66, -2.79],
                    "high": [1.91, 1.75, 1.69, 1.66, 2.79],
                },
            }
        if method == "env.get_raw_frames":
            return {"wrist_1": np.zeros((4, 4, 3), dtype=np.uint8)}
        if method == "env.get_camera_meta":
            return {
                "main_camera": "wrist_1",
                "depth": False,
                "cameras": {"wrist_1": {"height": 480, "width": 640}},
            }
        return {"ok": True, "observation": _observation(3.0)}


def test_client_forwards_raw_frames():
    client = SO101EnvClient(FakeRpcClient())

    frames = client.get_raw_frames()

    assert frames["wrist_1"].shape == (4, 4, 3)


def test_client_refuses_an_out_of_limit_target_without_calling_the_worker():
    """A worker exception is fatal in RLinf; refuse the target in the client."""
    rpc = FakeRpcClient()
    client = SO101EnvClient(rpc)

    with pytest.raises(ValueError, match="outside the model limits"):
        client.goto_joints([1.92, 0.0, 0.0, 0.0, 0.0])

    assert "env.goto_joints" not in [method for method, _, _, _ in rpc.calls]


def test_client_checks_meta_resets_and_forwards_typed_arguments():
    rpc = FakeRpcClient()
    client = SO101EnvClient(rpc)

    client.move_joint_delta([0.05, 0, 0, 0, 0])
    client.goto_joints([0.0] * 5, gripper=1)
    client.set_gripper(0.25)
    client.chunk_step(np.zeros((2, 6)), return_all_frames=True)

    calls = {
        method: (args, kwargs, timeout) for method, args, kwargs, timeout in rpc.calls
    }
    assert list(calls) == [
        "env.get_env_meta",
        "env.reset",
        "env.move_joint_delta",
        "env.get_robot_state",
        "env.goto_joints",
        "env.set_gripper",
        "env.chunk_step",
    ]
    assert calls["env.goto_joints"][1] == {"gripper": 1.0}
    assert calls["env.set_gripper"][0] == (0.25,)
    assert calls["env.chunk_step"][1] == {"return_all_frames": True}
    assert calls["env.chunk_step"][2] == SO101EnvClient._TIMEOUT_S["env.chunk_step"]
    # The cache follows the last frame of the most recent motion.
    np.testing.assert_array_equal(client.last_obs["states"], np.full(6, 2.0))


def test_client_rejects_a_server_launched_for_another_contract():
    meta = {**env_meta(), "main_camera": "wrist_2"}
    with pytest.raises(AssertionError, match="env_meta mismatch"):
        SO101EnvClient(FakeRpcClient(meta))


def test_client_surfaces_a_partial_chunk_failure_separately():
    rpc = FakeRpcClient()
    original_call = rpc.call

    def failing_call(method, args=(), kwargs=None, *, timeout_s=None):
        if method == "env.chunk_step":
            return {
                "error": "camera stalled",
                "steps_executed": 3,
                "observation": _observation(2.0),
            }
        return original_call(method, args, kwargs, timeout_s=timeout_s)

    rpc.call = failing_call
    client = SO101EnvClient(rpc)
    with pytest.raises(SO101ChunkExecutionError) as exc_info:
        client.chunk_step(np.zeros((5, 6)))

    assert exc_info.value.steps_executed == 3
    assert exc_info.value.observation is not None
    np.testing.assert_array_equal(client.last_obs["states"], np.full(6, 2.0))


def test_client_keeps_a_zero_step_chunk_error_as_a_refusal():
    rpc = FakeRpcClient()
    original_call = rpc.call

    def failing_call(method, args=(), kwargs=None, *, timeout_s=None):
        if method == "env.chunk_step":
            return {
                "error": "bad observation",
                "steps_executed": 0,
                "observation": {},
            }
        return original_call(method, args, kwargs, timeout_s=timeout_s)

    rpc.call = failing_call
    client = SO101EnvClient(rpc)
    with pytest.raises(ValueError, match="bad observation"):
        client.chunk_step(np.zeros((5, 6)))


def test_client_reset_and_state_errors_survive_the_worker():
    class ErrorRpc(FakeRpcClient):
        def call(self, method, args=(), kwargs=None, *, timeout_s=None):
            if method == "env.reset":
                return {"error": "SO-101 reset failed: bus"}
            if method == "env.get_robot_state":
                return {"ok": False, "error": "SO-101 robot state failed: bus"}
            return super().call(method, args, kwargs, timeout_s=timeout_s)

    with pytest.raises(ValueError, match="reset failed"):
        SO101EnvClient(ErrorRpc())
    client = SO101EnvClient(ErrorRpc(), reset_on_connect=False)
    with pytest.raises(ValueError, match="robot state failed"):
        client.get_robot_state()


def test_camera_meta_follows_the_base_client_signature():
    client = SO101EnvClient(FakeRpcClient())
    assert client.get_camera_meta()["main_camera"] == "wrist_1"
    assert client.get_camera_meta("wrist_1") == {"height": 480, "width": 640}
    with pytest.raises(ValueError, match="wrist_2"):
        client.get_camera_meta("wrist_2")


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def get_robot_state(self):
        self.calls.append(("get_robot_state", (), {}))
        return {
            "joint_position": [0.0] * 5,
            "joint_limits": {
                "low": [-1.91, -1.75, -1.69, -1.66, -2.79],
                "high": [1.91, 1.75, 1.69, 1.66, 2.79],
            },
        }

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return {"ok": True}

        return record


@pytest.fixture
def facade():
    backend = FakeBackend()
    facade = SO101EnvFacade(backend)
    yield facade, backend
    facade.close()


def test_facade_registers_the_so101_protocol(facade):
    server, _backend = facade
    assert set(server._rpc) == {
        "env.get_env_meta",
        "env.reset",
        "env.get_robot_state",
        "env.get_observation",
        "env.get_camera_meta",
        "env.get_raw_frames",
        "env.go_to_rest",
        "env.move_joint_delta",
        "env.goto_joints",
        "env.set_gripper",
        "env.chunk_step",
    }
    # Reads that use the servo bus must not overlap with motion.
    assert "env.get_observation" not in server._readonly_methods
    assert "env.get_robot_state" not in server._readonly_methods
    # Camera previews read cached frames only, so they stay available while
    # a motion holds the dispatch write lock.
    assert "env.get_raw_frames" in server._lockfree_methods
    assert "env.get_raw_frames" not in server._readonly_methods


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("env.move_joint_delta", ([0.5, 0, 0, 0, 0],), {}),
        ("env.goto_joints", ([0.0] * 4,), {}),
        ("env.goto_joints", ([0.0] * 5,), {"gripper": 2.0}),
        ("env.set_gripper", (-0.1,), {}),
        ("env.chunk_step", (np.zeros((3, 5)),), {}),
    ],
)
def test_facade_rejects_invalid_motion_before_the_robot(facade, method, args, kwargs):
    server, backend = facade
    with pytest.raises(ValueError, match="SO-101"):
        server._dispatch(method, args, kwargs)
    motion = {
        "move_joint_delta",
        "goto_joints",
        "set_gripper",
        "chunk_step",
    }
    assert not any(name in motion for name, _, _ in backend.calls)


def test_facade_forwards_validated_motion(facade):
    server, backend = facade
    server._dispatch("env.move_joint_delta", ([0.05, 0, 0, 0, -0.05],), {})
    server._dispatch("env.goto_joints", ([0.0] * 5,), {"gripper": None})
    server._dispatch("env.chunk_step", (np.zeros((2, 6)),), {"return_all_frames": 1})
    motion = {
        "move_joint_delta",
        "goto_joints",
        "set_gripper",
        "chunk_step",
    }
    by_name = {
        name: (args, kwargs) for name, args, kwargs in backend.calls if name in motion
    }
    assert list(by_name) == ["move_joint_delta", "goto_joints", "chunk_step"]
    assert by_name["goto_joints"][1] == {"gripper": None}
    assert by_name["chunk_step"][1] == {"return_all_frames": True}


class FacadeRpc:
    """Deliver client calls to a real facade, as the RPC transport would."""

    def __init__(self, facade: SO101EnvFacade) -> None:
        self.facade = facade

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method == "env.get_env_meta":
            return env_meta()
        if method == "env.reset":
            return _observation(0.0)
        return self.facade._dispatch(method, tuple(args), dict(kwargs or {}))


def test_values_exactly_at_the_documented_bounds_reach_the_robot(facade):
    server, backend = facade
    client = SO101EnvClient(FacadeRpc(server))

    client.move_joint_delta([0.1, -0.1, 0.0, 0.0, 0.0])
    client.goto_joints([1.91, -1.75, 1.69, -1.66, 2.79])

    motion = {"move_joint_delta", "goto_joints", "set_gripper", "chunk_step"}
    by_name = {
        name: (args, kwargs) for name, args, kwargs in backend.calls if name in motion
    }
    assert list(by_name) == ["move_joint_delta", "goto_joints"]
    np.testing.assert_array_equal(
        by_name["move_joint_delta"][0][0], [0.1, -0.1, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        by_name["goto_joints"][0][0], [1.91, -1.75, 1.69, -1.66, 2.79]
    )


def test_cached_frame_reads_run_while_a_motion_holds_the_dispatch_lock():
    class BlockingBackend(FakeBackend):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def goto_joints(self, qpos, *, gripper=None):
            self.started.set()
            self.release.wait(timeout=2)
            return {"ok": True}

        def get_raw_frames(self):
            return {"wrist_1": np.zeros((4, 4, 3), dtype=np.uint8)}

    backend = BlockingBackend()
    facade = SO101EnvFacade(backend)
    move_finished = threading.Event()
    frames: dict = {}

    def move() -> None:
        try:
            facade._dispatch("env.goto_joints", ([0.0] * 5,), {"gripper": None})
        finally:
            move_finished.set()

    mover = threading.Thread(target=move)
    mover.start()
    try:
        assert backend.started.wait(timeout=1)
        reader = threading.Thread(
            target=lambda: frames.update(facade._dispatch("env.get_raw_frames", (), {}))
        )
        reader.start()
        reader.join(timeout=0.3)
        assert not reader.is_alive(), "frame read waited for the motion lock"
        assert "wrist_1" in frames
        assert not move_finished.is_set()
    finally:
        backend.release.set()
        mover.join(timeout=2)
        facade.close()
