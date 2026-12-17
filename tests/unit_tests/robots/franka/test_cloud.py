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

"""Offline checks for the robot-initiated Lento worker."""

import io
import json
import shlex
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from robots.franka.native import cloud, wire
from robots.franka.native.cloud import parse_args, serve, ssh, worker_command
from robots.franka.native.server import NativeFacade
from robots.franka.native.stream import WorkerClient
from rpent.utils.rpc.rpc_client import RpcError


def test_worker_flags(monkeypatch):
    """Only the worker receives the planner settings. Task text is a single argument."""
    task = "玉米 '$(echo test)'\nnext line"
    args = parse_args(
        [
            "--worker",
            "gpu",
            "--franka-task",
            task,
            "--franka-record-femto",
        ]
    )
    cmd = worker_command(args, "/env.sock")
    assert "--no-async-observer" in cmd
    assert "--franka-record-femto" not in cmd
    args.async_observer = True
    cmd = worker_command(args, "/env.sock")
    assert cmd[cmd.index("--observer-mid-act-poll-interval-s") + 1] == "0.1"
    assert cmd[cmd.index("--observer-mid-act-min-steps") + 1] == "1"
    args.observer_mid_act = False
    assert "--no-observer-mid-act" in worker_command(args, "/env.sock")
    popen = Mock()
    monkeypatch.setattr(subprocess, "Popen", popen)
    with ssh(args, cmd, terminal=True):
        argv = popen.call_args.args[0]
        assert "-t" in argv and "-R" not in argv and "-L" not in argv
        assert shlex.split(argv[-1].split("&& exec ", 1)[1]) == cmd
        assert "--franka-task=" + task in cmd


@pytest.mark.parametrize("disconnect", [False, True])
def test_live_channel(disconnect):
    """Exercise real pipes and Unix sockets without connecting to an arm."""
    arm = Mock()
    moving, stop = threading.Event(), threading.Event()
    arm.abort_motion.side_effect = stop.set
    arm.move_delta.side_effect = lambda **kw: moving.set() or stop.wait(5)
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    arm.cameras.live_frames.return_value = {"rgb": frame}
    arm.get_robot_state.side_effect = ValueError("bad pose")
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with subprocess.Popen(
        [sys.executable, "-m", "robots.franka.native.stream"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as channel:
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(serve, channel, worker, NativeFacade(arm))
            try:
                assert rpc.call("healthz", timeout_s=3)["status"] == "ok"
                with pytest.raises(RpcError, match="bad pose"):
                    rpc.call("env.get_robot_state", timeout_s=3)
                move = pool.submit(
                    rpc.call,
                    "env.move_delta",
                    kwargs={"delta_xyz": np.zeros(3)},
                    timeout_s=6,
                )
                assert moving.wait(2)
                np.testing.assert_array_equal(
                    rpc.call("env.get_live_frames", timeout_s=3)["rgb"], frame
                )
                assert not move.done()
                if disconnect:
                    channel.terminate()
                    with pytest.raises(ConnectionError):
                        move.result(timeout=3)
                else:
                    assert rpc.call("env.abort_motion", timeout_s=3)["ok"]
                    assert move.result(timeout=3)
            finally:
                rpc.close()
            if disconnect:
                with pytest.raises(ConnectionError, match="Lost Franka"):
                    running.result(timeout=5)
            else:
                assert running.result(timeout=5) == 0
            assert stop.is_set()
            arm.shutdown.assert_called_once()


def test_worker_client_close_ignores_enotconn_and_call_handles_future_timeout():
    import errno
    from concurrent.futures import TimeoutError as FutureTimeoutError
    from unittest.mock import MagicMock, patch

    class StubSock:
        def __init__(self):
            self.closed = False

        def shutdown(self, how):
            raise OSError(errno.ENOTCONN, "not connected")

        def close(self):
            self.closed = True

        def sendall(self, data):
            pass

    client = WorkerClient.__new__(WorkerClient)
    from rpent.utils.rpc.rpc_client import RpcClient

    RpcClient.__init__(client)
    client.sock = StubSock()
    client.lock = threading.Lock()
    client.pending = {}
    client.seq = 0
    client.generation = 0
    client.preview = None
    client.calibration = None

    with patch("robots.franka.native.stream.Future") as mock_future_cls:
        mock_future = MagicMock()
        mock_future.result.side_effect = FutureTimeoutError()
        mock_future.done.return_value = False
        mock_future_cls.return_value = mock_future
        with pytest.raises(FutureTimeoutError):
            client.call("healthz", timeout_s=0.01)

    assert client.sock.closed is True
    assert client.pending == {}
    mock_future.set_exception.assert_called_once()


def test_rgbd_wire():
    """Depth stays bit-exact, including invalid values. Only live RGB shrinks."""

    rgb = np.full((512, 512, 3), [213, 80, 41], np.uint8)
    depth = np.arange(640 * 480, dtype=np.float32).reshape(480, 640)
    depth[0, :4] = [np.nan, np.inf, -np.inf, -0.0]
    obs = {
        "main_images": rgb,
        "extra_view_images": rgb[None],
        "main_depths": depth,
        "extra_view_depths": depth[None],
    }
    frame = wire.FULL.encode(7, {"ok": True, "result": obs})
    assert b"__ndarray__" not in frame
    assert len(frame) < depth.nbytes
    seq, response = wire.FULL.receive(io.BytesIO(frame))
    assert seq == 7
    for name, original in obs.items():
        value = response["result"][name]
        assert value.shape == original.shape and value.dtype == original.dtype
        if "depth" in name:
            assert value.tobytes() == original.tobytes()
        else:
            np.testing.assert_allclose(value, original, atol=3)
    _, live = wire.FULL.receive(
        io.BytesIO(wire.LIVE.encode(8, {"result": {"extra_view_images": rgb[None]}}))
    )
    assert live["result"]["extra_view_images"].shape == (1, 336, 336, 3)
    with pytest.raises(EOFError):
        wire.FULL.receive(io.BytesIO(frame[:-1]))


@pytest.mark.parametrize(
    "overlap,success", [(True, True), (False, True), (True, False)]
)
def test_endpoint_preview(overlap, success):
    """Prefetch once per confirmed action and refresh calibration on change."""
    ready = threading.Event()
    arm = Mock()
    arm.move_delta.return_value = {
        "ok": True,
        "command_completed": True,
        "target_reached": success,
    }
    arm.get_camera_meta.return_value = {"fx": 503}

    def capture():
        ready.set()
        return {"main_depths": np.ones((4, 5), np.float32)}

    arm.get_observation.side_effect = capture
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with subprocess.Popen(
        [sys.executable, "-m", "robots.franka.native.stream"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as channel:
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        with ThreadPoolExecutor(1) as executor:
            job = executor.submit(
                serve, channel, worker, NativeFacade(arm), overlap=overlap
            )
            try:
                rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3)
                if overlap and success:
                    assert ready.wait(2)
                else:
                    assert not ready.is_set()
                assert rpc.call("env.get_observation", timeout_s=3)[
                    "main_depths"
                ].shape == (4, 5)
                assert arm.get_observation.call_count == 1
                assert rpc.call("env.get_camera_meta") == {"fx": 503}
                assert arm.get_camera_meta.call_count == 1
                rpc.call("env.get_observation")
                assert rpc.call("env.get_camera_meta") == {"fx": 503}
                arm.get_camera_meta.return_value = {"fx": 511}
                rpc.call("env.get_observation")
                assert rpc.call("env.get_camera_meta") == {"fx": 511}
                assert arm.get_observation.call_count == 3
                assert arm.get_camera_meta.call_count == 3
                if overlap and success:
                    ready.clear()
                    rpc.call(
                        "env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3
                    )
                    assert ready.wait(2)
                    rpc.call("env.abort_motion", timeout_s=3)
                    rpc.call("env.get_observation", timeout_s=3)
                    assert arm.get_observation.call_count == 5
            finally:
                rpc.close()
            assert job.result(timeout=5) == 0


def test_close_during_prefetch():
    """A completed action may leave an unread preview when the worker exits."""
    started, release, stopping = threading.Event(), threading.Event(), threading.Event()

    def capture():
        started.set()
        release.wait(5)
        return {"main_depths": np.ones((4, 5), np.float32)}

    arm = Mock()
    arm.move_delta.return_value = {"ok": True, "command_completed": True}
    arm.get_camera_meta.return_value = {}
    arm.get_observation.side_effect = capture
    arm.shutdown.side_effect = stopping.set
    worker = Mock()
    worker.poll.return_value = None
    worker.wait.return_value = 0
    with (
        subprocess.Popen(
            [sys.executable, "-m", "robots.franka.native.stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as channel,
        ThreadPoolExecutor(1) as executor,
    ):
        path = channel.stdout.readline().decode().strip().split(" ", 1)[1]
        rpc = WorkerClient(path)
        job = executor.submit(serve, channel, worker, NativeFacade(arm), overlap=True)
        try:
            rpc.call("env.move_delta", kwargs={"delta_xyz": [0, 0, 0]}, timeout_s=3)
            assert started.wait(2)
            rpc.close()
            assert stopping.wait(2)
            assert channel.wait(timeout=2) == 0
        finally:
            release.set()
            rpc.close()
        assert job.result(timeout=5) == 0


def test_invalid_camera_attachments():
    with pytest.raises(ValueError, match="RGB"):
        wire.FULL.encode(1, {"result": {"main_images": np.zeros((4, 3), np.uint8)}})

    for key, shape, error in [
        ("main_images", [4, 3], "RGB"),
        ("main_images", [4, 5, 1], "RGB"),
        ("main_depths", [4, 5], "Invalid compressed array"),
    ]:
        header = json.dumps([1, {"result": {}}, [[key, shape, "uint8", 3]]]).encode()
        frame = struct.pack(">I", len(header)) + header + b"bad"
        with pytest.raises(ValueError, match=error):
            wire.FULL.receive(io.BytesIO(frame))


@pytest.mark.parametrize("hello", ["", "old-version /tmp/env.sock"])
def test_relay_handshake_error(hello):
    with pytest.raises(ConnectionError) as exc:
        cloud._relay_path(hello)
    assert wire.VERSION in str(exc.value)
    assert (hello or "EOF") in str(exc.value)
