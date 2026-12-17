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

import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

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
        path = channel.stdout.readline().decode().strip()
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


def test_worker_forwards_per_role_inference_flags() -> None:
    args = parse_args(
        [
            "--worker",
            "gpu",
            "--franka-task",
            "pick",
            "--planner-url",
            "http://127.0.0.1:18000/v1",
            "--planner-model",
            "Qwen3.8-27B",
            "--grounder-url",
            "http://127.0.0.1:18001",
        ]
    )
    cmd = worker_command(args, "/env.sock")
    for flag, val in (
        ("--planner-url", "http://127.0.0.1:18000/v1"),
        ("--planner-model", "Qwen3.8-27B"),
        ("--grounder-url", "http://127.0.0.1:18001"),
    ):
        assert cmd[cmd.index(flag) + 1] == val
    for omitted in ("--observer-url", "--observer-model", "--segmenter-url"):
        assert omitted not in cmd
