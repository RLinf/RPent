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

"""Carry concurrent Franka RPCs over a private SSH stdio channel."""

import json
import os
import select
import signal
import socket
import tempfile
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from copy import deepcopy
from pathlib import Path

from robots.franka.native import wire
from rpent.utils.rpc.http_rpc import _from_json, _NumpyEncoder
from rpent.utils.rpc.rpc_client import RpcClient, check_response


class WorkerClient(RpcClient):
    """Match replies by ID so observations and stops can overtake a move."""

    def __init__(self, path: str):
        super().__init__()
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(path)
        self.lock = threading.Lock()
        self.pending = {}
        self.seq = 0
        self.preview = None
        self.calibration = None
        self.generation = 0
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        try:
            with self.sock.makefile("rb") as reader:
                while True:
                    seq, response = wire.FULL.receive(reader)
                    with self.lock:
                        if "calibration" in response:
                            self.calibration = response["calibration"]
                        if response.get("preview"):
                            next_frame = Future()
                            self.pending[-seq] = next_frame
                            response["preview"] = (time.monotonic(), next_frame)
                        future = self.pending.pop(seq, None)
                    if future is not None and not future.done():
                        future.set_result(response)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            self.close()

    def close(self):
        """Disconnect without retrying any command."""
        with self.lock:
            if self._closed:
                return
            super().close()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            finally:
                self.sock.close()
                for future in self.pending.values():
                    if not future.done():
                        future.set_exception(ConnectionError("Franka channel closed"))
                self.pending.clear()

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        """Submit one RPC. An ambiguous timeout ends the session."""
        future = None
        try:
            with self.lock:
                if self._closed:
                    raise ConnectionError("Franka channel closed")
                if method == "env.get_camera_meta" and self.calibration is not None:
                    return _from_json(deepcopy(self.calibration))
                if method not in {
                    "env.get_live_frames",
                    "env.get_robot_state",
                    "env.get_camera_meta",
                    "healthz",
                }:
                    self.generation += 1
                    preview, self.preview = self.preview, None
                    if (
                        method == "env.get_observation"
                        and preview
                        and time.monotonic() - preview[0] < 1
                    ):
                        future = preview[1]
                generation = self.generation
                self.seq += 1
                if future is None:
                    future = Future()
                    data = json.dumps(
                        [self.seq, method, args, kwargs or {}], cls=_NumpyEncoder
                    )
                    self.pending[self.seq] = future
                    self.sock.sendall(data.encode() + b"\n")
            response = future.result(timeout=timeout_s or 30)
        except (OSError, TimeoutError, FutureTimeoutError):
            self.close()
            raise
        if response.get("preview"):
            with self.lock:
                if generation == self.generation:
                    self.preview = response["preview"]
        return _from_json(check_response(response, method))


def main():
    """Relay one same-user worker connection to the robot over ssh -T."""

    def exit_relay(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, exit_relay)
    signal.signal(signal.SIGHUP, exit_relay)
    with (
        tempfile.TemporaryDirectory(prefix="rpent-") as folder,
        socket.socket(socket.AF_UNIX) as listener,
    ):
        path = str(Path(folder) / "env.sock")
        listener.bind(path)
        listener.listen(1)
        print(wire.VERSION, path, flush=True)
        if listener not in select.select([0, listener], [], [], 120)[0]:
            return
        conn, _ = listener.accept()
        with conn:
            while True:
                for source in select.select([0, conn], [], [])[0]:
                    data = os.read(0, 65536) if source == 0 else conn.recv(65536)
                    if not data:
                        return
                    if source == 0:
                        conn.sendall(data)
                    else:
                        view = memoryview(data)
                        while view:
                            view = view[os.write(1, view) :]


if __name__ == "__main__":
    main()
