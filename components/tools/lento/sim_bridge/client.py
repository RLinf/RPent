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

"""NumPy-version-agnostic Unix-socket RPC client and wire codec for simulator workers."""

from __future__ import annotations

import pickle
import socket
import struct
from typing import Any

import numpy as np


def pack_obj(obj: Any) -> Any:
    """Convert NumPy arrays and scalars into version-neutral raw-bytes tuples."""
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return ("__nd__", arr.dtype.str, arr.shape, arr.tobytes())
    if isinstance(obj, dict):
        return {k: pack_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [pack_obj(v) for v in obj]
    if isinstance(obj, tuple):
        if len(obj) == 4 and obj[0] == "__nd__":
            return obj
        return tuple(pack_obj(v) for v in obj)
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def unpack_obj(obj: Any) -> Any:
    """Reconstruct NumPy arrays from version-neutral raw-bytes tuples."""
    if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__nd__":
        _, dtype_str, shape, raw = obj
        return np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()
    if isinstance(obj, dict):
        return {k: unpack_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unpack_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(unpack_obj(v) for v in obj)
    return obj


def recv_exact(conn: socket.socket, n: int) -> bytes:
    """Read an exact byte count from a stream socket or raise ``EOFError``."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(conn: socket.socket, obj: Any) -> None:
    """Serialize and send one length-prefixed RPC payload."""
    data = pickle.dumps(pack_obj(obj), protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(data)) + data)


def recv_msg(conn: socket.socket) -> Any:
    """Receive and deserialize one length-prefixed RPC payload."""
    (size,) = struct.unpack("!I", recv_exact(conn, 4))
    return unpack_obj(pickle.loads(recv_exact(conn, size)))


class SimBridgeClient:
    """Persistent client connected to a warm ``worker.py`` Unix-domain socket."""

    def __init__(self, sock_path: str, timeout_s: float = 1860.0) -> None:
        self.sock_path = sock_path
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None

    def _ensure(self) -> socket.socket:
        if self._sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout_s)
            sock.connect(self.sock_path)
            self._sock = sock
        return self._sock

    def call(self, op: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch an RPC operation and return the reply dictionary."""
        req = {"op": op, **kwargs}
        sock = self._ensure()
        try:
            send_msg(sock, req)
            reply = recv_msg(sock)
        except Exception:
            self.close()
            raise
        if not reply.get("ok"):
            raise RuntimeError(
                f"SimBridge {op} failed: {reply.get('error')}\n"
                f"{reply.get('traceback', '')}"
            )
        return reply

    def close(self) -> None:
        """Close the underlying Unix-domain socket if open."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
