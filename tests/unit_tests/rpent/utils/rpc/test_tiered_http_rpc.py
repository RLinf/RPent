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

"""Unit tests for the 2-tier HTTP RPC transport (msgpack and JSON)."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import msgpack
import numpy as np
import pytest

from rpent.utils.rpc import HttpRpcClient, HttpRpcServer, codec, http_rpc


class _Mode(Enum):
    FAST = "fast"


@contextmanager
def _running_server(dispatch: Any, **kw: Any) -> Iterator[tuple[HttpRpcServer, str]]:
    srv = HttpRpcServer(("127.0.0.1", 0), dispatch, **kw)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv, f"http://127.0.0.1:{int(srv.server_address[1])}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)


def test_tier1_msgpack_roundtrip_12_masks_bytes_and_scalars() -> None:
    rgb = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
    masks = [np.full((480, 640), i % 2 == 0, dtype=bool) for i in range(12)]
    payload = {
        "rgb": rgb,
        "masks": masks,
        "raw": b"\x00\x01\xfe\xff",
        "i64": np.int64(42),
        "f32": np.float32(1.25),
        "flag": np.bool_(True),
        "mode": _Mode.FAST,
        "path": Path("/tmp/demo.png"),
    }

    with _running_server(lambda _m, _a, kw: kw) as (_srv, url):
        with HttpRpcClient(url) as client:
            res = client.call("echo", kwargs=payload)
            assert client._use_msgpack is True
        np.testing.assert_array_equal(res["rgb"], rgb)
        assert res["rgb"].flags.writeable
        assert len(res["masks"]) == 12
        for got, exp in zip(res["masks"], masks):
            np.testing.assert_array_equal(got, exp)
            assert got.dtype == np.bool_
        assert res["raw"] == b"\x00\x01\xfe\xff"
        assert isinstance(res["i64"], np.int64) and res["i64"] == 42
        assert isinstance(res["f32"], np.float32) and res["f32"] == np.float32(1.25)
        assert isinstance(res["flag"], np.bool_) and bool(res["flag"]) is True
        assert res["mode"] == "fast"
        assert res["path"] == "/tmp/demo.png"

        # Verify raw msgpack wire format carries raw ndarray bytes (not base64).
        body = codec.encode_payload(
            {"method": "echo", "args": [], "kwargs": {"arr": rgb[:4, :4]}}, binary=True
        )
        with httpx.Client(trust_env=False) as http:
            resp = http.post(
                f"{url}/call",
                content=body,
                headers={"Content-Type": codec.MSGPACK_V1_MEDIA_TYPE},
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"] == codec.MSGPACK_V1_MEDIA_TYPE
            wire = msgpack.unpackb(resp.content, raw=False)
            assert wire["result"]["arr"]["__ndarray__"] is True
            assert isinstance(wire["result"]["arr"]["data"], bytes)


def test_tier2_json_prefer_msgpack_false_and_urllib_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arr = np.arange(32, dtype=np.float32).reshape(4, 8)
    raw = b"\x01\x02\x03"

    with _running_server(lambda _m, _a, kw: kw) as (_srv, url):
        with HttpRpcClient(url, prefer_msgpack=False) as client:
            res = client.call("echo", kwargs={"arr": arr, "raw": raw})
        np.testing.assert_array_equal(res["arr"], arr)
        assert res["raw"] == raw

        # Simulate core-only environment without httpx (urllib fallback).
        monkeypatch.setattr(http_rpc, "_httpx", None)
        with HttpRpcClient(url) as client:
            res2 = client.call("echo", kwargs={"arr": arr, "raw": raw})
        np.testing.assert_array_equal(res2["arr"], arr)
        assert res2["raw"] == raw

    # Legacy _NumpyEncoder / _from_json symbols stay compatible.
    encoded = json.dumps({"a": arr, "b": raw}, cls=http_rpc._NumpyEncoder)
    decoded = http_rpc._from_json(json.loads(encoded))
    np.testing.assert_array_equal(decoded["a"], arr)
    assert decoded["b"] == raw


def test_http_415_fallback_json_and_early_error_close() -> None:
    seen: list[str] = []

    class _JsonOnlyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].lower()
            seen.append(ctype)
            if ctype != codec.JSON_MEDIA_TYPE:
                body = json.dumps({"ok": False, "error": "json only"}).encode("utf-8")
                self.send_response(415)
                self.send_header("Content-Type", codec.JSON_MEDIA_TYPE)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(body)
                return
            req = json.loads(
                self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
            )
            body = json.dumps({"ok": True, "result": req["kwargs"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", codec.JSON_MEDIA_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    legacy = ThreadingHTTPServer(("127.0.0.1", 0), _JsonOnlyHandler)
    t = threading.Thread(target=legacy.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{int(legacy.server_address[1])}"
        with HttpRpcClient(url) as client:
            assert client.call("ping", kwargs={"x": 1}) == {"x": 1}
            assert client.call("ping", kwargs={"x": 2}) == {"x": 2}
            assert client._use_msgpack is False
    finally:
        legacy.shutdown()
        legacy.server_close()
        t.join(timeout=3.0)

    assert seen == [
        codec.MSGPACK_V1_MEDIA_TYPE,
        codec.JSON_MEDIA_TYPE,
        codec.JSON_MEDIA_TYPE,
    ]

    with _running_server(lambda _m, _a, _kw: {"ok": True}) as (_srv, url):
        with httpx.Client(trust_env=False) as http:
            r404 = http.post(f"{url}/nope", content=b"{}")
            assert r404.status_code == 404
            assert r404.headers.get("connection", "").lower() == "close"
            r415 = http.post(
                f"{url}/call", content=b"{}", headers={"Content-Type": "text/plain"}
            )
            assert r415.status_code == 415
            assert r415.headers.get("connection", "").lower() == "close"


def test_http_rpc_handler_enables_tcp_nodelay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP/1.1 keep-alive handler sets TCP_NODELAY to avoid 40ms Nagle stalls."""
    assert http_rpc._HttpRpcHandler.disable_nagle_algorithm is True
    nodelay_values: list[int] = []
    orig_setup = http_rpc._HttpRpcHandler.setup

    def _recording_setup(self: http_rpc._HttpRpcHandler) -> None:
        orig_setup(self)
        nodelay_values.append(
            self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        )

    monkeypatch.setattr(http_rpc._HttpRpcHandler, "setup", _recording_setup)
    with _running_server(lambda _m, _a, _kw: {"ok": True}) as (_srv, url):
        with HttpRpcClient(url) as client:
            assert client.call("ping") == {"ok": True}
    assert nodelay_values and all(v != 0 for v in nodelay_values)
