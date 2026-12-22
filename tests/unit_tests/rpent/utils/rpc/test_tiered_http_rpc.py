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
import time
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

from rpent.utils.rpc import (
    HttpRpcClient,
    HttpRpcServer,
    RpcError,
    SocketRpcClient,
    codec,
    http_rpc,
    make_rpc_client,
)
from rpent.utils.rpc.rpc_facade import make_error_response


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
        "items": {0: "obj_a", 1: "obj_b"},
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
        assert res["items"] == {"0": "obj_a", "1": "obj_b"}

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
            clen = int(self.headers.get("Content-Length", 0))
            req_body = self.rfile.read(clen) if clen > 0 else b""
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
            req = codec.decode_payload(req_body, binary=False)
            body = codec.encode_payload(
                {"ok": True, "result": req["kwargs"]}, binary=False
            )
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
        big = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
        with HttpRpcClient(url) as client:
            res = client.call("ping", kwargs={"frame": big})
            np.testing.assert_array_equal(res["frame"], big)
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
            big_raw = b"x" * (921 * 1024)
            r415 = http.post(
                f"{url}/call", content=big_raw, headers={"Content-Type": "text/plain"}
            )
            assert r415.status_code == 415
            assert r415.headers.get("connection", "").lower() == "close"

        host, port = "127.0.0.1", int(_srv.server_address[1])
        for bad_len in ("abc", "-1"):
            with socket.create_connection((host, port), timeout=5.0) as sock:
                sock.sendall(
                    f"POST /call HTTP/1.1\r\nHost: {host}\r\nContent-Length: {bad_len}\r\n\r\n".encode()
                )
                resp_head = sock.recv(4096)
            assert b"400 Bad Request" in resp_head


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


def test_legacy_main_200_json_decode_fallback_and_confirmed_error() -> None:
    """Client downgrades on legacy main HTTP 200 JSON decode errors, not after msgpack is confirmed."""
    seen_ct: list[str] = []

    class _LegacyMainHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            seen_ct.append(self.headers.get("Content-Type", ""))
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                req = json.loads(body)
                resp: dict[str, Any] = {"ok": True, "result": req["kwargs"]}
            except Exception as exc:
                resp = make_error_response(exc)
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    legacy = ThreadingHTTPServer(("127.0.0.1", 0), _LegacyMainHandler)
    t = threading.Thread(target=legacy.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{int(legacy.server_address[1])}"
        with HttpRpcClient(url) as client:
            assert client.call("echo", kwargs={"x": 1}) == {"x": 1}
            assert client.call("echo", kwargs={"x": 2}) == {"x": 2}
            assert client._use_msgpack is False
    finally:
        legacy.shutdown()
        legacy.server_close()
        t.join(timeout=3.0)
    assert seen_ct == [
        codec.MSGPACK_V1_MEDIA_TYPE,
        codec.JSON_MEDIA_TYPE,
        codec.JSON_MEDIA_TYPE,
    ]

    def _raise_json_err(method: str, _a: tuple, _kw: dict) -> Any:
        if method == "fail":
            raise json.JSONDecodeError("app error", "{}", 0)
        return "ok"

    with _running_server(_raise_json_err) as (_srv, url):
        with HttpRpcClient(url) as client:
            assert client.call("ping") == "ok"
            assert client._msgpack_confirmed is True
            with pytest.raises(RpcError, match="app error"):
                client.call("fail")
            assert client._use_msgpack is True


def test_http_keepalive_idle_timeout_and_slow_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle keep-alive sockets close after handler.timeout while slow dispatch still finishes."""
    monkeypatch.setattr(http_rpc._HttpRpcHandler, "timeout", 0.2)
    finished = threading.Event()
    orig_finish = http_rpc._HttpRpcHandler.finish

    def _recording_finish(self: http_rpc._HttpRpcHandler) -> None:
        try:
            orig_finish(self)
        finally:
            finished.set()

    monkeypatch.setattr(http_rpc._HttpRpcHandler, "finish", _recording_finish)

    def _dispatch(method: str, _a: tuple, _kw: dict) -> str:
        if method == "slow":
            time.sleep(0.35)
        return "ok"

    with _running_server(_dispatch) as (_srv, url):
        with HttpRpcClient(url) as client:
            assert client.call("slow", timeout_s=2.0) == "ok"
        assert finished.wait(timeout=2.0)

        finished.clear()
        unclosed = HttpRpcClient(url)
        assert unclosed.call("fast") == "ok"
        assert finished.wait(timeout=2.0)


@pytest.mark.parametrize("use_httpx", [True, False])
def test_http_rpc_client_post_close_raises(
    monkeypatch: pytest.MonkeyPatch, use_httpx: bool
) -> None:
    """Calling call() after close() fails closed without sending HTTP traffic."""
    calls: list[str] = []
    if not use_httpx:
        monkeypatch.setattr(http_rpc, "_httpx", None)

    with _running_server(lambda m, _a, _kw: calls.append(m) or "ok") as (_srv, url):
        client = HttpRpcClient(url)
        assert client.call("healthz") == "ok"
        client.close()
        with pytest.raises(RpcError, match="closed"):
            client.call("healthz")
    assert calls == ["healthz"]


@pytest.mark.parametrize(
    ("endpoint", "expected_target"),
    [
        ("127.0.0.1:8080", "http://127.0.0.1:8080/call"),
        ("127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1/call"),
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080/call"),
        ("http://example.com", "http://example.com/call"),
        ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1/call"),
        ("https://example.com/rpc", "https://example.com/rpc/call"),
        ("HTTPS://example.com:8443/v1", "https://example.com:8443/v1/call"),
    ],
)
def test_make_rpc_client_valid_and_invalid_endpoints(
    endpoint: str, expected_target: str
) -> None:
    client = make_rpc_client(endpoint)
    try:
        assert isinstance(client, HttpRpcClient)
        assert client._call_target == expected_target
    finally:
        client.close()


def test_make_rpc_client_socket_and_invalid_urls() -> None:
    sock_client = make_rpc_client("socket://127.0.0.1:9000")
    try:
        assert isinstance(sock_client, SocketRpcClient)
    finally:
        sock_client.close()

    for bad in (
        "https://",
        "http:///",
        "http://:8080",
        "http://127.0.0.1:notaport/prefix",
        "http://127.0.0.1:0/prefix",
        "127.0.0.1:0",
        "ftp://127.0.0.1:21",
    ):
        with pytest.raises(ValueError):
            make_rpc_client(bad)
