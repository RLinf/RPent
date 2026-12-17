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

"""Unit tests for the thin MolmoClient wrapper delegating to GrounderClient."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest
from PIL import Image

from components.infra.inference.clients import GrounderClient
from components.infra.inference.contracts import GroundResult
from components.infra.inference.transport import RoleRpcTransport
from components.models.molmo.client import MolmoClient, MolmoResult


def _png_bytes(width: int = 80, height: int = 40) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRoleTransport(RoleRpcTransport):
    def __init__(self, handler: Any) -> None:
        super().__init__("http://127.0.0.1:0", prefer_msgpack=False, allow_shm=False)
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self._handler(method, payload)


def test_molmo_result_aliases_ground_result() -> None:
    assert MolmoResult is GroundResult


def test_molmo_client_delegates_ground_and_surface_to_grounder_protocol() -> None:
    transport = _FakeRoleTransport(
        lambda method, kw: (
            {"capabilities": ["ground", "verify"]}
            if method == "grounder.describe"
            else {
                "found": True,
                "point_xy": [12.5, 24.0],
                "image_size": [80, 40],
                "answer": "<points coords='1 156 600'/>",
            }
        )
    )
    client = MolmoClient(transport)
    assert client.describe() == {"capabilities": ["ground", "verify"]}

    res = client.ground(_png_bytes(), "the red cup")
    assert transport.calls[-1][0] == "grounder.ground"
    assert transport.calls[-1][1]["mode"] == "manipulation"
    assert transport.calls[-1][1]["query"] == "the red cup"
    assert res.found is True
    assert res.point_xy == (12.5, 24.0)
    assert res.image_size == (80, 40)

    surf = client.ground_surface(_png_bytes(), "the table surface")
    assert transport.calls[-1][0] == "grounder.ground"
    assert transport.calls[-1][1]["mode"] == "surface"
    assert surf.point_xy == (12.5, 24.0)


def test_molmo_client_delegates_verify_and_supports_ndarray() -> None:
    transport = _FakeRoleTransport(
        lambda method, kw: {"answer": "yes", "verified": True}
    )
    client = MolmoClient(GrounderClient(transport), point_mode="native")
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    assert client.verify(rgb, "the blue cup", point_xy=[10, 5], isolated=True) == "yes"
    method, kw = transport.calls[0]
    assert method == "grounder.verify"
    assert kw["query"] == "the blue cup"
    assert kw["point_xy"] == [10.0, 5.0]
    assert kw["isolated"] is True


def test_molmo_client_rejects_invalid_mode_and_coordinates() -> None:
    transport = _FakeRoleTransport(
        lambda *_: {"found": True, "point_xy": [float("nan"), 1]}
    )
    with pytest.raises(ValueError, match="point_mode"):
        MolmoClient(transport, point_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="point_xy"):
        MolmoClient(transport).ground(_png_bytes(), "the cup")


def test_molmo_client_http_loopback_roundtrip() -> None:
    seen: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append(req)
            body = json.dumps(
                {
                    "result": {
                        "found": True,
                        "point_xy": [40.0, 20.0],
                        "image_size": [80, 40],
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        client = MolmoClient(
            RoleRpcTransport(url, prefer_msgpack=False, allow_shm=False)
        )
        try:
            result = client.ground(_png_bytes(), "cup rim")
        finally:
            client.grounder.transport.close()
    finally:
        server.shutdown()
        server.server_close()

    assert len(seen) == 1
    assert seen[0]["method"] == "grounder.ground"
    assert result.found is True
    assert result.point_xy == (40.0, 20.0)
