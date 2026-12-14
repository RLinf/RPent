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

"""Unit tests for the RUAInfer protocol bridge adapter (protocol & server)."""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pytest

from components.models.fast_perception.client import FastPerceptionClient
from components.models.molmo.client import MolmoClient
from components.models.ruainfer.protocol import (
    GrounderClient,
    ManifestDiscoveryError,
    ModelRole,
    RoleRpcTransport,
    SegmenterClient,
    fetch_ruainfer_manifest,
    resolve_bridge_endpoint,
)
from components.models.ruainfer.server import RUAInferBridgeFacade, _build_argparser
from components.models.sam3.client import Sam3Client
from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer


class _MockRUAInferTransport(RoleRpcTransport):
    """In-memory mock of upstream RUAInfer RoleRpcTransport."""

    def __init__(self, handler: Any) -> None:
        super().__init__("http://127.0.0.1:0", prefer_msgpack=False, allow_shm=False)
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        kwargs: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self._handler(method, payload)


class _LoopbackFacadeClient:
    """Native RPent RpcClient dispatching directly into a facade."""

    def __init__(self, facade: RUAInferBridgeFacade) -> None:
        self._facade = facade

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        return self._facade._dispatch(method, args, dict(kwargs or {}))


def _png_bytes(width: int = 16, height: int = 12) -> bytes:
    arr = np.full((height, width, 3), 90, dtype=np.uint8)
    buf = io.BytesIO()
    imageio.imwrite(buf, arr, format="png")
    return buf.getvalue()


def test_sam3_role_translates_point_and_mask_roundtrip() -> None:
    expected_mask = np.zeros((12, 16), dtype=bool)
    expected_mask[2:7, 5:11] = True

    def handle(method: str, kw: dict[str, Any]) -> dict[str, Any]:
        assert method == "segmenter.segment"
        assert isinstance(kw["image"], bytes)
        return {
            "found": True,
            "score": 0.93,
            "box_xyxy": [5.0, 2.0, 11.0, 7.0],
            "mask": expected_mask,
            "mask_shape": [12, 16],
        }

    upstream = _MockRUAInferTransport(handle)
    facade = RUAInferBridgeFacade(
        role="sam3",
        upstream_client=SegmenterClient(upstream),
    )
    assert "sam3.segment" in facade._rpc
    assert "sam3.segment" in facade._readonly_methods

    client = Sam3Client(_LoopbackFacadeClient(facade))  # type: ignore[arg-type]

    # Native RPent point is [row, col]; RUAInfer expects point_xy = [x, y] = [col, row].
    res = client.segment(_png_bytes(16, 12), point=[4, 9], min_score=0.25)
    assert upstream.calls[-1][0] == "segmenter.segment"
    assert upstream.calls[-1][1]["point_xy"] == [9.0, 4.0]
    assert upstream.calls[-1][1]["min_score"] == pytest.approx(0.25)
    assert res.found is True
    assert res.score == pytest.approx(0.93)
    assert res.box == [5.0, 2.0, 11.0, 7.0]
    assert res.mask_shape == (12, 16)
    assert res.mask is not None and np.array_equal(res.mask, expected_mask)

    # Text prompt translation
    res_text = client.segment(_png_bytes(16, 12), text_prompt="the blue mug")
    assert upstream.calls[-1][1]["text_prompt"] == "the blue mug"
    assert "point_xy" not in upstream.calls[-1][1]
    assert res_text.found is True


def test_sam3_role_translates_miss_response() -> None:
    upstream = _MockRUAInferTransport(
        lambda method, kw: {"found": False, "score": 0.1, "reason": "no object"}
    )
    facade = RUAInferBridgeFacade(
        role="sam3",
        upstream_client=SegmenterClient(upstream),
    )
    client = Sam3Client(_LoopbackFacadeClient(facade))  # type: ignore[arg-type]
    res = client.segment(_png_bytes(), text_prompt="missing")
    assert res.found is False
    assert res.score == pytest.approx(0.1)
    assert res.reason == "no object"
    assert res.mask is None


def test_molmo_role_translates_ground_surface_and_verify() -> None:
    def handle(method: str, kw: dict[str, Any]) -> dict[str, Any]:
        if method == "grounder.ground":
            if kw["query"] == "missing":
                return {"found": False, "image_size": [16, 12], "answer": "not found"}
            return {
                "found": True,
                "point_xy": [10.5, 6.0],
                "image_size": [16, 12],
                "answer": "<points coords='1 656 500'/>",
            }
        assert method == "grounder.verify"
        return {"answer": "yes", "verified": True}

    upstream = _MockRUAInferTransport(handle)
    facade = RUAInferBridgeFacade(
        role="molmo",
        upstream_client=GrounderClient(upstream),
    )
    assert {"molmo.ground", "molmo.verify"} <= set(facade._rpc)
    assert {"molmo.ground", "molmo.verify"} <= facade._readonly_methods

    client = MolmoClient(_LoopbackFacadeClient(facade))  # type: ignore[arg-type]

    g_default = client.ground(_png_bytes(), "red cup")
    assert upstream.calls[-1][0] == "grounder.ground"
    assert upstream.calls[-1][1]["mode"] == "manipulation"
    assert g_default.found is True
    assert g_default.point_xy == (10.5, 6.0)
    assert g_default.image_size == (16, 12)

    g_surface = client.ground_surface(_png_bytes(), "table surface")
    assert upstream.calls[-1][0] == "grounder.ground"
    assert upstream.calls[-1][1]["mode"] == "surface"
    assert g_surface.found is True

    g_native = client.ground(_png_bytes(), "mug handle", point_mode="native")
    assert upstream.calls[-1][1]["mode"] == "native"
    assert g_native.found is True

    g_miss = client.ground(_png_bytes(), "missing")
    assert g_miss.found is False
    assert g_miss.point_xy is None
    assert g_miss.image_size == (16, 12)

    ans = client.verify(_png_bytes(), "blue cup", isolated=True)
    assert upstream.calls[-1][0] == "grounder.verify"
    assert upstream.calls[-1][1]["query"] == "blue cup"
    assert upstream.calls[-1][1]["isolated"] is True
    assert ans == "yes"


def test_fast_perception_role_translates_frames_and_masks() -> None:
    rgb = np.full((12, 16, 3), 77, dtype=np.uint8)
    world_xyz = np.ones((12, 16, 3), dtype=np.float64)
    world_xyz[0, 0] = np.nan
    region_mask = np.zeros((12, 16), dtype=bool)
    region_mask[3:8, 4:10] = True

    def handle(method: str, kw: dict[str, Any]) -> dict[str, Any]:
        assert method == "segmenter.perceive"
        assert kw["observation_id"] == "obs_42"
        assert len(kw["frames"]) == 1
        in_frame = kw["frames"][0]
        assert in_frame["camera"] == "agentview"
        assert np.array_equal(in_frame["rgb"], rgb)
        assert np.array_equal(
            in_frame["valid_depth"], np.isfinite(world_xyz).all(axis=2)
        )
        return {
            "observation_id": "obs_42",
            "frames": [
                [
                    {
                        "score": 0.88,
                        "valid_mask": region_mask,
                        "label": {"region_id": "r0", "category": "bowl"},
                        "matching": {"category": "bowl"},
                        "image_sector": {"horizontal": "center", "vertical": "middle"},
                        "box_xyxy": [4.0, 3.0, 10.0, 8.0],
                    }
                ]
            ],
            "stats": {"frontend_seconds": 0.05},
        }

    upstream = _MockRUAInferTransport(handle)
    facade = RUAInferBridgeFacade(
        role="fast_perception",
        upstream_client=SegmenterClient(upstream),
    )
    assert "fast_perception.perceive" in facade._rpc
    assert "fast_perception.perceive" in facade._readonly_methods

    client = FastPerceptionClient(_LoopbackFacadeClient(facade))  # type: ignore[arg-type]
    frame = SimpleNamespace(
        observation_id="obs_42",
        camera="agentview",
        rgb=rgb,
        world_xyz=world_xyz,
    )
    rows, stats = client.perceive([frame])
    assert len(rows) == 1
    out_frame, regions = rows[0]
    assert out_frame is frame
    assert len(regions) == 1
    assert regions[0]["score"] == pytest.approx(0.88)
    assert np.array_equal(regions[0]["valid_mask"], region_mask)
    assert regions[0]["label"] == {"region_id": "r0", "category": "bowl"}
    assert regions[0]["matching"] == {"category": "bowl"}
    assert regions[0]["image_sector"] == {"horizontal": "center", "vertical": "middle"}
    assert regions[0]["box_xyxy"] == [4.0, 3.0, 10.0, 8.0]
    assert stats == {"frontend_seconds": 0.05}


def test_http_bridge_end_to_end_manifest_and_rpc() -> None:
    upstream_calls: list[dict[str, Any]] = []
    mask = np.zeros((8, 10), dtype=bool)
    mask[1:4, 2:6] = True

    class _MockUpstreamServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            if self.path == "/v1/ruainfer/manifest":
                body = json.dumps(
                    {
                        "protocol_version": "1.0",
                        "stack": "ruainfer",
                        "hardware": "gpu",
                        "roles": {
                            "segmenter": {
                                "url": "/roles/segmenter",
                                "capabilities": ["segment", "perceive"],
                            },
                            "segmenter:sam3": {
                                "url": "/roles/sam3",
                                "capabilities": ["segment"],
                            },
                            "grounder": {
                                "url": "/roles/grounder",
                                "capabilities": ["ground", "verify"],
                            },
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            upstream_calls.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "req": req,
                }
            )
            body = json.dumps(
                {
                    "result": {
                        "found": True,
                        "score": 0.85,
                        "box_xyxy": [2.0, 1.0, 6.0, 4.0],
                        "mask": {
                            "__ndarray__": True,
                            "shape": [8, 10],
                            "dtype": "bool",
                            "encoding": "base64",
                            "data": base64.b64encode(mask.tobytes()).decode("ascii"),
                        },
                        "mask_shape": [8, 10],
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamServer)
    upstream_thread = threading.Thread(target=upstream_srv.serve_forever, daemon=True)
    upstream_thread.start()
    try:
        base_url = f"http://127.0.0.1:{upstream_srv.server_address[1]}"
        manifest = fetch_ruainfer_manifest(
            base_url, prefer_msgpack=False, allow_shm=False
        )
        assert ModelRole.SEGMENTER in manifest.roles
        assert "segmenter:sam3" in manifest.named_roles

        ep = resolve_bridge_endpoint(
            "sam3",
            ruainfer_url=base_url,
            api_key="secret-token",
            prefer_msgpack=False,
            allow_shm=False,
        )
        assert ep.url == f"{base_url}/roles/sam3"
        assert ep.api_key == "secret-token"

        facade = RUAInferBridgeFacade(
            role="sam3",
            ruainfer_url=base_url,
            api_key="secret-token",
            prefer_msgpack=False,
            allow_shm=False,
        )
        bridge_srv = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
        bridge_thread = threading.Thread(target=bridge_srv.serve_forever, daemon=True)
        bridge_thread.start()
        try:
            bhost, bport = bridge_srv.server_address
            rpc_client = HttpRpcClient(f"http://{bhost}:{bport}")
            sam3 = Sam3Client(rpc_client)
            res = sam3.segment(_png_bytes(10, 8), point=[3, 5])
            assert res.found is True
            assert res.mask is not None and np.array_equal(res.mask, mask)
        finally:
            bridge_srv.shutdown()
            bridge_srv.server_close()
            facade.close()
    finally:
        upstream_srv.shutdown()
        upstream_srv.server_close()

    assert len(upstream_calls) == 1
    assert upstream_calls[0]["path"] == "/roles/sam3/rpc"
    assert upstream_calls[0]["auth"] == "Bearer secret-token"
    assert upstream_calls[0]["req"]["method"] == "segmenter.segment"
    assert upstream_calls[0]["req"]["kwargs"]["point_xy"] == [5.0, 3.0]


def test_manifest_discovery_rejects_missing_role() -> None:
    with pytest.raises(ManifestDiscoveryError):
        fetch_ruainfer_manifest("http://127.0.0.1:1", timeout_s=0.2)


def test_server_cli_argparser() -> None:
    parser = _build_argparser()
    args = parser.parse_args(
        [
            "--role",
            "molmo",
            "--host",
            "127.0.0.1",
            "--port",
            "8115",
            "--ruainfer-url",
            "http://127.0.0.1:9000",
            "--api-key",
            "abc",
            "--no-prefer-msgpack",
            "--no-allow-shm",
        ]
    )
    assert args.role == "molmo"
    assert args.host == "127.0.0.1"
    assert args.port == 8115
    assert args.ruainfer_url == "http://127.0.0.1:9000"
    assert args.api_key == "abc"
    assert args.prefer_msgpack is False
    assert args.allow_shm is False
