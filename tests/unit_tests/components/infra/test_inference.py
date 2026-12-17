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

"""Offline unit tests for standalone and RUAInfer-backed ``components.infra.inference``."""

from __future__ import annotations

import ast
import contextlib
import json
import threading
from argparse import Namespace
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pytest

from components.infra.inference import (
    JSON_MEDIA_TYPE,
    MSGPACK_V1_MEDIA_TYPE,
    AMActor,
    AMActorClient,
    CustomRole,
    CustomRoleClient,
    Grounder,
    GrounderClient,
    GroundResult,
    InferenceConfig,
    ManifestDiscoveryError,
    ModelRole,
    PerceiveFrame,
    PerceiveResult,
    RoleEndpointConfig,
    RoleRpcError,
    RoleRpcServer,
    RoleRpcTransport,
    Segmenter,
    SegmenterClient,
    SegmentResult,
    VerifyResult,
    build_inference_context,
    parse_model_role,
    split_model_role,
)
from components.infra.inference.transport import (
    _prepare_wire_value,
    _restore_wire_value,
)


@contextlib.contextmanager
def _http_server(
    handler_fn: Callable[
        [str, str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]
    ],
) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            status, resp_headers, resp_body = handler_fn(
                method, self.path, headers, body
            )
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_zero_ruainfer_imports_in_rpent_package() -> None:
    """RPent must never import ``ruainfer`` anywhere under ``rpent/``."""
    repo_root = Path(__file__).resolve().parents[4]
    offenders: list[str] = []
    for path in sorted((repo_root / "rpent").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ruainfer" or alias.name.startswith("ruainfer."):
                        offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "ruainfer" or node.module.startswith("ruainfer."):
                    offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def test_roles_and_config_direct_urls_mode() -> None:
    assert parse_model_role("grounder") is ModelRole.GROUNDER
    assert parse_model_role("AM-Actor") is ModelRole.AM_ACTOR
    with pytest.raises(ValueError, match="unknown model role"):
        parse_model_role("invalid_role")

    args = Namespace(
        ruainfer_url=None,
        planner_url="http://127.0.0.1:18000/v1/",
        planner_model="Qwen3.8-27B",
        planner_api_key="planner-key",
        observer_url="http://127.0.0.1:18001/v1",
        observer_model="Qwen3.8-Obs",
        observer_api_key="obs-key",
        grounder_url="http://127.0.0.1:18002",
        segmenter_url="http://127.0.0.1:18003",
        segmenter_sam3_url="http://127.0.0.1:18004",
        am_actor_url="http://127.0.0.1:18005",
        custom_url="http://127.0.0.1:18006",
    )
    cfg = InferenceConfig.from_args(args)
    assert cfg.ruainfer_url is None
    assert cfg.has_any_endpoint() is True

    with build_inference_context(cfg) as ctx:
        assert ctx.manifest is None
        assert ctx.planner is not None
        assert ctx.planner.url == "http://127.0.0.1:18000/v1"
        assert ctx.planner.protocol == "openai_http"
        assert ctx.planner.model_id == "Qwen3.8-27B"
        assert ctx.planner.api_key == "planner-key"
        assert ctx.observer is not None
        assert ctx.observer.url == "http://127.0.0.1:18001/v1"
        assert isinstance(ctx.grounder, Grounder)
        assert isinstance(ctx.segmenter, Segmenter)
        assert isinstance(ctx.am_actor, AMActor)
        assert isinstance(ctx.custom, CustomRole)
        sam3 = ctx.named_segmenter("sam3")
        assert sam3 is not None and sam3 is not ctx.segmenter
        assert ctx.named_segmenter("perceive") is ctx.segmenter


def test_ruainfer_manifest_discovery_and_mixed_overrides() -> None:
    manifest_payload = {
        "protocol_version": "1.0",
        "stack": "lento",
        "hardware": "b300",
        "roles": {
            "planner": {
                "url": "http://127.0.0.1:19000/v1",
                "protocol": "openai_http",
                "model_id": "Qwen3.8-27B-NVFP4",
                "capabilities": ["chat", "evict"],
            },
            "observer": {
                "url": "/observer/v1",
                "protocol": "openai_http",
                "model_id": "Qwen3.8-Obs-FP8",
            },
            "grounder": {
                "url": "http://127.0.0.1:19002",
                "protocol": "role_rpc",
                "model_id": "Molmo2-8B",
            },
            "segmenter": {
                "url": "http://127.0.0.1:19003",
                "protocol": "role_rpc",
                "model_id": "FastSAM+SigLIP2",
            },
        },
    }

    def _handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers, body
        if method == "GET" and path == "/v1/ruainfer/manifest":
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(manifest_payload).encode("utf-8"),
            )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"not found"}'

    with _http_server(_handler) as base_url:
        # Pure manifest mode
        cfg_manifest = InferenceConfig(ruainfer_url=base_url)
        with build_inference_context(cfg_manifest) as ctx:
            assert ctx.manifest is not None
            assert ctx.manifest.stack == "lento"
            assert ctx.manifest.hardware == "b300"
            assert ctx.planner is not None
            assert ctx.planner.model_id == "Qwen3.8-27B-NVFP4"
            assert ctx.observer is not None
            assert ctx.observer.url == f"{base_url}/observer/v1"
            assert ctx.grounder is not None
            assert ctx.segmenter is not None

        # Mixed mode: per-role override wins over manifest
        cfg_mixed = InferenceConfig(
            ruainfer_url=base_url,
            grounder=RoleEndpointConfig(
                role=ModelRole.GROUNDER,
                url="http://127.0.0.1:29999",
                model_id="CustomGrounder",
            ),
            observer=RoleEndpointConfig(
                role=ModelRole.OBSERVER,
                model_id="OverriddenObserverModel",
            ),
        )
        with build_inference_context(cfg_mixed) as ctx:
            assert ctx.grounder is not None
            assert ctx.endpoint(ModelRole.GROUNDER).url == "http://127.0.0.1:29999"
            assert ctx.endpoint(ModelRole.GROUNDER).model_id == "CustomGrounder"
            # Observer keeps manifest URL while taking overridden model_id
            assert ctx.observer is not None
            assert ctx.observer.url == f"{base_url}/observer/v1"
            assert ctx.observer.model_id == "OverriddenObserverModel"


def test_manifest_discovery_error_on_bad_status() -> None:
    def _handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del method, path, headers, body
        return 503, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"unavailable"}'

    with _http_server(_handler) as base_url:
        with pytest.raises(ManifestDiscoveryError, match="HTTP 503"):
            build_inference_context(InferenceConfig(ruainfer_url=base_url))


def test_role_clients_json_fallback_and_root_post() -> None:
    """Plain external JSON HTTP server: rejects msgpack (415) and serves on POST /."""
    seen_methods: list[tuple[str, dict[str, Any]]] = []
    seen_auth: list[str | None] = []

    def _handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        if method == "GET" and path == "/health":
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok": true}'
        if method == "POST" and path == "/rpc":
            return 404, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"no /rpc"}'
        if headers.get("content-type", "").startswith(MSGPACK_V1_MEDIA_TYPE):
            return 415, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"json only"}'
        seen_auth.append(headers.get("authorization"))
        req = _restore_wire_value(json.loads(body.decode("utf-8")))
        rpc_method = req["method"]
        kw = req.get("kwargs", {})
        seen_methods.append((rpc_method, kw))

        if rpc_method == "grounder.describe":
            res = {"role": "grounder", "model": "plain-json-grounder"}
        elif rpc_method == "grounder.ground":
            res = {
                "found": True,
                "point_xy": [123.5, 64.0],
                "image_size": [320, 240],
                "answer": "<point x='123.5' y='64.0'>",
            }
        elif rpc_method == "grounder.verify":
            res = {"answer": "yes", "verified": True, "confidence": 0.95}
        elif rpc_method == "segmenter.segment":
            mask = np.zeros((16, 16), dtype=bool)
            mask[4:10, 5:12] = True
            res = {
                "found": True,
                "score": 0.88,
                "box_xyxy": [5.0, 4.0, 12.0, 10.0],
                "mask": _prepare_wire_value(mask, binary=False, shm_arena=None),
                "mask_shape": [16, 16],
            }
        else:
            return (
                400,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(
                    {"error": {"code": "UNKNOWN_METHOD", "message": rpc_method}}
                ).encode("utf-8"),
            )
        return (
            200,
            {"Content-Type": JSON_MEDIA_TYPE},
            json.dumps({"result": res}).encode("utf-8"),
        )

    with _http_server(_handler) as base_url:
        transport = RoleRpcTransport(
            base_url,
            prefer_msgpack=True,
            allow_shm=False,
            api_key="secret-token",
        )
        try:
            assert transport.health()["ok"] is True
            grounder = GrounderClient(transport)
            desc = grounder.describe()
            assert desc["model"] == "plain-json-grounder"

            rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            g_res = grounder.ground(rgb, "red mug", point_mode="surface")
            assert isinstance(g_res, GroundResult)
            assert g_res.found is True
            assert g_res.point_xy == (123.5, 64.0)
            assert g_res.image_size == (320, 240)

            v_res = grounder.verify(rgb, "red mug", isolated=True)
            assert isinstance(v_res, VerifyResult)
            assert v_res.verified is True
            assert v_res.answer == "yes"

            segmenter = SegmenterClient(transport)
            s_res = segmenter.segment(rgb, point_xy=[10, 8], box_xyxy=[2, 2, 14, 14])
            assert isinstance(s_res, SegmentResult)
            assert s_res.found is True
            assert s_res.box_xyxy == (5.0, 4.0, 12.0, 10.0)
            assert s_res.mask is not None and s_res.mask.shape == (16, 16)
            assert bool(s_res.mask[6, 7]) is True

            with pytest.raises(RoleRpcError, match="custom.unknown"):
                transport.call("custom.unknown")

            assert all(auth == "Bearer secret-token" for auth in seen_auth)
            assert [m for m, _ in seen_methods] == [
                "grounder.describe",
                "grounder.ground",
                "grounder.verify",
                "segmenter.segment",
                "custom.unknown",
            ]
            # Confirm unified [x, y] and mode keys on wire (no legacy keys)
            assert seen_methods[1][1]["mode"] == "surface"
            assert seen_methods[3][1]["point_xy"] == [10.0, 8.0]
            assert "point" not in seen_methods[3][1]
        finally:
            transport.close()


def test_msgpack_and_shm_zero_copy_roundtrip() -> None:
    """Msgpack v1 + same-host /dev/shm zero-copy for perceive/am_actor/custom."""
    saw_shm: list[bool] = []

    def _handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del method, path
        assert headers["content-type"] == MSGPACK_V1_MEDIA_TYPE
        raw_req = msgpack.unpackb(body, raw=False, strict_map_key=False)
        frame_rgb = raw_req.get("kwargs", {}).get("frames", [{}])[0].get("rgb")
        if isinstance(frame_rgb, dict) and frame_rgb.get("__shm__") is True:
            saw_shm.append(True)
        req = _restore_wire_value(raw_req)
        rpc_method = req["method"]
        kw = req["kwargs"]

        if rpc_method == "segmenter.perceive":
            rgb = kw["frames"][0]["rgb"]
            h, w = rgb.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[10:30, 20:40] = True
            res = {
                "observation_id": kw["observation_id"],
                "frames": [
                    [
                        {
                            "score": 0.91,
                            "valid_mask": mask,
                            "box_xyxy": [20.0, 10.0, 40.0, 30.0],
                            "label": {"category": "bowl"},
                            "matching": {"top3": []},
                            "image_sector": {"horizontal": "center"},
                        }
                    ]
                ],
                "stats": {"num_frames": 1},
            }
        elif rpc_method == "am_actor.act":
            res = {"actions": np.ones((4, 7), dtype=np.float32)}
        elif rpc_method == "custom.invoke":
            res = {
                "ok": True,
                "payload": {"action": kw["action"], "pong": kw["payload"]["x"] + 1},
            }
        elif rpc_method == "custom.ping":
            res = {"pong": kw["x"] + 1}
        else:
            res = {"ok": True}

        encoded = msgpack.packb(
            _prepare_wire_value({"result": res}, binary=True, shm_arena=None),
            use_bin_type=True,
        )
        return 200, {"Content-Type": MSGPACK_V1_MEDIA_TYPE}, bytes(encoded)

    with _http_server(_handler) as base_url:
        transport = RoleRpcTransport(base_url, prefer_msgpack=True, allow_shm=True)
        try:
            segmenter = SegmenterClient(transport)
            # Large RGB array (> 64 KiB) triggers /dev/shm zero-copy on Linux loopback.
            rgb = np.full((256, 256, 3), 77, dtype=np.uint8)
            valid_depth = np.ones((256, 256), dtype=bool)
            res = segmenter.perceive(
                "obs_001",
                [PerceiveFrame(camera="agentview", rgb=rgb, valid_depth=valid_depth)],
            )
            assert isinstance(res, PerceiveResult)
            assert res.observation_id == "obs_001"
            assert len(res.frames) == 1
            assert len(res.frames[0]) == 1
            region = res.frames[0][0]
            assert region.label["category"] == "bowl"
            assert region.box_xyxy == (20.0, 10.0, 40.0, 30.0)
            assert region.valid_mask.dtype == bool
            assert region.valid_mask.shape == (256, 256)
            assert bool(region.valid_mask[15, 25]) is True

            am = AMActorClient(transport)
            act_out = am.act({"state": [1.0, 2.0]})
            assert isinstance(act_out["actions"], np.ndarray)
            assert act_out["actions"].shape == (4, 7)

            custom = CustomRoleClient(transport)
            invoked = custom.invoke("ping", {"x": 41})
            assert invoked["ok"] is True
            assert invoked["payload"] == {"action": "ping", "pong": 42}
            assert custom.call("ping", x=41) == {"pong": 42}
            if Path("/dev/shm").is_dir():
                assert saw_shm == [True]
        finally:
            transport.close()


def test_inference_context_health_and_planner_evict() -> None:
    evict_calls: list[tuple[str, dict[str, Any]]] = []

    def _planner_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers
        if method == "GET" and path == "/health":
            return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"
        if method == "GET" and path == "/v1/models":
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                b'{"data":[{"id":"qwen"}]}',
            )
        if method == "POST" and path == "/v1/ruainfer/evict":
            evict_calls.append((path, json.loads(body.decode("utf-8"))))
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok":true}'
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    def _unsupported_evict_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del method, headers, body
        if path == "/health":
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok":true}'
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    with _http_server(_planner_handler) as planner_base:
        cfg = InferenceConfig(
            planner=RoleEndpointConfig(
                role=ModelRole.PLANNER,
                url=f"{planner_base}/v1",
                model_id="qwen",
            )
        )
        with build_inference_context(cfg) as ctx:
            health = ctx.check_health()
            assert health["planner"]["ok"] is True
            assert health["planner"]["status"] == 200
            assert ctx.evict_planner(episode_id="ep1", turn=3) is True
            assert evict_calls == [
                ("/v1/ruainfer/evict", {"episode_id": "ep1", "turn": 3})
            ]

    # Non-RUAInfer server returning 404 for /v1/ruainfer/evict is cached and skipped afterwards.
    with _http_server(_unsupported_evict_handler) as plain_base:
        cfg2 = InferenceConfig(
            planner=RoleEndpointConfig(
                role=ModelRole.PLANNER,
                url=f"{plain_base}/v1",
                model_id="gpt-5",
            )
        )
        with build_inference_context(cfg2) as ctx2:
            assert ctx2.evict_planner(episode_id="ep2", turn=1) is False
            assert ctx2._planner_evict_supported is False
            assert ctx2.evict_planner(episode_id="ep2", turn=2) is False


def test_split_model_role_and_dotted_variant_manifest_discovery() -> None:
    assert split_model_role("segmenter") == (ModelRole.SEGMENTER, None)
    assert split_model_role("segmenter.sam3") == (ModelRole.SEGMENTER, "sam3")
    assert split_model_role("segmenter:sam3") == (ModelRole.SEGMENTER, "sam3")
    for bad in ("", "unknown", "segmenter.", ".sam3", "segmenter:bad:extra"):
        with pytest.raises(ValueError):
            split_model_role(bad)

    def _sam3_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers, body
        if method == "GET" and path == "/health":
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok":true,"model":"sam3"}'
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    with _http_server(_sam3_handler) as sam3_url:
        manifest_payload = {
            "protocol_version": "1.0",
            "stack": "lento",
            "hardware": "rtx5090",
            "roles": {
                "segmenter.sam3": {
                    "url": sam3_url,
                    "protocol": "role_rpc",
                    "model_id": "sam3",
                    "capabilities": ["segment"],
                }
            },
        }

        def _manifest_handler(
            method: str, path: str, headers: dict[str, str], body: bytes
        ) -> tuple[int, dict[str, str], bytes]:
            del headers, body
            if method == "GET" and path == "/v1/ruainfer/manifest":
                return (
                    200,
                    {"Content-Type": JSON_MEDIA_TYPE},
                    json.dumps(manifest_payload).encode("utf-8"),
                )
            return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

        with _http_server(_manifest_handler) as base_url:
            cfg = InferenceConfig.from_args(
                Namespace(ruainfer_url=base_url, sam3_endpoint="http://127.0.0.1:9")
            )
            # --sam3-endpoint fills named_endpoints["sam3"]; without --segmenter-sam3-url it overrides manifest variant.
            with build_inference_context(cfg) as overridden_ctx:
                assert overridden_ctx.named_endpoint("sam3").url == "http://127.0.0.1:9"

            # --segmenter-sam3-url wins over --sam3-endpoint; socket:// is rejected.
            cfg_seg = InferenceConfig.from_args(
                Namespace(
                    segmenter_sam3_url="http://127.0.0.1:18888",
                    sam3_endpoint="http://127.0.0.1:9",
                )
            )
            assert cfg_seg.named_endpoints["sam3"].url == "http://127.0.0.1:18888"
            with pytest.raises(ValueError, match="--sam3-endpoint"):
                InferenceConfig.from_args(
                    Namespace(sam3_endpoint="socket://127.0.0.1:8114")
                )

            # Variant-only manifest check_health(roles=None and roles=["segmenter"]) probes segmenter.sam3 cleanly.
            with build_inference_context(InferenceConfig(ruainfer_url=base_url)) as ctx:
                assert ctx.named_segmenter("sam3") is not None
                all_health = ctx.check_health()
                assert set(all_health) == {"segmenter.sam3"}
                assert all_health["segmenter.sam3"]["ok"] is True

                seg_health = ctx.check_health(roles=["segmenter"])
                assert set(seg_health) == {"segmenter.sam3"}
                assert seg_health["segmenter.sam3"]["ok"] is True

                exact_health = ctx.check_health(roles=["segmenter.sam3"])
                assert exact_health["segmenter.sam3"]["ok"] is True


def test_role_rpc_server_roundtrip_errors_and_daemon_fail_fast() -> None:
    def _echo(value: int, array: np.ndarray | None = None) -> dict[str, Any]:
        if value < 0:
            raise ValueError("value must be non-negative")
        if value == 999:
            raise RuntimeError("boom")
        return {"value": value, "array": array}

    server = RoleRpcServer("custom", enable_shm_responses=True)
    server.register(
        "custom.describe", lambda: {"ok": True, "role": "custom"}, readonly=True
    )
    server.register("custom.echo", _echo)

    with server:
        for use_msgpack in (False, True):
            transport = RoleRpcTransport(
                server.url,
                prefer_msgpack=use_msgpack,
                allow_shm=use_msgpack,
            )
            try:
                assert transport.health()["ok"] is True
                arr = np.full((64, 64, 4), 5, dtype=np.uint8)
                res = transport.call("custom.echo", {"value": 7, "array": arr})
                assert res["value"] == 7
                assert np.array_equal(res["array"], arr)

                with pytest.raises(RoleRpcError, match="non-negative") as bad_arg:
                    transport.call("custom.echo", {"value": -1})
                assert bad_arg.value.status_code == 400

                with pytest.raises(RoleRpcError, match="unknown RPC method") as missing:
                    transport.call("custom.missing")
                assert missing.value.status_code == 404

                with pytest.raises(RoleRpcError, match="boom") as internal:
                    transport.call("custom.echo", {"value": 999})
                assert internal.value.status_code == 500
            finally:
                transport.close()

        class _CrashedDaemon:
            name = "custom"

            def poll(self) -> int:
                return 3

        dead_transport = RoleRpcTransport("http://127.0.0.1:9")
        try:
            with pytest.raises(
                RoleRpcError, match="exited with code 3 before becoming ready"
            ):
                dead_transport.wait_for_ready(timeout_s=5.0, daemon=_CrashedDaemon())
        finally:
            dead_transport.close()


def test_role_rpc_server_closes_early_errors_for_415_fallback_and_transfer_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket as py_socket
    import urllib.parse

    from components.infra.inference import server as rpc_server

    server = RoleRpcServer("custom", enable_shm_responses=False)
    server.register(
        "custom.echo",
        lambda value, array=None: {
            "value": value,
            "shape": list(array.shape) if array is not None else None,
        },
    )

    with server:
        # F2: server rejects msgpack with 415 and closes connection before unread body,
        # so httpx keep-alive JSON fallback succeeds on subsequent calls.
        monkeypatch.setattr(rpc_server, "is_msgpack_available", lambda: False)
        transport = RoleRpcTransport(server.url, prefer_msgpack=True, allow_shm=False)
        try:
            arr = np.zeros((4, 5), dtype=np.uint8)
            first = transport.call("custom.echo", {"value": 1, "array": arr})
            second = transport.call("custom.echo", {"value": 2, "array": arr})
            assert first == {"value": 1, "shape": [4, 5]}
            assert second == {"value": 2, "shape": [4, 5]}
        finally:
            transport.close()

        # Transfer-Encoding without Content-Length returns 411 with Connection: close.
        parsed = urllib.parse.urlsplit(server.url)
        with py_socket.create_connection(
            (parsed.hostname or "127.0.0.1", int(parsed.port or 80)), timeout=3.0
        ) as sock:
            sock.sendall(
                b"POST /rpc HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"\r\n"
            )
            raw_resp = sock.recv(4096).decode("utf-8", errors="replace")
        head, _, _ = raw_resp.partition("\r\n\r\n")
        assert head.splitlines()[0].startswith("HTTP/1.1 411")
        assert "connection: close" in head.lower()


def test_inference_config_preserves_unix_urls_when_normalizing() -> None:
    cfg = InferenceConfig.from_args(
        Namespace(
            grounder_url="unix:/tmp/grounder.sock",
            segmenter_url="unix:///tmp/segmenter.sock",
            sam3_endpoint="unix:/tmp/sam3.sock",
            segmenter_perceive_url="127.0.0.1:8119",
        )
    )
    assert cfg.grounder is not None and cfg.grounder.url == "unix:/tmp/grounder.sock"
    assert (
        cfg.segmenter is not None and cfg.segmenter.url == "unix:///tmp/segmenter.sock"
    )
    assert cfg.named_endpoints["sam3"].url == "unix:/tmp/sam3.sock"
    assert cfg.named_endpoints["perceive"].url == "http://127.0.0.1:8119"
    with pytest.raises(ValueError, match="--grounder-url"):
        InferenceConfig.from_args(Namespace(grounder_url="socket://127.0.0.1:8114"))
