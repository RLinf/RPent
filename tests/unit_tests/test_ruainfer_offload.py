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

"""Unit tests for RPent <-> RUAInfer offload integration and standalone fallback."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from components.infra.inference import (
    InferenceConfig,
    ModelRole,
    PerceiveFrame,
    RoleEndpointConfig,
    build_inference_context,
)
from rpent.stateless.async_observer import (
    ActObservationEvent,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
)
from rpent.stateless.contracts import TurnImage
from rpent.stateless.observer_prompts import encode_observer_image_parts


def test_encode_observer_image_parts_frame_ref_vs_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When use_frame_refs=True, frame_ref bypasses client PIL/JPEG encoding."""
    import rpent.stateless.observer_prompts as op

    def _forbid_encode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_encode_observer_image must not run for frame_ref frames")

    monkeypatch.setattr(op, "_encode_observer_image", _forbid_encode)

    img_with_ref = TurnImage(
        label="Current camera: primary",
        png_bytes=b"not_decoded_client_side",
        meta={"camera": "primary", "frame_ref": "abc123"},
    )
    parts = encode_observer_image_parts(
        "BEFORE",
        [img_with_ref],
        max_side=512,
        image_format="jpeg",
        jpeg_quality=80,
        use_frame_refs=True,
    )
    assert len(parts) == 2
    assert parts[1]["image_url"]["url"] == (
        "ruainfer://frame/abc123?max_side=512&format=jpeg&quality=80"
    )


def test_inference_context_offload_capabilities_and_standalone_fallback() -> None:
    """Verify RUAInfer control-plane endpoints work and degrade gracefully on 404."""
    requests_log: list[tuple[str, str]] = []
    evict_payloads: list[dict[str, Any]] = []

    class _MockManifestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            requests_log.append(("GET", path))
            if path == "/v1/ruainfer/manifest":
                self._send(
                    200,
                    {
                        "protocol_version": "1.0",
                        "stack": "lento",
                        "hardware": "cpu",
                        "roles": {
                            "planner": {
                                "url": f"http://127.0.0.1:{self.server.server_port}/v1",
                                "protocol": "openai_http",
                            },
                            "grounder": {
                                "url": f"http://127.0.0.1:{self.server.server_port}",
                                "protocol": "role_rpc",
                            },
                        },
                        "extra": {
                            "capabilities": [
                                "media_ingress",
                                "observation_store",
                                "session_control",
                                "request_abort",
                                "stale_drop",
                            ],
                            "control_plane": {
                                "observations_path": "/v1/ruainfer/observations",
                                "sessions_path": "/v1/ruainfer/sessions",
                            },
                        },
                    },
                )
                return
            if path == "/v1/ruainfer/observations/ep1/window":
                self._send(200, {"session_id": "ep1", "window": [{"seq": 1}]})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length)
            requests_log.append(("POST", path))
            if path == "/v1/ruainfer/observations":
                self._send(
                    200,
                    {
                        "session_id": "ep1",
                        "observation_id": "obs_1",
                        "seq": 1,
                        "frames": [{"camera": "front", "frame_ref": "fref_1"}],
                    },
                )
                return
            if path == "/v1/ruainfer/sessions/ep1/abort":
                self._send(200, {"ok": True, "aborted_count": 1})
                return
            if path == "/v1/ruainfer/sessions/ep1/evict":
                raw_body = json.loads(raw_bytes.decode("utf-8"))
                evict_payloads.append(raw_body)
                self._send(200, {"ok": True, "observation_evicted": 1})
                return
            self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockManifestHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{srv.server_port}"

    try:
        ctx = build_inference_context(
            InferenceConfig(ruainfer_url=base_url, prefer_msgpack=False)
        )
        assert ctx.supports_observation_store is True
        assert ctx.supports_media_ingress is True
        assert ctx.supports_session_control is True

        put_res = ctx.put_observation(
            "ep1", frames={"front": np.zeros((4, 4, 3), dtype=np.uint8)}, seq=1
        )
        assert put_res is not None
        assert put_res["frames"][0]["frame_ref"] == "fref_1"

        win = ctx.get_observation_window("ep1", length=4)
        assert win == [{"seq": 1}]

        abort_res = ctx.abort_session("ep1", role="planner")
        assert abort_res is not None and abort_res["aborted_count"] == 1

        assert ctx.evict_planner(episode_id="ep1", turn=1, session_id="ep1") is True
        assert evict_payloads[-1]["mode"] == "whole_round"
        assert evict_payloads[-1]["keep_latest"] > 0
        assert (
            ctx.evict_planner(
                episode_id="ep1", session_id="ep1", mode="episode", keep_latest=0
            )
            is True
        )
        assert evict_payloads[-1]["mode"] == "episode"
        assert evict_payloads[-1]["keep_latest"] == 0
        ctx.close()

        # Standalone non-RUAInfer server without capabilities returns False/None cleanly
        standalone = build_inference_context(
            InferenceConfig(
                planner=RoleEndpointConfig(role=ModelRole.PLANNER, url=f"{base_url}/v1")
            )
        )
        assert standalone.supports_observation_store is False
        assert standalone.supports_session_control is False
        assert standalone.put_observation("ep1", frames={"front": b"abc"}) is None
        assert standalone.abort_session("ep1") is None
        assert standalone.evict_planner(episode_id="ep1", turn=1) is False
        standalone.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_perceive_frame_allows_frame_ref_and_observer_handles_409_stale() -> None:
    """PerceiveFrame accepts frame_ref and AsyncEnvironmentObserver maps 409 to stale."""
    pf = PerceiveFrame(camera="front", frame_ref="fref_abc")
    assert pf.frame_ref == "fref_abc"

    cfg = AsyncObserverConfig(base_url="http://127.0.0.1:1/v1", model="test-obs")

    def _raise_409(event: ActObservationEvent) -> str:
        del event
        exc = RuntimeError("stale_dropped")
        setattr(exc, "status_code", 409)
        raise exc

    obs = AsyncEnvironmentObserver(cfg, infer_fn=_raise_409)
    try:
        ev = ActObservationEvent(
            request_id="req1",
            mode="mid_act",
            cell_index=1,
            act_index=1,
            tool_name="move_ee",
            arguments={},
            receipt={},
            images=[],
            reference_images=[],
            task_description="test",
            cell_code="move_ee()",
        )
        verdict = obs._infer_verdict(ev, "obs_1")
        assert verdict.status == "stale"
        assert obs.stats()["stale"] == 1
        assert obs.stats()["errors"] == 0
    finally:
        obs.close()


def test_build_planner_forwards_inference_context_and_session_header(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """build_planner propagates inference_context and ApiStatelessBackend injects session header only when supported."""
    from pydantic_ai.models.test import TestModel

    class _NoopSink:
        def emit(self, event: Any) -> None:
            del event

    from components.infra.inference.config import InferenceConfig, RoleEndpointConfig
    from components.infra.inference.contracts import ModelRole
    from components.infra.inference.discovery import InferenceContext
    from rpent.planner.base import build_planner
    from rpent.stateless.backends import ApiStatelessBackend

    class _DummyCtx(InferenceContext):
        @property
        def supports_session_control(self) -> bool:
            return True

    cfg = InferenceConfig(
        planner=RoleEndpointConfig(
            role=ModelRole.PLANNER, url="http://127.0.0.1:9999/v1", model_id="m"
        ),
        observer=RoleEndpointConfig(
            role=ModelRole.OBSERVER, url="http://127.0.0.1:9998/v1", model_id="obs"
        ),
    )
    eps = {ModelRole.PLANNER: cfg.planner, ModelRole.OBSERVER: cfg.observer}
    ctx = _DummyCtx(config=cfg, manifest=None, endpoints=eps)
    monkeypatch.setattr(
        "rpent.planner.base.build_api_model", lambda *a, **k: TestModel()
    )

    planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="t",
        robot_name="libero",
        model="openai-chat:m",
        base_url="http://127.0.0.1:9999/v1",
        dashboard_events=_NoopSink(),
        stateless_backend="api",
        async_observer=True,
        observer_model="obs",
        observer_base_url="http://127.0.0.1:9998/v1",
        inference_context=ctx,
    )
    assert planner.inference_context is ctx
    assert planner.backend._inference_context is ctx
    assert planner.async_observer is not None
    assert planner.async_observer._inference_context is ctx

    captured: list[dict[str, Any]] = []

    async def _fake_request(
        self_model: Any,
        messages: Any,
        model_settings: Any,
        model_request_parameters: Any,
    ) -> Any:
        del self_model, messages, model_request_parameters
        captured.append(dict(model_settings or {}))
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(TestModel, "request", _fake_request)

    be_supported = ApiStatelessBackend(
        model=TestModel(), output_dir=tmp_path / "b1", inference_context=ctx
    )
    try:
        be_supported.set_session_id("ep_test_1")
        res1 = be_supported.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="sys",
            user_text="hello",
            images=(),
            timeout_s=5.0,
        )
        assert res1.status == "error"
        assert (
            captured[-1].get("extra_headers", {}).get("X-RUAInfer-Session-Id")
            == "ep_test_1"
        )
    finally:
        be_supported.close()

    standalone_ctx = InferenceContext(config=cfg, manifest=None, endpoints=eps)
    be_plain = ApiStatelessBackend(
        model=TestModel(), output_dir=tmp_path / "b2", inference_context=standalone_ctx
    )
    try:
        be_plain.set_session_id("ep_test_2")
        res2 = be_plain.submit_turn(
            turn=1,
            next_cell_index=1,
            system_prompt="sys",
            user_text="hello",
            images=(),
            timeout_s=5.0,
        )
        assert res2.status == "error"
        assert "X-RUAInfer-Session-Id" not in (captured[-1].get("extra_headers") or {})
    finally:
        be_plain.close()
