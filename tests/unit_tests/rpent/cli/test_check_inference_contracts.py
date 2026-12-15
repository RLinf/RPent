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

"""Unit tests for ``rpent check-inference`` and unified CLI inference flags."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from rpent.cli import main as cli_main
from rpent.cli.check_inference import main as check_inference_main
from rpent.cli.inference import resolve_cli_inference
from rpent.cli.stateless import apply_stateless_cli_defaults, validate_stateless_args
from rpent.inference import JSON_MEDIA_TYPE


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


def test_check_inference_requires_at_least_one_endpoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = check_inference_main(["--json"])
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "No inference endpoints configured" in out["error"]


def test_check_inference_via_rpent_main_manifest_and_describe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        if method == "GET" and path == "/health":
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok": true}'
        if method == "POST" and path in {"/rpc", "/"}:
            if not headers.get("content-type", "").startswith(JSON_MEDIA_TYPE):
                return 415, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"json only"}'
            req = json.loads(body.decode("utf-8"))
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(
                    {"result": {"role": req["method"].split(".")[0], "ok": True}}
                ).encode("utf-8"),
            )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    with _http_server(_handler) as role_url:

        def _manifest_handler(
            method: str, path: str, headers: dict[str, str], body: bytes
        ) -> tuple[int, dict[str, str], bytes]:
            del headers, body
            if method == "GET" and path == "/v1/ruainfer/manifest":
                payload = {
                    "protocol_version": "1.0",
                    "stack": "lento",
                    "hardware": "b300",
                    "roles": {
                        "planner": {
                            "url": f"{role_url}/v1",
                            "protocol": "openai_http",
                            "model_id": "Qwen3.8-27B",
                        },
                        "grounder": {
                            "url": role_url,
                            "protocol": "role_rpc",
                            "model_id": "Molmo2-8B",
                        },
                    },
                }
                return (
                    200,
                    {"Content-Type": JSON_MEDIA_TYPE},
                    json.dumps(payload).encode("utf-8"),
                )
            return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

        with _http_server(_manifest_handler) as manifest_url:
            monkeypatch.setattr(
                sys,
                "argv",
                ["rpent", "check-inference", "--ruainfer-url", manifest_url, "--json"],
            )
            code = cli_main.main()
            assert code == 0
            out = json.loads(capsys.readouterr().out)
            assert out["ok"] is True
            assert out["manifest"]["stack"] == "lento"
            assert out["roles"]["planner"]["ok"] is True
            assert out["roles"]["grounder"]["describe"]["role"] == "grounder"


def test_cli_resolves_ruainfer_manifest_into_stateless_args() -> None:
    def _manifest_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers, body
        if method == "GET" and path == "/v1/ruainfer/manifest":
            payload = {
                "protocol_version": "1.0",
                "stack": "lento",
                "hardware": "a800",
                "roles": {
                    "planner": {
                        "url": "http://127.0.0.1:18000/v1",
                        "protocol": "openai_http",
                        "model_id": "Qwen3.8-27B",
                    },
                    "observer": {
                        "url": "http://127.0.0.1:18001/v1",
                        "protocol": "openai_http",
                        "model_id": "Qwen3.8-Obs",
                    },
                },
            }
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(payload).encode("utf-8"),
            )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    with _http_server(_manifest_handler) as manifest_url:
        parser = cli_main._build_argparser()
        argv = [
            "--planner",
            "stateless",
            "--stateless-backend",
            "api",
            "--ruainfer-url",
            manifest_url,
        ]
        early, _ = parser.parse_known_args(argv)
        apply_stateless_cli_defaults(parser, early, argv)
        args = parser.parse_args(argv)
        _, ctx = resolve_cli_inference(args, argv=argv)
        try:
            validate_stateless_args(args, argv=argv)
            assert args.base_url == "http://127.0.0.1:18000/v1"
            assert args.model == "openai-chat:Qwen3.8-27B"
            assert args.observer_base_url == "http://127.0.0.1:18001/v1"
            assert args.observer_model == "Qwen3.8-Obs"
            assert args.async_observer is True
        finally:
            ctx.close()


def test_check_inference_describes_dotted_variant_roles(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _sam3_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        if method == "GET" and path == "/health":
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok": true}'
        if method == "POST" and path in {"/rpc", "/"}:
            if not headers.get("content-type", "").startswith(JSON_MEDIA_TYPE):
                return 415, {"Content-Type": JSON_MEDIA_TYPE}, b'{"error":"json only"}'
            req = json.loads(body.decode("utf-8"))
            if req["method"] == "segmenter.describe":
                return (
                    200,
                    {"Content-Type": JSON_MEDIA_TYPE},
                    b'{"result":{"role":"segmenter","variant":"sam3","capabilities":["segment"]}}',
                )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    with _http_server(_sam3_handler) as sam3_url:

        def _manifest_handler(
            method: str, path: str, headers: dict[str, str], body: bytes
        ) -> tuple[int, dict[str, str], bytes]:
            del headers, body
            if method == "GET" and path == "/v1/ruainfer/manifest":
                payload = {
                    "protocol_version": "1.0",
                    "stack": "lento",
                    "hardware": "b300",
                    "roles": {
                        "segmenter.sam3": {
                            "url": sam3_url,
                            "protocol": "role_rpc",
                            "model_id": "sam3",
                        }
                    },
                }
                return (
                    200,
                    {"Content-Type": JSON_MEDIA_TYPE},
                    json.dumps(payload).encode("utf-8"),
                )
            return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

        with _http_server(_manifest_handler) as manifest_url:
            monkeypatch.setattr(
                sys,
                "argv",
                ["rpent", "check-inference", "--ruainfer-url", manifest_url, "--json"],
            )
            assert cli_main.main() == 0
            out = json.loads(capsys.readouterr().out)
            assert out["ok"] is True
            assert out["roles"]["segmenter.sam3"]["describe"]["variant"] == "sam3"


def test_ruainfer_manifest_sets_empty_api_key_without_weakening_remote_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.inference import ModelRole, RoleEndpointConfig
    from rpent.stateless import backends as stateless_backends

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _manifest_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers, body
        if method == "GET" and path == "/v1/ruainfer/manifest":
            payload = {
                "protocol_version": "1.0",
                "stack": "lento",
                "hardware": "b300",
                "roles": {
                    "planner": {
                        "url": "http://10.0.0.5:18000/v1",
                        "protocol": "openai_http",
                        "model_id": "Qwen3.8-27B",
                    }
                },
            }
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(payload).encode("utf-8"),
            )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    parser = cli_main._build_argparser()
    args_remote = parser.parse_args(
        ["--planner", "api", "--planner-url", "https://api.example.com/v1"]
    )
    _, ctx_remote = resolve_cli_inference(args_remote)
    ctx_remote.close()
    assert "OPENAI_API_KEY" not in os.environ

    with _http_server(_manifest_handler) as manifest_url:
        args_manifest = parser.parse_args(
            ["--planner", "api", "--ruainfer-url", manifest_url]
        )
        _, ctx_manifest = resolve_cli_inference(args_manifest)
        ctx_manifest.close()
        assert os.environ.get("OPENAI_API_KEY") == "EMPTY"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Loopback planner endpoint without api_key builds OpenAI model with api_key="EMPTY".
    local_ep = RoleEndpointConfig(
        role=ModelRole.PLANNER,
        url="http://127.0.0.1:18000/v1",
        protocol="openai_http",
        model_id="Qwen3.8-27B",
    )
    local_model = stateless_backends._build_model_from_planner_endpoint(local_ep)
    assert local_model.model_name == "Qwen3.8-27B"

    # Non-local planner endpoint without api_key still delegates to build_api_model (checks OPENAI_API_KEY).
    remote_calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        "rpent.planner.base.build_api_model",
        lambda model_id, base_url=None: (
            remote_calls.append((model_id, base_url)) or "delegated"
        ),
    )
    remote_ep = RoleEndpointConfig(
        role=ModelRole.PLANNER,
        url="https://api.example.com/v1",
        protocol="openai_http",
        model_id="gpt-5",
    )
    assert (
        stateless_backends._build_model_from_planner_endpoint(remote_ep) == "delegated"
    )
    assert remote_calls == [("openai-chat:gpt-5", "https://api.example.com/v1")]
