# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Loopback HTTP forwarding and trace handling."""

from __future__ import annotations

import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from rpent.planner.context.skim.proxy import SkimProxy

from .skim_support import _history
from .skim_support import session as session


@pytest.mark.parametrize(
    "encoding, route",
    [
        ("identity", "/responses"),
        ("gzip", "/responses"),
        ("zstd", "/responses"),
        ("gzip", "/responses/compact"),
    ],
)
def test_proxy_compression_streaming_auth_and_cleanup(session, encoding, route):
    import zstandard

    received = []
    release = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            received.append((dict(self.headers), body, self.path))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Set-Cookie", "a=1; Path=/")
            self.send_header("Set-Cookie", "b=2; Path=/")
            self.end_headers()
            self.wfile.write(b"data: first\n\n")
            self.wfile.flush()
            release.wait(5)
            self.wfile.write(b"data: last\n\n")

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    request = _history()
    raw = json.dumps(request).encode()

    def identity(data):
        return data

    encode, decode = {
        "identity": (identity, identity),
        "gzip": (gzip.compress, gzip.decompress),
        "zstd": (
            zstandard.ZstdCompressor().compress,
            zstandard.ZstdDecompressor().decompress,
        ),
    }[encoding]
    body = encode(raw)

    async def exercise():
        proxy = SkimProxy(session, upstream=f"http://127.0.0.1:{upstream.server_port}")
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            async with proxy.serve() as url:
                async with client.stream(
                    "POST",
                    url + route,
                    content=body,
                    headers={
                        "Content-Encoding": encoding,
                        "Content-Type": "application/json",
                        "Authorization": "Bearer dummy",
                        "ChatGPT-Account-ID": "test-account",
                    },
                ) as response:
                    assert response.status_code == 200
                    assert dict(response.cookies) == {"a": "1", "b": "2"}
                    lines = response.aiter_lines()
                    assert await anext(lines) == "data: first"
                    assert (
                        not release.is_set()
                    )  # forwarding did not wait for upstream EOF
                    release.set()
                    assert "data: last" in [line async for line in lines]
            with pytest.raises(httpx.ConnectError):
                await client.post(url + "/responses", json={})

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        upstream.shutdown()
        upstream.server_close()
        thread.join()
    headers, forwarded, path = received[0]
    headers = {key.lower(): value for key, value in headers.items()}
    assert headers["authorization"] == "Bearer dummy"
    assert headers["chatgpt-account-id"] == "test-account"
    assert headers["content-encoding"] == encoding
    assert path == route
    decoded = decode(forwarded)
    assert json.loads(decoded) == session.compact_request(request)
    assert len(decoded) < len(raw)


def test_http_trace_io_failure_does_not_block_selection(session, tmp_path, monkeypatch):
    from rpent.planner.context.skim.capture import ForwardedRequests

    capture = ForwardedRequests(tmp_path)

    def fail(*args):
        raise OSError("storage unavailable")

    monkeypatch.setattr(capture, "save", fail)
    proxy = SkimProxy(session, capture=capture)
    request = _history()
    assert json.loads(
        proxy._rewrite(json.dumps(request).encode(), "")[0]
    ) == session.compact_request(request)


def test_unchanged_request_is_forwarded_without_selection_stats():
    from rpent.planner.context import BaseCompactionStrategy

    class NoChange(BaseCompactionStrategy[dict]):
        def compact_request(self, request, **kwargs):
            return None

    request = _history()
    forwarded, stats = SkimProxy(NoChange())._select(request, request)
    assert forwarded is request
    assert stats["selection"] == {}


def test_http_feedback_reads_multiline_json(session):
    proxy = SkimProxy(session)
    row = {}
    body = json.dumps({"usage": {"input_tokens": 42}, "id": "cmp_1"}, indent=2).encode()

    async def exercise():
        response = httpx.Response(
            200, content=body, headers={"content-type": "application/json"}
        )
        chunks = [b async for b in proxy._feedback(response, row, 0)]
        assert b"".join(chunks) == body

    asyncio.run(exercise())
    assert row["response_id"] == "cmp_1"
    assert row["usage"]["input_tokens"] == 42
