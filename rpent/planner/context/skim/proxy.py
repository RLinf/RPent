# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Episode-owned Responses transport for native Codex account requests."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import socket
import threading
import time
import zlib
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from rpent.evaluation.result import write_json_atomic
from rpent.planner.context.strategy import BaseCompactionStrategy
from rpent.utils.logging import get_logger

from .capture import ForwardedRequests
from .websocket import NativeHistory

ACCOUNT_ENDPOINT = "https://chatgpt.com/backend-api/codex"
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def _headers(headers: httpx.Headers) -> httpx.Headers:
    excluded = _HOP_HEADERS | {
        part.strip().lower() for part in headers.get("connection", "").split(",")
    }
    return httpx.Headers(
        (key, value)
        for key, value in headers.multi_items()
        if key.lower() not in excluded
    )


def _decode(body: bytes, encoding: str) -> bytes:
    if encoding == "gzip":
        return gzip.decompress(body)
    if encoding == "deflate":
        return zlib.decompress(body)
    if encoding == "zstd":
        import zstandard

        try:
            with zstandard.ZstdDecompressor().stream_reader(body) as reader:
                return reader.read()
        except zstandard.ZstdError as exc:
            raise ValueError("Invalid zstd request") from exc
    if encoding not in ("", "identity"):
        raise ValueError(f"Unsupported Skim request encoding: {encoding}")
    return body


def _encode(body: bytes, encoding: str) -> bytes:
    if encoding == "gzip":
        return gzip.compress(body)
    if encoding == "deflate":
        return zlib.compress(body)
    if encoding == "zstd":
        import zstandard

        return zstandard.ZstdCompressor().compress(body)
    return body


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The planner runtime owns process signals and cancellation.
        yield


class SkimProxy:
    """Forward account authentication and stream events over HTTP or WebSocket."""

    def __init__(
        self,
        strategy: BaseCompactionStrategy[dict[str, Any]],
        *,
        upstream: str = ACCOUNT_ENDPOINT,
        stats_path: Path | None = None,
        capture: ForwardedRequests | None = None,
    ) -> None:
        self.strategy = strategy
        self.upstream = upstream.rstrip("/")
        self.stats_path, self.capture = stats_path, capture
        self.stats = []
        self.warmup_s = 0.0
        self._worker_lock = threading.Lock()

    def _work(self, function, *args):
        # Cancellation of to_thread does not stop its worker. Serialize through
        # completion so reconnects cannot load or mutate the encoder concurrently.
        with self._worker_lock:
            return function(*args)

    def _save_stats(self) -> None:
        if self.stats_path is not None:
            try:
                write_json_atomic(self.stats_path, {"requests": self.stats})
            except OSError:
                get_logger("skim").warning(
                    "Cannot write Skim statistics", exc_info=True
                )

    def _select(self, original, source):
        started_at = time.time()
        started = time.perf_counter()
        selected = self.strategy.compact_request(source)
        if selected is None:
            selected = source
        elapsed = time.perf_counter() - started
        if self.capture is not None:
            try:
                self.capture.save(original, selected)
            except OSError:
                get_logger("skim").warning("Cannot record Skim input", exc_info=True)
        row = {
            **({"warmup_s": self.warmup_s} if not self.stats else {}),
            "selection_s": elapsed,
            "timing": {"started_at": started_at},
            "selection": getattr(self.strategy, "last_stats", {}),
        }
        return selected, row

    def _rewrite(self, body: bytes, encoding: str) -> tuple[bytes, dict]:
        decoded = _decode(body, encoding)
        original = json.loads(decoded)
        if not isinstance(original, dict):
            raise ValueError("Responses request must be a JSON object")
        rewritten, row = self._select(original, original)
        serialized = (
            json.dumps(rewritten, ensure_ascii=False, separators=(",", ":")).encode()
            if rewritten is not original
            else decoded
        )
        row.update(
            transport="http", input_bytes=len(decoded), output_bytes=len(serialized)
        )
        return (
            _encode(serialized, encoding) if rewritten is not original else body
        ), row

    async def _feedback(self, response, row, started):
        """Pass through decoded HTTP chunks and keep only bounded usage evidence."""
        pending = bytearray()
        limit = 2 * 1024 * 1024

        def observe(line):
            try:
                event = json.loads(line.removeprefix(b"data:"))
            except (ValueError, UnicodeError, RecursionError):
                return
            if not isinstance(event, dict):
                return
            payload = event.get("response", event)
            if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                row.update(usage=payload["usage"], response_id=payload.get("id"))
            if event.get("type") in {"response.failed", "response.incomplete", "error"}:
                row["terminal_event"] = event["type"]

        async def save():
            row.setdefault("timing", {}).update(
                status=response.status_code,
                latency_s=time.perf_counter() - started,
                transport_error=bool(row.get("terminal_event")),
            )
            await asyncio.to_thread(self._work, self._save_stats)

        saved = False
        document = (
            response.headers.get("content-type", "").split(";")[0].strip().lower()
            == "application/json"
        )
        async for chunk in response.aiter_bytes():
            for i, part in enumerate([chunk] if document else chunk.split(b"\n")):
                if i:
                    if len(pending) <= limit:
                        observe(bytes(pending))
                    pending.clear()
                if len(pending) <= limit:
                    pending.extend(part[: limit + 1 - len(pending)])
            # Codex can stop reading immediately after the final SSE event.
            if not saved and ("usage" in row or "terminal_event" in row):
                await save()
                saved = True
            yield chunk
        if not saved:
            if pending and len(pending) <= limit:
                observe(bytes(pending))
            await save()

    def _websocket_request(self, frame, history):
        raw = history.expand(frame)
        selected, row = self._select(frame, raw.data)
        wire = dict(selected)
        wire.pop("stream", None)
        wire.pop("stream_options", None)
        if "previous_response_id" in wire:
            raise ValueError("Expected self-contained Skim input")
        body = json.dumps(wire, ensure_ascii=False, separators=(",", ":"))
        row.update(
            transport="websocket",
            native_ref=bool(frame.get("previous_response_id")),
            wire_ref=False,
            input_items=len(raw.data["input"]),
            wire_items=len(wire["input"]),
            sent_bytes=len(body.encode()),
        )
        history.begin(raw)
        return body, row

    async def _websocket(self, downstream: WebSocket, lock: asyncio.Lock) -> None:
        headers = {
            key: value
            for key, value in _headers(httpx.Headers(downstream.headers)).items()
            if not key.lower().startswith("sec-websocket-")
        }
        target = (
            self.upstream.replace("https://", "wss://", 1).replace(
                "http://", "ws://", 1
            )
            + "/responses"
        )
        if downstream.url.query:
            target += "?" + downstream.url.query
        history = NativeHistory()
        row = None
        sent_at = None
        preparing = False
        cancelled = False
        incoming = asyncio.Queue(maxsize=1)

        async def receive(upstream):
            nonlocal cancelled
            while True:
                message = await downstream.receive_text()
                request = json.loads(message)
                if not isinstance(request, dict):
                    raise ValueError("Expected a WebSocket request object")
                if request.get("type") == "response.cancel":
                    if preparing or not incoming.empty():
                        cancelled = True
                        return
                    await upstream.send(message)
                else:
                    incoming.put_nowait(request)

        async def requests(upstream):
            nonlocal row, sent_at, preparing
            while True:
                request = await incoming.get()
                if cancelled:
                    return
                try:
                    preparing = True
                    async with lock:
                        body, prepared = await asyncio.to_thread(
                            self._work, self._websocket_request, request, history
                        )
                except (ValueError, OSError) as exc:
                    await downstream.send_json(
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "code": "skim_request_error",
                                "message": str(exc),
                            },
                        }
                    )
                    continue
                finally:
                    preparing = False
                if cancelled:
                    return
                row = prepared
                self.stats.append(row)
                sent_at = time.perf_counter()
                await upstream.send(body)
                prepared["sent"] = True

        async def responses(upstream):
            nonlocal row
            async for message in upstream:
                event = json.loads(message)
                if row is not None and sent_at is not None:
                    elapsed = time.perf_counter() - sent_at
                    row.setdefault("first_event_s", elapsed)
                    if event.get("type") == "response.output_text.delta":
                        row.setdefault("first_text_s", elapsed)
                completed = history.observe(event)
                if completed and row is not None:
                    row["upstream_s"] = time.perf_counter() - sent_at
                    row["terminal_event"] = event.get("type")
                    response = event.get("response") or {}
                    row["usage"] = response.get("usage", {})
                    row["response_id"] = response.get("id")
                    async with lock:
                        await asyncio.to_thread(self._work, self._save_stats)
                    row = None
                if isinstance(message, bytes):
                    await downstream.send_bytes(message)
                else:
                    await downstream.send_text(message)

        try:
            async with connect(
                target,
                additional_headers=headers,
                # websockets discovers proxy settings for TLS and can connect directly.
                proxy=True if target.startswith("wss://") else None,
                compression=None,
                open_timeout=80,
                ping_timeout=600,
                close_timeout=2,
                max_size=None,
            ) as upstream:
                await downstream.accept(
                    headers=[
                        (key.encode(), value.encode())
                        for key, value in _headers(
                            httpx.Headers(list(upstream.response.headers.raw_items()))
                        ).multi_items()
                        if not key.lower().startswith("sec-websocket-")
                    ]
                )
                tasks = [
                    asyncio.create_task(receive(upstream)),
                    asyncio.create_task(requests(upstream)),
                    asyncio.create_task(responses(upstream)),
                ]
                try:
                    done, _ = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        await task
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except WebSocketDisconnect:
            pass
        except ConnectionClosed:
            await downstream.close(code=1011, reason="Skim upstream connection closed")
        except InvalidStatus as exc:
            response = Response(
                bytes(exc.response.body), status_code=exc.response.status_code
            )
            response.raw_headers.extend(
                _headers(httpx.Headers(list(exc.response.headers.raw_items()))).raw
            )
            await downstream.send_denial_response(response)
        except (ValueError, asyncio.QueueFull):
            await downstream.close(
                code=1008, reason="Expected sequential Responses requests"
            )
        except (WebSocketException, OSError, TimeoutError) as exc:
            if downstream.application_state == WebSocketState.CONNECTING:
                await downstream.send_denial_response(
                    Response(status_code=504 if isinstance(exc, TimeoutError) else 502)
                )
            else:
                await downstream.close(
                    code=1011, reason="Skim upstream connection failed"
                )
        finally:
            if (
                downstream.client_state == WebSocketState.CONNECTED
                and downstream.application_state == WebSocketState.CONNECTED
            ):
                await downstream.close()

    @contextlib.asynccontextmanager
    async def serve(self, *, port: int = 0) -> AsyncIterator[str]:
        """Bind an ephemeral loopback socket and close all owned resources on exit."""
        lock = asyncio.Lock()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300, connect=30), follow_redirects=False
        ) as client:

            async def forward(request: Request):
                row = None
                body = await request.body()
                headers = _headers(httpx.Headers(request.headers))
                if request.method == "POST" and request.url.path in {
                    "/responses",
                    "/responses/compact",
                }:
                    encoding = (
                        request.headers.get("content-encoding", "").strip().lower()
                    )
                    try:
                        async with lock:
                            body, prepared = await asyncio.to_thread(
                                self._work, self._rewrite, body, encoding
                            )
                            if await request.is_disconnected():
                                return Response(status_code=499)
                            self.stats.append(prepared)
                            await asyncio.to_thread(self._work, self._save_stats)
                            if getattr(
                                getattr(self.strategy, "config", None),
                                "policy_checkpoint",
                                None,
                            ):
                                row = prepared
                    except (ValueError, OSError, EOFError, zlib.error) as exc:
                        return JSONResponse(
                            {
                                "error": {
                                    "message": str(exc),
                                    "type": "skim_request_error",
                                }
                            },
                            status_code=422,
                        )
                target = self.upstream + request.url.path
                if request.url.query:
                    target += "?" + request.url.query
                started = time.perf_counter()
                try:
                    upstream = await client.send(
                        client.build_request(
                            request.method, target, content=body, headers=headers
                        ),
                        stream=True,
                    )
                except httpx.HTTPError:
                    return JSONResponse(
                        {
                            "error": {
                                "message": "Skim upstream connection failed",
                                "type": "upstream_error",
                            }
                        },
                        status_code=502,
                    )
                response_headers = _headers(upstream.headers)
                stream = upstream.aiter_raw()
                if row is not None:
                    response_headers.pop("content-encoding", None)
                    stream = self._feedback(upstream, row, started)
                response = StreamingResponse(
                    stream,
                    status_code=upstream.status_code,
                    background=BackgroundTask(upstream.aclose),
                )
                response.raw_headers = response_headers.raw
                return response

            async def ready_response(request: Request):
                return JSONResponse({"ready": True})

            app = Starlette(
                routes=[
                    Route("/_skim/ready", ready_response),
                    WebSocketRoute("/responses", lambda ws: self._websocket(ws, lock)),
                    Route("/{path:path}", forward, methods=["GET", "POST"]),
                ]
            )
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", port))
                sock.listen()
                server = _Server(
                    uvicorn.Config(
                        app,
                        access_log=False,
                        log_level="warning",
                        lifespan="off",
                        ws_ping_timeout=600,
                        timeout_graceful_shutdown=2,
                        ws_max_size=None,
                    )
                )
                task = asyncio.create_task(server.serve(sockets=[sock]))

                async def ready() -> None:
                    while not server.started:
                        if task.done():
                            await task
                            raise RuntimeError("Skim proxy stopped before startup")
                        await asyncio.sleep(0.01)

                try:
                    await asyncio.wait_for(ready(), timeout=5)
                    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
                finally:
                    server.should_exit = True
                    try:
                        await asyncio.wait_for(task, timeout=5)
                    except asyncio.TimeoutError:
                        server.force_exit = True
                        raise RuntimeError(
                            "Skim proxy did not shut down within 5 seconds"
                        ) from None
