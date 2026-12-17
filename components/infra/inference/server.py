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

"""Dual-codec HTTP Role-RPC server (JSON and ``vnd.ruainfer.msgpack.v1`` + SHM)."""

from __future__ import annotations

import inspect
import ipaddress
import json
import signal
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from components.infra.inference.transport import (
    ALLOW_SHM_HEADER,
    JSON_MEDIA_TYPE,
    MSGPACK_V1_MEDIA_TYPE,
    ShmArena,
    ShmReaderCache,
    decode_wire_payload,
    encode_wire_payload,
    is_msgpack_available,
    is_shm_available,
    negotiate_accept_content_type,
    normalize_content_type,
)
from rpent.utils.daemon import watch_parent_death
from rpent.utils.logging import get_logger
from rpent.utils.rwlock import RWLock

MAX_BODY_BYTES = 128 * 1024 * 1024
logger = get_logger("components.infra.inference.server")


def _is_loopback_client(client_address: Any) -> bool:
    """Return True when ``client_address`` originates from a loopback interface."""
    if not isinstance(client_address, (tuple, list)) or not client_address:
        return False
    host = str(client_address[0]).strip().strip("[]").split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(
        addr.is_loopback
        or (addr.ipv4_mapped is not None and addr.ipv4_mapped.is_loopback)
    )


def _format_connectable_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned in {"", "0.0.0.0"}:
        return "127.0.0.1"
    if cleaned in {"::", "[::]"}:
        return "[::1]"
    if ":" in cleaned and not cleaned.startswith("["):
        return f"[{cleaned}]"
    return cleaned


class _RoleRpcRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving ``GET /health``, ``POST /rpc``, and ``POST /``."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        del format, args

    def _send_bytes(
        self, status: int, content_type: str, body: bytes, *, close: bool = False
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error(
        self,
        status: int,
        content_type: str,
        *,
        code: str,
        message: str,
        close: bool = False,
    ) -> None:
        body = encode_wire_payload(
            {"error": {"code": code, "message": message}},
            content_type,
            shm_arena=None,
        )
        self._send_bytes(status, content_type, body, close=close)

    def do_GET(self) -> None:
        """Serve ``GET /health`` readiness and capability metadata."""
        path = urllib.parse.urlsplit(self.path).path
        srv: _TcpRoleRpcServer = self.server  # type: ignore[assignment]
        if path == "/health":
            body = json.dumps(srv.owner.health_payload()).encode("utf-8")
            self._send_bytes(200, JSON_MEDIA_TYPE, body)
            return
        self._send_error(
            404,
            JSON_MEDIA_TYPE,
            code="not_found",
            message=f"unknown path {path!r}",
        )

    def do_POST(self) -> None:
        """Dispatch ``POST /rpc`` or ``POST /`` Role-RPC invocations."""
        path = urllib.parse.urlsplit(self.path).path
        srv: _TcpRoleRpcServer = self.server  # type: ignore[assignment]
        if path not in {"/rpc", "/"}:
            self._send_error(
                404,
                JSON_MEDIA_TYPE,
                code="not_found",
                message=f"unknown RPC path {path!r}",
                close=True,
            )
            return

        if self.headers.get("Transfer-Encoding"):
            self._send_error(
                411,
                JSON_MEDIA_TYPE,
                code="length_required",
                message="Transfer-Encoding is not supported; send Content-Length",
                close=True,
            )
            return

        try:
            req_ctype = normalize_content_type(self.headers.get("Content-Type"))
            if req_ctype == MSGPACK_V1_MEDIA_TYPE and not is_msgpack_available():
                raise ValueError("msgpack codec is unavailable")
        except ValueError as exc:
            self._send_error(
                415,
                JSON_MEDIA_TYPE,
                code="unsupported_media_type",
                message=str(exc),
                close=True,
            )
            return

        resp_ctype = negotiate_accept_content_type(
            self.headers.get("Accept"), default=req_ctype
        )

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error(
                400,
                resp_ctype,
                code="bad_request",
                message="invalid Content-Length header",
                close=True,
            )
            return
        if content_length < 0 or content_length > MAX_BODY_BYTES:
            self._send_error(
                413,
                resp_ctype,
                code="payload_too_large",
                message=f"request exceeds max size {MAX_BODY_BYTES}",
                close=True,
            )
            return

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            request = decode_wire_payload(
                raw_body, req_ctype, shm_reader=srv.owner._shm_reader
            )
        except Exception as exc:
            self._send_error(400, resp_ctype, code="decode_error", message=str(exc))
            return

        if not isinstance(request, Mapping) or not isinstance(
            request.get("method"), str
        ):
            self._send_error(
                400,
                resp_ctype,
                code="invalid_request",
                message="RPC payload must be a mapping containing string 'method'",
            )
            return

        method = request["method"]
        args = request.get("args", ())
        kwargs = request.get("kwargs", {})
        if not isinstance(args, (list, tuple)) or not isinstance(kwargs, Mapping):
            self._send_error(
                400,
                resp_ctype,
                code="invalid_request",
                message="'args' must be a list and 'kwargs' must be a mapping",
            )
            return

        handler = srv.owner._handlers.get(method)
        if handler is None:
            self._send_error(
                404,
                resp_ctype,
                code="method_not_found",
                message=f"unknown RPC method {method!r}",
            )
            return

        try:
            sig = inspect.signature(handler)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            try:
                sig.bind(*args, **kwargs)
            except TypeError as exc:
                self._send_error(
                    400, resp_ctype, code="invalid_arguments", message=str(exc)
                )
                return

        try:
            result = srv.owner._invoke(method, handler, args, kwargs)
        except ValueError as exc:
            self._send_error(
                400, resp_ctype, code="invalid_arguments", message=str(exc)
            )
            return
        except Exception as exc:
            self._send_error(
                500,
                resp_ctype,
                code="internal_error",
                message=f"{type(exc).__name__}: {exc}",
            )
            return

        peer_is_loopback = _is_loopback_client(self.client_address)
        client_allows_shm = self.headers.get(ALLOW_SHM_HEADER, "").strip() == "1"
        use_shm = (
            resp_ctype == MSGPACK_V1_MEDIA_TYPE
            and peer_is_loopback
            and client_allows_shm
        )
        try:
            encoded = encode_wire_payload(
                {"result": result},
                resp_ctype,
                shm_arena=srv.owner._shm_arena if use_shm else None,
            )
        except Exception as exc:
            self._send_error(500, resp_ctype, code="encode_error", message=str(exc))
            return
        self._send_bytes(200, resp_ctype, encoded)


class _TcpRoleRpcServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, addr: tuple[str, int], owner: RoleRpcServer) -> None:
        self.owner = owner
        super().__init__(addr, _RoleRpcRequestHandler)


class RoleRpcServer:
    """HTTP Role-RPC server supporting JSON and ``vnd.ruainfer.msgpack.v1`` + SHM."""

    def __init__(
        self,
        role: str = "custom",
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        enable_shm_responses: bool = False,
        health_callback: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.role = role
        self.host = host
        self.port = int(port)
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._readonly_methods: set[str] = set()
        self._rwlock = RWLock()
        self._health_callback = health_callback
        self._shm_reader = ShmReaderCache()
        self._shm_arena = (
            ShmArena()
            if enable_shm_responses and is_msgpack_available() and is_shm_available()
            else None
        )
        self._httpd: _TcpRoleRpcServer | None = None
        self._thread: threading.Thread | None = None
        self._shutdown_event = threading.Event()

    def register(
        self,
        method: str,
        handler: Callable[..., Any],
        *,
        readonly: bool = False,
    ) -> None:
        """Register an RPC method handler."""
        self._handlers[method] = handler
        if readonly:
            self._readonly_methods.add(method)
        else:
            self._readonly_methods.discard(method)

    def _invoke(
        self,
        method: str,
        handler: Callable[..., Any],
        args: Any,
        kwargs: Mapping[str, Any],
    ) -> Any:
        if method in self._readonly_methods:
            with self._rwlock.read():
                return handler(*args, **kwargs)
        with self._rwlock.write():
            return handler(*args, **kwargs)

    def health_payload(self) -> dict[str, Any]:
        """Build the ``GET /health`` JSON payload."""
        codecs = [JSON_MEDIA_TYPE]
        if is_msgpack_available():
            codecs.append(MSGPACK_V1_MEDIA_TYPE)
        payload: dict[str, Any] = {
            "ok": True,
            "role": self.role,
            "methods": sorted(self._handlers),
            "codecs": codecs,
        }
        if self._health_callback is not None:
            payload.update(self._health_callback())
        return payload

    @property
    def url(self) -> str:
        """Return the connectable HTTP base URL for this server."""
        if self._httpd is not None:
            bound_host, bound_port = self._httpd.server_address[:2]
            return f"http://{_format_connectable_host(str(bound_host))}:{bound_port}"
        return f"http://{_format_connectable_host(self.host)}:{self.port}"

    def start(self) -> RoleRpcServer:
        """Start serving Role-RPC requests in a background daemon thread."""
        if self._httpd is not None:
            return self
        self._shutdown_event.clear()
        self._httpd = _TcpRoleRpcServer((self.host, self.port), self)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name=f"rpent-role-rpc-{self.role}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Shut down the HTTP server and release SHM resources."""
        self._shutdown_event.set()
        httpd, self._httpd = self._httpd, None
        thread, self._thread = self._thread, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._shm_reader.close()
        if self._shm_arena is not None:
            self._shm_arena.close()

    def serve(self, *, parent_watch: bool = False) -> None:
        """Start serving and block until interrupted or parent exits."""
        self.start()
        logger.info("Role RPC server listening on %s", self.url)
        watcher = watch_parent_death(self._shutdown_event.set) if parent_watch else None
        prev_sigint = None
        prev_sigterm = None
        on_main = threading.current_thread() is threading.main_thread()
        if on_main:

            def _handle_stop(*_: Any) -> None:
                self._shutdown_event.set()

            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_stop)
            signal.signal(signal.SIGTERM, _handle_stop)
        try:
            self._shutdown_event.wait()
        finally:
            if on_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
            if watcher is not None:
                watcher.close()
            self.stop()

    def __enter__(self) -> RoleRpcServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


__all__ = ["RoleRpcServer"]
