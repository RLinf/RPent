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

"""2-tier HTTP RPC transport (Tier 1 msgpack, Tier 2 JSON)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from rpent.utils.logging import get_logger
from rpent.utils.rpc import codec
from rpent.utils.rpc.rpc_client import RpcClient, RpcError, check_response
from rpent.utils.rpc.rpc_facade import make_error_response

try:
    import httpx as _httpx
except ImportError:  # pragma: no cover - optional in core-only envs
    _httpx = None

DEFAULT_TIMEOUT_S = 30.0
_DIRECT_HOSTS = frozenset({"127.0.0.1", "localhost"})
_DRAIN_CHUNK_BYTES = 65536
_MAX_DRAIN_BYTES = 16 * 1024 * 1024
logger = get_logger("http_rpc")
_NumpyEncoder = codec.NumpyJsonEncoder
_from_json = codec.restore_wire_value


def _is_direct_url(url: str) -> bool:
    return (urllib.parse.urlparse(url).hostname or "").strip().lower() in _DIRECT_HOSTS


def _media_type(header_value: str | None) -> str:
    return header_value.split(";", 1)[0].strip().lower() if header_value else ""


def _is_legacy_json_decode_error(response: dict[str, Any]) -> bool:
    text = f"{response.get('error', '')}\n{response.get('traceback', '')}"
    return (
        "UnicodeDecodeError" in text
        or "JSONDecodeError" in text
        or "codec can't decode" in text
    )


class HttpRpcClient(RpcClient):
    """2-tier HTTP RPC client talking to ``POST /call``."""

    def __init__(
        self,
        base_url: str,
        *,
        enable_sessions: bool = False,
        prefer_msgpack: bool = True,
    ) -> None:
        """Initialize a 2-tier HTTP/HTTPS RPC client targeting *base_url*."""
        super().__init__(enable_sessions=enable_sessions)
        self._base_url = base_url.strip().rstrip("/")
        self._call_target = f"{self._base_url}/call"
        self._same_host = _is_direct_url(self._base_url)
        self._lock = threading.Lock()
        self._http_close_cond = threading.Condition(threading.Lock())
        self._http_closing = False
        self._http_closed = False
        self._http_closing_thread_id: int | None = None
        self._use_msgpack = bool(prefer_msgpack)
        self._msgpack_confirmed = False
        self._httpx_client: Any = None
        self._transport_closed = False

    def _send_once(
        self, body: bytes, headers: dict[str, str], *, method: str, timeout_s: float
    ) -> tuple[int, str, bytes]:
        with self._lock:
            if self._transport_closed:
                raise RpcError(method, "HTTP RPC client is closed")
            if _httpx is not None and self._httpx_client is None:
                self._httpx_client = _httpx.Client(
                    trust_env=not self._same_host, timeout=DEFAULT_TIMEOUT_S
                )
            client = self._httpx_client
        if client is not None:
            try:
                resp = client.post(
                    self._call_target,
                    content=body,
                    headers=headers,
                    timeout=timeout_s,
                )
            except Exception as exc:
                raise RpcError(method, f"HTTP request failed: {exc}") from exc
            return (
                int(resp.status_code),
                resp.headers.get("content-type", ""),
                bytes(resp.content),
            )
        req = urllib.request.Request(
            self._call_target, data=body, headers=headers, method="POST"
        )
        open_req = (
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open
            if self._same_host
            else urllib.request.urlopen
        )
        try:
            with open_req(req, timeout=timeout_s) as resp:
                return (
                    int(getattr(resp, "status", 200)),
                    resp.headers.get("Content-Type", ""),
                    resp.read(),
                )
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
            return int(exc.code), ctype, raw
        except (urllib.error.URLError, OSError) as exc:
            raise RpcError(method, f"HTTP request failed: {exc}") from exc

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Invoke a remote RPC method via ``POST /call`` and return its result."""
        payload: dict[str, Any] = {
            "method": method,
            "args": list(args),
            "kwargs": kwargs or {},
            "session_id": self._session_id,
        }
        effective_timeout = timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_S
        use_msgpack = self._use_msgpack

        while True:
            body = codec.encode_payload(payload, binary=use_msgpack)
            headers = {
                "Content-Type": (
                    codec.MSGPACK_V1_MEDIA_TYPE
                    if use_msgpack
                    else codec.JSON_MEDIA_TYPE
                )
            }
            status, resp_ctype, raw = self._send_once(
                body, headers, method=method, timeout_s=effective_timeout
            )
            resp_is_binary = _media_type(resp_ctype) == codec.MSGPACK_V1_MEDIA_TYPE
            if status == 415 and use_msgpack:
                self._use_msgpack = use_msgpack = False
                continue
            try:
                response = codec.decode_payload(raw, binary=resp_is_binary)
            except Exception as exc:
                raise RpcError(
                    method, f"invalid RPC response (HTTP {status}): {exc}"
                ) from exc
            if (
                use_msgpack
                and not self._msgpack_confirmed
                and status == 200
                and not resp_is_binary
                and isinstance(response, dict)
                and not response.get("ok")
                and _is_legacy_json_decode_error(response)
            ):
                self._use_msgpack = use_msgpack = False
                continue
            if use_msgpack and resp_is_binary:
                self._msgpack_confirmed = True
            break

        return check_response(response, method)

    def close(self) -> None:
        """Close the RPC session (if any) and tear down the pooled HTTP client."""
        ident = threading.get_ident()
        with self._http_close_cond:
            if self._http_closed:
                return
            if self._http_closing:
                if self._http_closing_thread_id == ident:
                    return
                while not self._http_closed:
                    self._http_close_cond.wait()
                return
            self._http_closing = True
            self._http_closing_thread_id = ident
        try:
            try:
                super().close()
            finally:
                with self._lock:
                    self._transport_closed = True
                    client = self._httpx_client
                    self._httpx_client = None
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        logger.warning(
                            "Failed to close pooled HTTP RPC client.",
                            exc_info=True,
                        )
        finally:
            with self._http_close_cond:
                self._http_closing = False
                self._http_closed = True
                self._http_closing_thread_id = None
                self._http_close_cond.notify_all()


class _HttpRpcHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 60.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("rpc http: " + format, *args)

    def _write_response(
        self, status: int, body: bytes, content_type: str, *, close: bool = False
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
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as exc:
            self.close_connection = True
            logger.debug("rpc http write failed: %s", exc)

    def _fail(self, status: int, message: str) -> None:
        self._write_response(
            status,
            json.dumps({"ok": False, "error": message}).encode("utf-8"),
            codec.JSON_MEDIA_TYPE,
            close=True,
        )

    def _drain_body(self, remaining: int) -> None:
        left = min(remaining, _MAX_DRAIN_BYTES)
        while left > 0:
            chunk = self.rfile.read(min(left, _DRAIN_CHUNK_BYTES))
            if not chunk:
                break
            left -= len(chunk)

    def do_POST(self) -> None:
        if self.path != "/call":
            return self._fail(404, f"unknown path: {self.path}")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return self._fail(411, "Content-Length header is required")
        try:
            content_len = int(raw_len)
            if content_len < 0:
                raise ValueError("negative Content-Length")
        except ValueError:
            return self._fail(400, f"invalid Content-Length: {raw_len!r}")
        ctype = _media_type(self.headers.get("Content-Type"))
        if ctype in {"", codec.JSON_MEDIA_TYPE}:
            is_binary = False
        elif ctype == codec.MSGPACK_V1_MEDIA_TYPE:
            is_binary = True
        else:
            self._drain_body(content_len)
            return self._fail(415, f"unsupported Content-Type: {ctype!r}")

        body = self.rfile.read(content_len) if content_len > 0 else b""
        try:
            req = codec.decode_payload(body, binary=is_binary)
            extra = (
                {"session_id": req["session_id"]}
                if req.get("session_id") is not None
                else {}
            )
            result = self.server.dispatch(
                req["method"],
                tuple(req.get("args", ())),
                dict(req.get("kwargs", {})),
                **extra,
            )  # type: ignore[attr-defined]
            response: dict[str, Any] = {"ok": True, "result": result}
        except Exception as exc:
            response = make_error_response(exc)

        try:
            encoded = codec.encode_payload(response, binary=is_binary)
        except Exception as exc:
            encoded = codec.encode_payload(make_error_response(exc), binary=is_binary)
        self._write_response(
            200,
            encoded,
            codec.MSGPACK_V1_MEDIA_TYPE if is_binary else codec.JSON_MEDIA_TYPE,
        )


class HttpRpcServer(ThreadingHTTPServer):
    """HTTP/1.1 server dispatching 2-tier RPC calls on ``POST /call``."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        dispatch: Callable[..., Any],
        *,
        request_queue_size: int | None = None,
    ) -> None:
        """Bind a threaded HTTP RPC server with *dispatch* and optional backlog."""
        if request_queue_size is not None:
            if type(request_queue_size) is not int or request_queue_size <= 0:
                raise ValueError("request_queue_size must be a positive integer")
            self.request_queue_size = request_queue_size
        super().__init__(server_address, _HttpRpcHandler)
        self.dispatch = dispatch
