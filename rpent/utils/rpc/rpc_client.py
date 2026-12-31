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

"""RPC client protocol: error type, transport-agnostic client base, response
envelope validation.

Server-side counterparts live in :mod:`rpent.utils.rpc.rpc_facade` (the
``RpcFacade`` base and the ``make_error_response`` envelope builder).
"""

from __future__ import annotations

import atexit
import threading
import uuid
from typing import Any

from rpent.utils.logging import get_logger

logger = get_logger(__name__)


class RpcError(RuntimeError):
    """Raised when a remote method call returns an error."""

    def __init__(self, method: str, message: str, *, traceback: str | None = None):
        super().__init__(f"{method}: {message}")
        self.method = method
        self.server_traceback = traceback


class RpcClient:
    """Base for transport-specific RPC clients.

    Owns the session id (transport-private; business code never sees it)
    and the atexit close hook. Subclasses implement :meth:`call` for the
    transport-specific request path.
    """

    def __init__(self, *, enable_sessions: bool = False) -> None:
        self._session_id: str | None = (
            f"rpc_{uuid.uuid4().hex}" if enable_sessions else None
        )
        self._closed = False
        self._closing = False
        self._closing_thread_id: int | None = None
        self._close_cond = threading.Condition(threading.Lock())
        if self._session_id is not None:
            atexit.register(self.close)

    def close(self) -> None:
        """Notify the server to drop this client's session.

        Called automatically at exit via atexit. Failures are swallowed
        (the process is exiting anyway; the server's sweep thread is the
        fallback for crashed clients). Idempotent: ``_closed`` and ``_closing``
        guarded by ``_close_cond`` prevent double-close when atexit fires after
        a manual ``close()``, serialize concurrent callers until teardown
        finishes, and return immediately on same-thread re-entry.
        """
        with self._close_cond:
            if self._closed:
                return
            if self._closing:
                if self._closing_thread_id == threading.get_ident():
                    return
                while not self._closed:
                    self._close_cond.wait()
                return
            self._closing = True
            self._closing_thread_id = threading.get_ident()
        try:
            if self._session_id is not None:
                atexit.unregister(self.close)
                try:
                    self.call("healthz", timeout_s=0.5)
                except Exception:
                    # Best-effort teardown: skip session.close on an unreachable server.
                    logger.debug(
                        "RPC healthz probe failed during close",
                        exc_info=True,
                    )
                    return
                try:
                    self.call("session.close", timeout_s=1.0)
                except Exception:
                    # Best-effort teardown: server sweep handles unreachable sessions.
                    logger.debug(
                        "RPC session.close failed during close",
                        exc_info=True,
                    )
        finally:
            with self._close_cond:
                self._closing = False
                self._closed = True
                self._closing_thread_id = None
                self._close_cond.notify_all()

    def __enter__(self) -> RpcClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Invoke a remote method and return its result. Override in subclasses."""
        raise NotImplementedError


def check_response(response: Any, method: str) -> Any:
    """Validate RPC response envelope; raise ``RpcError`` on failure, return result."""
    if not isinstance(response, dict):
        raise RpcError(method, f"bad response type: {type(response).__name__}")
    if not response.get("ok"):
        raise RpcError(
            method,
            str(response.get("error", "<no error message>")),
            traceback=response.get("traceback"),
        )
    return response.get("result")


__all__ = ["RpcClient", "RpcError", "check_response"]
