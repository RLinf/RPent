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

"""Lifecycle contract tests for RpcClient and BaseEnvClient transport teardown."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc.http_rpc import HttpRpcClient
from rpent.utils.rpc.rpc_client import RpcClient


class _RecordingRpcClient(RpcClient):
    def __init__(self, *, enable_sessions: bool = True) -> None:
        super().__init__(enable_sessions=enable_sessions)
        self.calls: list[str] = []
        self._rec_lock = threading.Lock()

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del args, kwargs, timeout_s
        # Delay slightly so unserialized concurrent close() would race here.
        time.sleep(0.02)
        with self._rec_lock:
            self.calls.append(method)
        return {"ok": True}


def test_concurrent_rpc_client_close_sends_session_teardown_once() -> None:
    client = _RecordingRpcClient(enable_sessions=True)
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            client.close()
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == []
    assert client.calls == ["healthz", "session.close"]


def test_env_client_close_transport_closes_local_client_without_env_close_rpc() -> None:
    calls: list[str] = []
    closed = 0

    class _Transport:
        def call(
            self,
            method: str,
            args: tuple = (),
            kwargs: dict | None = None,
            *,
            timeout_s: float | None = None,
        ) -> Any:
            del args, kwargs, timeout_s
            calls.append(method)
            if method == "env.get_env_meta":
                return {"env": "test"}
            raise AssertionError(f"unexpected RPC method: {method}")

        def close(self) -> None:
            nonlocal closed
            closed += 1

    env_client = BaseEnvClient(
        _Transport(),
        expected_meta={"env": "test"},
        reset_on_connect=False,
    )
    env_client.close_transport()

    assert closed == 1
    assert "env.close" not in calls
    assert calls == ["env.get_env_meta"]


def test_env_client_close_transport_safe_without_close_method() -> None:
    class _NoCloseTransport:
        def call(
            self,
            method: str,
            args: tuple = (),
            kwargs: dict | None = None,
            *,
            timeout_s: float | None = None,
        ) -> Any:
            del args, kwargs, timeout_s
            if method == "env.get_env_meta":
                return {"env": "test"}
            raise AssertionError(f"unexpected RPC method: {method}")

    env_client = BaseEnvClient(
        _NoCloseTransport(),
        expected_meta={"env": "test"},
        reset_on_connect=False,
    )
    env_client.close_transport()


def test_concurrent_http_rpc_client_close_waits_for_session_teardown() -> None:
    healthz_entered = threading.Event()
    release_healthz = threading.Event()
    events: list[str] = []

    class _FakeHttpxClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True
            events.append("httpx.close")

    client = HttpRpcClient("http://127.0.0.1:9999", enable_sessions=True)
    fake_httpx = _FakeHttpxClient()
    client._httpx_client = fake_httpx

    def _fake_call(
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del args, kwargs, timeout_s
        if fake_httpx.closed:
            raise RuntimeError("httpx client closed prematurely")
        events.append(method)
        if method == "healthz":
            healthz_entered.set()
            assert release_healthz.wait(timeout=5.0)
        elif method == "session.close":
            assert not fake_httpx.closed
        return {"ok": True}

    client.call = _fake_call  # type: ignore[method-assign]
    errors: list[BaseException] = []

    def _closer() -> None:
        try:
            client.close()
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    t1 = threading.Thread(target=_closer)
    t2 = threading.Thread(target=_closer)
    t1.start()
    assert healthz_entered.wait(timeout=5.0)
    t2.start()
    time.sleep(0.05)
    # Thread 2 must still be waiting on Thread 1 and must not close _httpx_client yet.
    assert t2.is_alive()
    assert not fake_httpx.closed
    release_healthz.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive()
    assert not t2.is_alive()
    assert errors == []
    assert fake_httpx.closed is True
    assert client._transport_closed is True
    assert events == ["healthz", "session.close", "httpx.close"]


@pytest.mark.parametrize("interrupt_method", ["healthz", "session.close"])
def test_http_rpc_client_close_keyboard_interrupt_still_closes_httpx(
    interrupt_method: str,
) -> None:
    class _FakeHttpxClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    client = HttpRpcClient("http://127.0.0.1:9999", enable_sessions=True)
    fake_httpx = _FakeHttpxClient()
    client._httpx_client = fake_httpx
    ki = KeyboardInterrupt(f"interrupt during {interrupt_method}")

    def _fake_call(
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del args, kwargs, timeout_s
        if method == interrupt_method:
            raise ki
        return {"ok": True}

    client.call = _fake_call  # type: ignore[method-assign]

    with pytest.raises(KeyboardInterrupt) as exc_info:
        client.close()

    assert exc_info.value is ki
    assert fake_httpx.closed is True
    assert client._httpx_client is None
    assert client._transport_closed is True
    assert client._closed is True
