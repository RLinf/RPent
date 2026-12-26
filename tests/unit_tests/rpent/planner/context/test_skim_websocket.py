# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native incremental history and actual loopback WebSocket forwarding."""

import asyncio
import copy
import json
import threading
from contextlib import asynccontextmanager

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedOK, InvalidStatus

from rpent.planner.context.skim.capture import ForwardedRequests
from rpent.planner.context.skim.proxy import SkimProxy
from rpent.planner.context.skim.websocket import NativeHistory
from rpent.session import Payload
from rpent.tools import ToolResult

from .skim_support import _history, _snapshot
from .skim_support import session as session

_EMPTY_REQUEST = json.dumps({"type": "response.create", "input": []})


@asynccontextmanager
async def _loopback(session, handler, *, capture=None, reject=None, scheme="http"):
    async with serve(handler, "127.0.0.1", 0, process_request=reject) as server:
        port = server.sockets[0].getsockname()[1]
        upstream = f"{scheme}://127.0.0.1:{port}"
        proxy = SkimProxy(session, upstream=upstream, capture=capture)
        async with proxy.serve() as url:
            yield proxy, url.replace("http://", "ws://") + "/responses"


def _completed(response_id, output):
    return {
        "type": "response.completed",
        "response": {
            "id": response_id,
            "status": "completed",
            "output": output,
            "usage": {"input_tokens": 100},
        },
    }


def test_native_history_retains_raw_inputs_and_streamed_output():
    history = NativeHistory()
    first = {"type": "response.create", "input": [{"role": "user", "content": "task"}]}
    history.begin(history.expand(first))
    for index in (1, 0):
        history.observe(
            {
                "type": "response.output_item.done",
                "output_index": index,
                "item": {"id": str(index)},
            }
        )
    history.observe(_completed("one", []))
    second = {
        "type": "response.create",
        "previous_response_id": "one",
        "input": [{"role": "user", "content": "next"}],
    }
    expanded = history.expand(second)
    assert (
        expanded.data["input"]
        == first["input"] + [{"id": "0"}, {"id": "1"}] + second["input"]
    )
    assert "previous_response_id" not in expanded.data
    assert history.expand(first).data == first
    with pytest.raises(ValueError, match="Unknown"):
        history.expand({**second, "previous_response_id": "other"})
    history.begin(expanded)
    history.observe({"type": "response.failed"})
    with pytest.raises(ValueError, match="Unknown"):
        history.expand(second)


def test_projection_distinguishes_identical_deltas_and_does_not_expand_twice(tmp_path):
    capture = ForwardedRequests(tmp_path)
    for parent in ("a", "b"):
        capture.save(
            {"input": [], "previous_response_id": parent}, {"input": [{"id": parent}]}
        )
    for parent in ("a", "b"):
        native = Payload("test", {"input": [], "previous_response_id": parent})
        assert capture.resolve(native).data == {"input": [{"id": parent}]}


def test_websocket_preparation_recovers_after_error(session, tmp_path, monkeypatch):
    capture = ForwardedRequests(tmp_path)
    proxy = SkimProxy(session, capture=capture)
    history = NativeHistory()
    frame = {**_history(), "type": "response.create"}

    def fail(*args):
        raise OSError("storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(session, "compact_request", fail)
        with pytest.raises(OSError):
            proxy._websocket_request(frame, history)
    monkeypatch.setattr(capture, "save", fail)
    body, _ = proxy._websocket_request(frame, history)
    assert json.loads(body)["input"] == session.compact_request(frame)["input"]
    history.observe(_completed("first", []))
    delta = {"type": "response.create", "input": [], "previous_response_id": "first"}
    body, _ = proxy._websocket_request(delta, history)
    assert json.loads(body)["input"] == session.compact_request(frame)["input"]
    assert capture.resolve(Payload("test", delta)).completeness == "partial"


def test_secure_upstream_without_https_proxy(session, monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    targets = []

    def connect_local(target, **kwargs):
        # Exercise the secure endpoint configuration without external TLS or login.
        targets.append(target)
        return connect(target.replace("wss://", "ws://"), **kwargs)

    monkeypatch.setattr("rpent.planner.context.skim.proxy.connect", connect_local)

    async def exercise():
        async def upstream(ws):
            await ws.recv()
            await ws.send(json.dumps(_completed("done", [])))

        async with _loopback(session, upstream, scheme="https") as (proxy, target):
            async with connect(target, proxy=None) as client:
                await client.send(_EMPTY_REQUEST)
                assert (
                    json.loads(await asyncio.wait_for(client.recv(), 3))["type"]
                    == "response.completed"
                )
            assert proxy.upstream.startswith("https://127.0.0.1:")
            assert targets == [
                proxy.upstream.replace("https://", "wss://") + "/responses"
            ]

    asyncio.run(exercise())


def test_websocket_proxy_streams_and_preserves_exact_selected_context(
    session, tmp_path
):
    source = {**_history(), "type": "response.create"}
    source.pop("stream")
    capture = ForwardedRequests(tmp_path / "capture")
    received, effective, outputs = [], [], []
    expected = []
    headers = []

    async def exercise():
        closed = asyncio.Event()

        async def upstream(ws):
            headers.append(dict(ws.request.headers))
            try:
                async for message in ws:
                    wire = json.loads(message)
                    received.append(wire)
                    parent = wire.get("previous_response_id")
                    prior = effective[-1] + outputs[-1] if parent else []
                    effective.append(prior + wire["input"])
                    number = len(received)
                    output = [
                        {
                            "type": "function_call",
                            "call_id": f"lookup{number}",
                            "name": "lookup",
                            "arguments": "{}",
                        }
                    ]
                    outputs.append(output)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_text.delta",
                                "delta": "working",
                            }
                        )
                    )
                    await ws.send(json.dumps(_completed(f"response{number}", output)))
            finally:
                closed.set()

        async with _loopback(session, upstream, capture=capture) as (proxy, target):
            async with connect(
                target,
                proxy=None,
                additional_headers={
                    "Authorization": "Bearer dummy",
                    "ChatGPT-Account-ID": "test-account",
                },
            ) as client:
                raw = source
                for turn in range(3):
                    if turn == 0:
                        request = source
                    else:
                        new = [
                            {
                                "type": "function_call_output",
                                "call_id": f"lookup{turn}",
                                "output": "ok",
                            }
                        ]
                        if turn == 2:
                            observation = copy.deepcopy(_history()["input"][-2:])
                            observation[0]["call_id"] = observation[1]["call_id"] = "8"
                            observation[1]["output"][0]["text"] = ToolResult(
                                data=_snapshot(8)
                            ).to_text()
                            new.extend(observation)
                        request = {
                            **source,
                            "previous_response_id": f"response{turn}",
                            "input": new,
                        }
                        raw = {**source, "input": raw["input"] + outputs[-1] + new}
                    expected.append(session.compact_request(raw)["input"])
                    await client.send(json.dumps(request))
                    assert (
                        json.loads(await client.recv())["type"]
                        == "response.output_text.delta"
                    )
                    assert (
                        json.loads(await client.recv())["type"] == "response.completed"
                    )
                    saved = capture.resolve(Payload("test", request))
                    assert saved.data["input"] == received[-1]["input"]
                    assert saved.data.get("previous_response_id") == received[-1].get(
                        "previous_response_id"
                    )
            await asyncio.wait_for(closed.wait(), 3)
        assert [row["terminal_event"] for row in proxy.stats] == [
            "response.completed"
        ] * 3
        assert all(
            row["selection_s"] >= 0 and row["upstream_s"] >= 0 for row in proxy.stats
        )
        assert [row["native_ref"] for row in proxy.stats] == [False, True, True]
        assert all(not row["wire_ref"] for row in proxy.stats)

    asyncio.run(exercise())
    assert effective == expected
    assert all("previous_response_id" not in wire for wire in received)
    assert len(received[0]["input"]) < len(source["input"])
    assert headers[0]["authorization"] == "Bearer dummy"
    assert headers[0]["chatgpt-account-id"] == "test-account"
    assert all(wire["tools"] == source["tools"] for wire in received)


@pytest.mark.parametrize("status", [401, 426, 429])
def test_websocket_handshake_rejections_preserve_status_and_headers(session, status):
    async def exercise():
        async def reject(connection, request):
            response = connection.respond(status, "rejected")
            response.headers["Retry-After"] = "3"
            response.headers["Set-Cookie"] = "a=1; Path=/"
            response.headers["Set-Cookie"] = "b=2; Path=/"
            return response

        async def unexpected(connection):
            pytest.fail("Rejected upgrade must not run a WebSocket handler")

        async with _loopback(session, unexpected, reject=reject) as (_, target):
            with pytest.raises(InvalidStatus) as error:
                async with connect(target, proxy=None):
                    pytest.fail("Upstream upgrade was rejected")
            assert error.value.response.status_code == status
            assert error.value.response.headers["Retry-After"] == "3"
            assert error.value.response.headers.get_all("Set-Cookie") == [
                "a=1; Path=/",
                "b=2; Path=/",
            ]
            assert b"rejected" in error.value.response.body

    asyncio.run(exercise())


@pytest.fixture
def blocked_selection(session, monkeypatch):
    entered, release, second = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def blocked(request):
        calls.append(request)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        else:
            second.set()
        return request

    monkeypatch.setattr(session, "compact_request", blocked)

    try:
        yield entered, release, second, calls
    finally:
        release.set()


@pytest.mark.parametrize("interrupt", ["disconnect", "cancel"])
def test_interruption_during_selection_does_not_send_upstream(
    session, blocked_selection, interrupt
):
    entered, release, _, _ = blocked_selection
    received = []

    async def exercise():
        closed = asyncio.Event()

        async def upstream(ws):
            try:
                async for message in ws:
                    received.append(message)
            finally:
                closed.set()

        async with _loopback(session, upstream) as (proxy, target):
            async with connect(target, proxy=None) as client:
                await client.send(_EMPTY_REQUEST)
                assert await asyncio.to_thread(entered.wait, 3)
                if interrupt == "disconnect":
                    await client.close()
                else:
                    await client.send(json.dumps({"type": "response.cancel"}))
                await asyncio.wait_for(closed.wait(), 3)
                release.set()
        assert proxy.stats == []

    asyncio.run(exercise())
    assert received == []


def test_normal_upstream_close_remains_normal(session):
    async def exercise():
        async def upstream(ws):
            await ws.recv()
            await ws.close(code=1000)

        async with _loopback(session, upstream) as (_, target):
            async with connect(target, proxy=None) as client:
                await client.send(_EMPTY_REQUEST)
                with pytest.raises(ConnectionClosedOK):
                    await asyncio.wait_for(client.recv(), 3)

    asyncio.run(exercise())


def test_reconnect_waits_for_cancelled_selection_worker(session, blocked_selection):
    entered, release, second, calls = blocked_selection
    received = []

    async def exercise():
        closed = asyncio.Event()

        async def upstream(ws):
            try:
                async for message in ws:
                    received.append(json.loads(message))
                    await ws.send(json.dumps(_completed("done", [])))
            finally:
                closed.set()

        async with _loopback(session, upstream) as (_, target):
            async with connect(target, proxy=None) as first:
                await first.send(_EMPTY_REQUEST)
                assert await asyncio.to_thread(entered.wait, 3)
            await asyncio.wait_for(closed.wait(), 3)
            async with connect(target, proxy=None) as retry:
                await retry.send(_EMPTY_REQUEST)
                assert not await asyncio.to_thread(second.wait, 0.1)
                release.set()
                assert (
                    json.loads(await asyncio.wait_for(retry.recv(), 3))["type"]
                    == "response.completed"
                )

    asyncio.run(exercise())
    assert len(received) == 1
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("exc", "status"), [(ConnectionRefusedError(), 502), (TimeoutError(), 504)]
)
def test_unavailable_upstream_is_not_an_auth_denial(session, monkeypatch, exc, status):
    def unavailable(*args, **kwargs):
        raise exc

    monkeypatch.setattr("rpent.planner.context.skim.proxy.connect", unavailable)

    async def exercise():
        proxy = SkimProxy(session, upstream="http://127.0.0.1:1")
        async with proxy.serve() as url:
            with pytest.raises(InvalidStatus) as err:
                async with connect(
                    url.replace("http://", "ws://") + "/responses", proxy=None
                ):
                    pytest.fail("Unavailable upstream")
            assert err.value.response.status_code == status

    asyncio.run(exercise())
