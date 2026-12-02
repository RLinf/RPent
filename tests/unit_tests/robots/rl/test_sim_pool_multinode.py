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

"""Unit tests for SimPoolRouter, --sleepable pools, and SAM3 2048 backlog."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, Response

from robots.rl.server import (
    BINARY_EXECUTE_MEDIA_TYPE,
    SimPoolManager,
    SimPoolRouter,
    _WorkerHandle,
    pack_execute_response,
    unpack_execute_response,
)
from rpent.robots.components.sam3_pool import Sam3Pool
from rpent.utils.rpc.http_rpc import HttpRpcServer


def test_http_rpc_and_sam3_pool_support_2048_queue() -> None:
    assert HttpRpcServer.request_queue_size >= 2048
    dummy = SimpleNamespace(call=lambda *a, **kw: {}, close=lambda: None)
    pool = Sam3Pool([dummy], max_pending=2048, timeout_s=600.0)
    assert pool.max_pending == 2048
    assert pool.timeout_s == 600.0
    pool.close()


def test_sim_pool_manager_sleep_and_wake() -> None:
    async def _run() -> None:
        mgr = SimPoolManager(
            environment="libero",
            gpus=[0, 1],
            num_workers=2,
            sim_python="python",
            sam3_endpoint=None,
            sleepable=True,
        )
        killed: list[int] = []
        spawned: list[int | None] = []

        class _FakeProc:
            def poll(self):
                return None

            def terminate(self):
                killed.append(1)

            def wait(self, timeout=None):
                return 0

            def kill(self):
                killed.append(1)

        class _FakeWriter:
            def close(self):
                pass

        async def _fake_spawn(gpu):
            spawned.append(gpu)
            h = _WorkerHandle(
                worker_id=len(spawned),
                gpu=gpu,
                proc=_FakeProc(),
                reader=None,
                writer=_FakeWriter(),
            )
            mgr._workers.add(h)
            await mgr._idle.put(h)
            return h

        mgr._spawn_worker = _fake_spawn  # type: ignore[method-assign]
        await mgr._spawn_worker(0)
        await mgr._spawn_worker(1)
        assert mgr.health()["workers_total"] == 2
        assert mgr.health()["sleeping"] is False

        slept = await mgr.sleep()
        assert slept["sleeping"] is True
        assert slept["workers_total"] == 0
        assert slept["workers_idle"] == 0
        assert len(killed) == 2

        with pytest.raises(RuntimeError, match="sleeping"):
            await mgr.open_session({"task": {}})

        woke = await mgr.wake()
        assert woke["sleeping"] is False
        assert woke["workers_total"] == 2
        assert woke["workers_idle"] == 2
        assert spawned == [0, 1, 0, 1]

        # Non-sleepable pool is a no-op
        dedicated = SimPoolManager(
            environment="robotwin",
            gpus=[0],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            sleepable=False,
        )
        res = await dedicated.sleep()
        assert res["sleepable"] is False
        assert res["sleeping"] is False

    asyncio.run(_run())


def _make_fake_backend(name: str, capacity: int, *, sleepable: bool) -> FastAPI:
    app = FastAPI()
    state = {
        "sleeping": False,
        "sessions": {},
        "seq": 0,
        "cohorts_closed": [],
    }

    @app.get("/health")
    async def health():
        total = 0 if state["sleeping"] else capacity
        active = len(state["sessions"])
        return {
            "ok": True,
            "environment": "robotwin",
            "workers_target": capacity,
            "workers_total": total,
            "workers_idle": max(0, total - active),
            "active_sessions": active,
            "sleepable": sleepable,
            "sleeping": state["sleeping"],
        }

    @app.post("/sessions/open")
    async def open_session(req: Request):
        body = await req.json()
        state["seq"] += 1
        sid = f"{name}-{state['seq']}"
        state["sessions"][sid] = body.get("cohort_id")
        return {"session_id": sid, "backend": name}

    @app.post("/sessions/{sid}/execute")
    async def execute(sid: str, req: Request):
        body = json.loads(await req.body())
        meta = {"text": f"{name}:{body['name']}", "done": False}
        img = b"\x89PNG-raw-" + name.encode()
        return Response(
            content=pack_execute_response(meta, [img]),
            media_type=BINARY_EXECUTE_MEDIA_TYPE,
        )

    @app.post("/sessions/{sid}/close")
    async def close_session(sid: str):
        state["sessions"].pop(sid, None)
        return {"closed": True}

    @app.post("/cohorts/{cid}/close")
    async def close_cohort(cid: str):
        sids = [s for s, c in list(state["sessions"].items()) if c == cid]
        for s in sids:
            state["sessions"].pop(s, None)
        state["cohorts_closed"].append(cid)
        return {"cohort_id": cid, "closed": len(sids)}

    @app.post("/pool/sleep")
    async def sleep():
        if sleepable:
            state["sleeping"] = True
            state["sessions"].clear()
        return await health()

    @app.post("/pool/wake")
    async def wake():
        if sleepable:
            state["sleeping"] = False
        return await health()

    return app


def test_sim_pool_router_balances_and_proxies_binary_and_lifecycle() -> None:
    app_a = _make_fake_backend("h100", capacity=2, sleepable=False)
    app_b = _make_fake_backend("a100", capacity=4, sleepable=True)

    transport_a = httpx.ASGITransport(app=app_a)
    transport_b = httpx.ASGITransport(app=app_b)

    class _MuxTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "backend-a":
                return await transport_a.handle_async_request(request)
            return await transport_b.handle_async_request(request)

    router = SimPoolRouter(
        environment="robotwin",
        backends=["http://backend-a:28552", "http://backend-b:28552"],
    )

    async def _run() -> None:
        router._client = httpx.AsyncClient(transport=_MuxTransport())
        try:
            h = await router.health()
            assert h["ok"] is True
            assert h["workers_target"] == 6
            assert h["workers_total"] == 6
            assert h["workers_idle"] == 6

            opened = [
                await router.open_session({"task": {}, "cohort_id": "c1"})
                for _ in range(6)
            ]
            backends_hit = [row["backend"] for row in opened]
            assert backends_hit.count("h100") == 2
            assert backends_hit.count("a100") == 4

            # Zero-Base64 binary /execute passthrough
            sid0 = opened[0]["session_id"]
            status, payload, media = await router.execute(
                sid0,
                json.dumps({"name": "observe", "arguments": {}}).encode(),
                BINARY_EXECUTE_MEDIA_TYPE,
            )
            assert status == 200
            assert media == BINARY_EXECUTE_MEDIA_TYPE
            meta, images = unpack_execute_response(payload)
            assert meta["text"].endswith(":observe")
            assert images == [b"\x89PNG-raw-" + opened[0]["backend"].encode()]

            # Close one session, then close cohort for the rest
            await router.close_session(sid0)
            closed = await router.close_cohort("c1")
            assert closed["closed"] == 5

            # Sleep sleeps only sleepable backend-b; backend-a stays warm
            slept = await router.lifecycle("sleep")
            assert slept["workers_target"] == 6
            assert slept["workers_total"] == 2
            assert slept["sleeping"] is True

            woke = await router.lifecycle("wake")
            assert woke["workers_total"] == 6
            assert woke["sleeping"] is False
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_sim_pool_router_transport_error_returns_503() -> None:
    import pytest
    from fastapi import HTTPException

    class _DisconnectTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.fail_open = False

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "workers_target": 2})
            if request.url.path == "/sessions/open":
                if self.fail_open:
                    raise httpx.RemoteProtocolError(
                        "Server disconnected without sending a response."
                    )
                return httpx.Response(200, json={"session_id": "s-1"})
            raise httpx.RemoteProtocolError(
                "Server disconnected without sending a response."
            )

    transport = _DisconnectTransport()
    router = SimPoolRouter(environment="robotwin", backends=["http://backend-a:28552"])

    async def _run() -> None:
        router._client = httpx.AsyncClient(transport=transport)
        try:
            await router.health()
            opened = await router.open_session({"task": {}, "cohort_id": "c1"})
            assert opened["session_id"] == "s-1"
            assert router._reserved["http://backend-a:28552"] == 1

            with pytest.raises(HTTPException) as exc_info:
                await router.execute("s-1", b"{}", "application/json")
            assert exc_info.value.status_code == 503

            transport.fail_open = True
            with pytest.raises(HTTPException) as exc_info2:
                await router.open_session({"task": {}, "cohort_id": "c1"})
            assert exc_info2.value.status_code == 503
            assert router._reserved["http://backend-a:28552"] == 1
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_sim_pool_sleep_prevents_replacement_respawns() -> None:
    """Verify sleep() sets _sleeping=True before closing active sessions so no workers respawn."""
    from unittest.mock import MagicMock

    from robots.rl.server import SimPoolManager, _WorkerHandle

    mgr = SimPoolManager(
        environment="robotwin",
        num_workers=2,
        sim_python="python",
        gpus=[0],
        sam3_endpoint=None,
        sleepable=True,
        max_episodes_per_worker=1,
    )
    spawn_calls = 0

    async def _fake_spawn(gpu):
        nonlocal spawn_calls
        spawn_calls += 1
        raise AssertionError("sleep() must not trigger worker respawns")

    mgr._spawn_worker = _fake_spawn  # type: ignore[method-assign]

    proc = MagicMock()
    proc.poll.return_value = None
    writer = MagicMock()
    worker = _WorkerHandle(0, 0, proc, MagicMock(), writer)
    mgr._workers.add(worker)
    mgr._sessions["s-1"] = worker
    mgr._session_cohorts["s-1"] = "c-1"

    async def _run() -> None:
        health = await mgr.sleep()
        await asyncio.sleep(0.05)
        assert health["sleeping"] is True
        assert health["workers_total"] == 0
        assert health["active_sessions"] == 0
        assert spawn_calls == 0

    asyncio.run(_run())


def test_router_cancels_upstream_open_when_http_client_disconnects() -> None:
    async def scenario():
        router = SimPoolRouter(environment="robolab", backends=["http://worker"])
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class Backend:
            async def post(self, *args, **kwargs):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        router._client = Backend()

        async def disconnected() -> bool:
            return started.is_set()

        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(
                router.open_session({"task": {}}, is_disconnected=disconnected),
                timeout=2,
            )

        assert getattr(error.value, "status_code", None) == 499
        assert cancelled.is_set()
        assert router._reserved["http://worker"] == 0

    asyncio.run(scenario())


def test_robolab_finalizes_episode_before_recycling_worker() -> None:
    async def scenario() -> None:
        manager = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            max_episodes_per_worker=1,
        )
        events = []
        worker = _WorkerHandle(0, 0, SimpleNamespace(poll=lambda: None), None, None)

        async def close(request):
            events.append(request["op"])
            return {"closed": True}

        async def replace(handle):
            assert handle is worker
            events.append("replace")

        worker.rpc = close
        manager._replace_worker = replace
        manager._sessions["s-1"] = worker
        try:
            assert (await manager.close_session("s-1"))["recycled"]
            await asyncio.sleep(0)
            assert events == ["close", "replace"]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_sim_pool_vram_aware_selection_reservation_and_wait_timeout() -> None:
    """Layer 1 pre-open: pick highest effective free-VRAM GPU, reserve in-flight VRAM, and gate low VRAM."""
    from robots.rl.server import SimPoolCapacityError

    free_vram = {0: 10 * 1024.0, 1: 40 * 1024.0}
    opened_gpus: list[int] = []

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robotwin",
            gpus=[0, 1],
            num_workers=3,
            sim_python="python",
            sam3_endpoint=None,
            min_free_vram_gb=5.0,
            open_est_vram_gb=2.0,
            open_vram_wait_timeout_s=0.3,
            vram_cache_ttl_s=0.0,
            vram_provider=lambda: free_vram,
        )

        def _make_worker(wid: int, gpu: int) -> _WorkerHandle:
            w = _WorkerHandle(
                wid, gpu, SimpleNamespace(poll=lambda: None, kill=lambda: None), None, SimpleNamespace(close=lambda: None)
            )

            async def _rpc(payload):
                if payload["op"] == "open":
                    opened_gpus.append(gpu)
                    # Verify in-flight reservation is active while open runs
                    assert mgr._pending_open_vram_mb.get(gpu, 0.0) >= 2.0 * 1024.0
                    return {"done": False, "success": False, "truncated": False}
                return {"closed": True}

            w.rpc = _rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            return w

        w0 = _make_worker(0, 0)
        w1 = _make_worker(1, 1)
        await mgr._idle.put(w0)
        await mgr._idle.put(w1)

        # Even though GPU 0 worker was queued first, GPU 1 has 40 GiB > 10 GiB free and must be chosen.
        res = await mgr.open_session({"task": {}})
        assert res["session_id"]
        assert opened_gpus == [1]
        # Reservation must be released once open returns
        assert mgr._pending_open_vram_mb == {}

        # Now drop GPU 0 below min_free_vram_gb (6.5 GiB) and verify open waits and raises 503 capacity error.
        free_vram[0] = 3.0 * 1024.0
        with pytest.raises(SimPoolCapacityError, match="waiting for >= 5.0 GiB"):
            await mgr.open_session({"task": {}})
        assert mgr.health()["vram_waits"] >= 1
        # Worker must remain safely back in idle queue after timeout
        assert mgr.health()["workers_idle"] == 1
        await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_post_open_oom_recycles_worker_and_switches_gpu() -> None:
    """Layer 1 post-open: CUDA OOM kills/respawns worker, avoids OOM GPU, and succeeds on another GPU."""
    from robots.rl.server import SimPoolCapacityError

    free_vram = {0: 30 * 1024.0, 1: 20 * 1024.0}
    replaced: list[int] = []
    attempts: list[int] = []

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robotwin",
            gpus=[0, 1],
            num_workers=2,
            sim_python="python",
            sam3_endpoint=None,
            min_free_vram_gb=5.0,
            open_est_vram_gb=2.0,
            open_oom_retries=2,
            open_oom_backoff_s=0.01,
            vram_cache_ttl_s=0.0,
            vram_provider=lambda: free_vram,
        )

        async def _fake_replace(handle: _WorkerHandle) -> None:
            handle.replaced = True
            replaced.append(handle.worker_id)

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]

        w0 = _WorkerHandle(0, 0, SimpleNamespace(poll=lambda: None, kill=lambda: None), None, SimpleNamespace(close=lambda: None))
        w1 = _WorkerHandle(1, 1, SimpleNamespace(poll=lambda: None, kill=lambda: None), None, SimpleNamespace(close=lambda: None))

        async def _rpc_oom(payload):
            attempts.append(0)
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        async def _rpc_ok(payload):
            attempts.append(1)
            if payload["op"] == "execute":
                raise RuntimeError("VK_ERROR_OUT_OF_DEVICE_MEMORY during render")
            return {"done": False, "success": False, "truncated": False}

        w0.rpc = _rpc_oom  # type: ignore[method-assign]
        w1.rpc = _rpc_ok  # type: ignore[method-assign]
        mgr._workers.update({w0, w1})
        await mgr._idle.put(w0)
        await mgr._idle.put(w1)

        # GPU 0 has higher free VRAM (30 > 20) so it tries GPU 0 first, hits OOM,
        # recycles w0, avoids GPU 0, and succeeds on GPU 1!
        opened = await mgr.open_session({"task": {}})
        await asyncio.sleep(0)
        assert attempts == [0, 1]
        assert replaced == [0]
        assert mgr.health()["oom_retries"] == 1
        assert mgr.health()["oom_failures"] == 0

        # Mid-episode execute OOM must recycle w1 immediately and raise SimPoolCapacityError (HTTP 503).
        with pytest.raises(SimPoolCapacityError, match="OOM/crash during execute"):
            await mgr.execute(opened["session_id"], "execute_actions", {})
        await asyncio.sleep(0)
        assert replaced == [0, 1]
        assert mgr.health()["oom_failures"] == 1
        await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_router_cross_host_failover_and_cooldown() -> None:
    """Layer 2: Router fails over to healthy backend on HTTP 503/OOM and cools down the failing backend."""

    calls: list[str] = []

    class _FailoverTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.fail_a = True

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            host = request.url.host
            if request.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "workers_target": 10})
            if request.url.path == "/sessions/open":
                calls.append(host)
                if host == "backend-a" and self.fail_a:
                    return httpx.Response(
                        503, text="SimPoolCapacityError: GPU OOM on backend-a"
                    )
                return httpx.Response(200, json={"session_id": f"{host}-s1"})
            return httpx.Response(200, json={"closed": True})

    transport = _FailoverTransport()
    router = SimPoolRouter(
        environment="robotwin",
        backends=["http://backend-a:28552", "http://backend-b:28552"],
        failover_cooldown_s=30.0,
    )

    async def _run() -> None:
        router._client = httpx.AsyncClient(transport=transport)
        try:
            await router.health()
            # First open picks backend-a (tie-break), gets 503, fails over seamlessly to backend-b!
            opened1 = await router.open_session({"task": {}, "cohort_id": "c1"})
            assert opened1["session_id"] == "backend-b-s1"
            assert calls == ["backend-a", "backend-b"]
            assert router._reserved["http://backend-a:28552"] == 0
            assert router._reserved["http://backend-b:28552"] == 1
            assert router._failovers == 1

            # Second open should skip backend-a while it is in cooldown and go straight to backend-b!
            opened2 = await router.open_session({"task": {}, "cohort_id": "c1"})
            assert opened2["session_id"] == "backend-b-s1"
            assert calls == ["backend-a", "backend-b", "backend-b"]
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_sim_pool_pending_vram_reconciles_nvml_drop_without_double_counting() -> None:
    """Verify NVML free-VRAM drops drain in-flight reservations instead of double-counting into negatives."""
    free_vram = {0: 20.0 * 1024.0}
    release_first_wave = asyncio.Event()
    wave_started = asyncio.Event()
    started_count = 0

    async def _run() -> None:
        nonlocal started_count
        mgr = SimPoolManager(
            environment="robotwin",
            gpus=[0],
            num_workers=5,
            sim_python="python",
            sam3_endpoint=None,
            open_vram_wait_timeout_s=0.5,
            vram_cache_ttl_s=0.0,
            vram_provider=lambda: free_vram,
        )
        # Verify updated defaults for robotwin: min_free=5.0 GiB, est=2.0 GiB
        assert mgr.min_free_vram_mb == 5.0 * 1024.0
        assert mgr.open_est_vram_mb == 2.0 * 1024.0

        def _make_worker(wid: int, *, hold: bool) -> _WorkerHandle:
            w = _WorkerHandle(
                wid,
                0,
                SimpleNamespace(poll=lambda: None, kill=lambda: None),
                None,
                SimpleNamespace(close=lambda: None),
            )

            async def _rpc(payload):
                nonlocal started_count
                if payload["op"] == "open":
                    started_count += 1
                    if started_count == 4:
                        wave_started.set()
                    if hold:
                        await release_first_wave.wait()
                    return {"done": False, "success": False, "truncated": False}
                return {"closed": True}

            w.rpc = _rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            return w

        for i in range(4):
            await mgr._idle.put(_make_worker(i, hold=True))
        await mgr._idle.put(_make_worker(4, hold=False))

        # Admit 4 concurrent opens at free=20 GiB -> pending starts at 4 * 2.0 = 8.0 GiB
        wave_tasks = [asyncio.create_task(mgr.open_session({"task": {}})) for _ in range(4)]
        await asyncio.wait_for(wave_started.wait(), timeout=2.0)
        assert mgr._pending_open_vram_mb.get(0, 0.0) == pytest.approx(8.0 * 1024.0)

        # Simulate real GPU allocation: NVML free drops from 20 GiB -> 10 GiB while those 4 opens are still running.
        # Old naive subtraction gave effective = 10 - 8 = 2 GiB (< 5 GiB -> false 60s wait!).
        # With FIFO-drain reconciliation, the 10 GiB NVML drop drains the 8 GiB reservation to 0,
        # so effective_free == 10 GiB >= 5 GiB and the 5th open succeeds IMMEDIATELY with 0 vram_waits!
        free_vram[0] = 10.0 * 1024.0
        res5 = await asyncio.wait_for(mgr.open_session({"task": {}}), timeout=1.0)
        assert res5["session_id"]
        assert mgr.health()["vram_waits"] == 0
        assert mgr._pending_open_vram_mb == {}

        release_first_wave.set()
        results = await asyncio.gather(*wave_tasks)
        assert len(results) == 4
        assert mgr._pending_open_vram_mb == {}
        await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_router_stale_keepalive_fresh_retry():
    """RemoteProtocolError retries once on a fresh TCP connection for open/close/idempotent tools."""
    import json as _json
    import httpx as _httpx
    from fastapi import HTTPException as _HTTPException

    async def _run():
        router = SimPoolRouter(
            environment="libero",
            backends=["http://backend-only:28551"],
            request_timeout_s=30.0,
            failover_cooldown_s=5.0,
        )

        # Fake pooled client that always fails with RemoteProtocolError (simulating 300s half-dead socket)
        class _StaleClient:
            async def post(self, url, **kwargs):
                raise _httpx.RemoteProtocolError(
                    "Server disconnected without sending a response."
                )

            async def get(self, url, **kwargs):
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {
                        "ok": True,
                        "workers_target": 16,
                        "workers_total": 16,
                        "workers_idle": 16,
                        "active_sessions": 0,
                    },
                )

        fresh_calls = []

        async def _fake_post_fresh(url, *, json_body=None, content=None, headers=None, timeout=None):
            fresh_calls.append(url)
            if url.endswith("/sessions/open"):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"session_id": "sid-fresh-1"},
                    headers={"content-type": "application/json"},
                )
            if url.endswith("/execute"):
                return SimpleNamespace(
                    status_code=200,
                    content=b"{\"text\":\"ok\"}",
                    headers={"content-type": "application/json"},
                )
            if url.endswith("/close"):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"closed": True},
                    headers={"content-type": "application/json"},
                )
            raise AssertionError(f"Unexpected url {url}")

        router._client = _StaleClient()
        router._post_fresh = _fake_post_fresh  # type: ignore[method-assign]

        # 1. open_session recovers on single backend with 0 failovers
        opened = await router.open_session({"task": {}})
        assert opened["session_id"] == "sid-fresh-1"
        assert router._failovers == 0
        assert router._stale_conn_retries == 1

        # 2. idempotent execute (view_env, segment) recovers via fresh connection
        for tool_name in ("view_env", "segment"):
            body = _json.dumps({"name": tool_name, "arguments": {}}).encode()
            status, payload, _ = await router.execute("sid-fresh-1", body, "application/json")
            assert status == 200
            assert payload == b"{\"text\":\"ok\"}"
        assert router._stale_conn_retries == 3

        # 3. state-mutating execute (execute_actions) does NOT blindly re-execute
        mut_body = _json.dumps({"name": "execute_actions", "arguments": {}}).encode()
        with pytest.raises(_HTTPException) as exc_info:
            await router.execute("sid-fresh-1", mut_body, "application/json")
        assert exc_info.value.status_code == 503
        assert router._stale_conn_retries == 3

        # 4. close_session recovers via fresh connection
        closed = await router.close_session("sid-fresh-1")
        assert closed["closed"] is True
        assert router._stale_conn_retries == 4
        assert len(fresh_calls) == 4

        h = await router.health()
        assert h["stale_conn_retries"] == 4

    asyncio.run(_run())


def test_server_keepalive_settings():
    """Verify server uvicorn timeout_keep_alive=900 and router keepalive_expiry=10.0."""
    import inspect
    from robots.rl import server as _srv

    src = inspect.getsource(_srv)
    assert src.count("timeout_keep_alive=900,") == 2
    assert "timeout_keep_alive=300," not in src
    assert "keepalive_expiry=10.0," in src


def test_sim_pool_worker_import_is_web_and_torch_free():
    """Importing robots.rl.server in a worker subprocess must not import torch/fastapi/uvicorn/httpx."""
    import subprocess as _sp
    import sys as _sys

    code = (
        "import sys; import robots.rl.server; "
        "bad = [m for m in ('torch', 'fastapi', 'uvicorn') if m in sys.modules]; "
        "assert not bad, str(bad); print('OK')"
    )
    out = _sp.check_output([_sys.executable, "-c", code], text=True).strip()
    assert out == "OK"


def test_sim_pool_task_affinity_prefers_warm_libero_worker():
    """SimPoolManager prefers an idle worker whose last_task_key matches the incoming LIBERO task."""

    async def _run():
        free_vram = {0: 40.0 * 1024.0, 1: 45.0 * 1024.0}
        mgr = SimPoolManager(
            environment="libero",
            gpus=[0, 1],
            num_workers=2,
            sim_python="python",
            sam3_endpoint=None,
            vram_cache_ttl_s=0.0,
            vram_provider=lambda: free_vram,
        )

        def _make_worker(wid: int, gpu: int):
            w = _WorkerHandle(
                wid,
                gpu,
                SimpleNamespace(poll=lambda: None, kill=lambda: None, pid=None),
                None,
                SimpleNamespace(close=lambda: None),
            )

            async def _rpc(payload):
                if payload["op"] == "open":
                    return {"done": False, "success": False, "truncated": False}
                return {"closed": True}

            w.rpc = _rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            return w

        w0 = _make_worker(0, 0)
        w1 = _make_worker(1, 1)
        w0.last_task_key = ("libero", "libero_goal", 3)
        w1.last_task_key = ("libero", "libero_spatial", 0)
        await mgr._idle.put(w1)
        await mgr._idle.put(w0)

        # Even though GPU 1 has slightly more free VRAM (45 vs 40 GiB), w0 matches task 3!
        res = await mgr.open_session(
            {"task": {"suite": "libero_goal", "task": 3, "seed": 1}}
        )
        assert mgr._sessions[res["session_id"]] is w0
        await mgr.shutdown()

    asyncio.run(_run())
