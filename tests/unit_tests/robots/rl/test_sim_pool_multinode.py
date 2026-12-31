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
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi import FastAPI, HTTPException, Request, Response

from components.models.sam3.pool import Sam3Pool
from robots.rl.pool.server import (
    BINARY_EXECUTE_MEDIA_TYPE,
    SimPoolManager,
    SimPoolRouter,
    _WorkerHandle,
    pack_execute_response,
    unpack_execute_response,
)
from rpent.utils.rpc.http_rpc import HttpRpcServer


@pytest.mark.parametrize(("stage", "count"), [("1", 5), ("2", 7)])
def test_rua_services_route_only_the_active_pools(tmp_path, monkeypatch, stage, count):
    monkeypatch.setenv("RPENT_ROOT", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("USER", "tester")
    dest = tmp_path / "repos/RPent/robots/rl/deploy"
    dest.mkdir(parents=True)
    src = Path(__file__).resolve().parents[4] / "robots/rl/deploy"
    for template in src.glob("*.example.yaml"):
        shutil.copy(template, dest)
    (dest / "start_headless_xorg.sh").write_text("exit 0\n")
    for env in ("libero", "robopaint-reward"):
        python = tmp_path / "envs" / env / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(
            "#!/bin/bash\n"
            'if [[ $1 == -m ]]; then cat "$4"; exit; fi\n'
            f'exec "{sys.executable}" "$@"\n'
        )
        python.chmod(0o755)
    hosts = [f"192.0.2.{i}" for i in range(1, 9)]
    (tmp_path / "sim-nodes.txt").write_text("\n".join(hosts))

    def generate(role):
        return yaml.safe_load(
            subprocess.check_output(
                ["bash", str(src / "run_services.sh"), role, stage], text=True
            )
        )

    pools = generate("pools")["simulators"]
    routers = generate("routers")["routers"]
    assert len(routers) == count
    assert routers.keys() == pools.keys()
    for name, pool in pools.items():
        assert routers[name]["backends"] == [
            f"http://{host}:{pool['port']}" for host in hosts
        ]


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
        meta = {
            "session_id": sid,
            "backend": name,
            "image_cameras": ["head"],
        }
        img = b"\x89PNG-open-" + name.encode()
        accept = req.headers.get("accept", "")
        if BINARY_EXECUTE_MEDIA_TYPE in accept or "application/octet-stream" in accept:
            return Response(
                content=pack_execute_response(meta, [img]),
                media_type=BINARY_EXECUTE_MEDIA_TYPE,
            )
        import base64

        return {**meta, "images_b64": [base64.b64encode(img).decode("ascii")]}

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
            assert all(len(row["images_b64"]) == 1 for row in opened)

            # Binary /sessions/open passthrough via router without PNG re-encoding
            bin_open_resp = await router.open_session(
                {"task": {}, "cohort_id": "c-bin"},
                accept=BINARY_EXECUTE_MEDIA_TYPE,
            )
            assert isinstance(bin_open_resp, Response)
            assert bin_open_resp.media_type == BINARY_EXECUTE_MEDIA_TYPE
            bin_meta, bin_imgs = unpack_execute_response(bin_open_resp.body)
            assert bin_meta["session_id"] in router._sessions
            assert bin_imgs == [b"\x89PNG-open-" + bin_meta["backend"].encode()]
            await router.close_session(bin_meta["session_id"])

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

    from robots.rl.pool.server import SimPoolManager, _WorkerHandle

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


def test_sim_pool_vram_aware_placement_and_capacity_wait() -> None:
    """Layer 1: select GPU with highest effective free VRAM and reject with 503 capacity error on timeout."""
    from robots.rl.pool.server import (
        SimPoolCapacityError,
        SimPoolManager,
        _WorkerHandle,
    )

    free_vram = {0: 12.0 * 1024.0, 1: 40.0 * 1024.0}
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
                wid,
                gpu,
                SimpleNamespace(poll=lambda: None, kill=lambda: None),
                None,
                SimpleNamespace(close=lambda: None),
            )

            async def _rpc(payload):
                if payload["op"] == "open":
                    opened_gpus.append(gpu)
                    assert mgr._pending_open_vram_mb.get(gpu, 0.0) >= 2.0 * 1024.0
                    return {"done": False, "success": False, "truncated": False}
                return {"closed": True}

            w.rpc = _rpc  # type: ignore[method-assign]
            mgr._workers.add(w)
            return w

        await mgr._idle.put(_make_worker(0, 0))
        await mgr._idle.put(_make_worker(1, 1))
        await mgr._idle.put(_make_worker(2, 0))

        # GPU 1 has more free VRAM (40 GiB > 12 GiB), so first open must select GPU 1.
        r1 = await mgr.open_session({"task": {}})
        assert opened_gpus == [1]
        assert mgr._pending_open_vram_mb == {}

        # Next open uses GPU 0 (12 GiB >= 5 GiB).
        r2 = await mgr.open_session({"task": {}})
        assert opened_gpus == [1, 0]

        # Drop GPU 0 below 5.0 GiB -> open waits and raises SimPoolCapacityError (HTTP 503).
        free_vram[0] = 3.0 * 1024.0
        with pytest.raises(SimPoolCapacityError, match="waiting for >= 5.0 GiB"):
            await mgr.open_session({"task": {}})
        assert mgr.health()["vram_waits"] >= 1
        assert mgr._idle.qsize() == 1
        await mgr.close_session(r1["session_id"])
        await mgr.close_session(r2["session_id"])
        await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_post_oom_gpu_switch_and_execute_oom_recycle() -> None:
    """Layer 1: OOM during open kills/respawns worker & switches GPU; OOM during execute recycles & raises 503."""
    from robots.rl.pool.server import (
        SimPoolCapacityError,
        SimPoolManager,
        _WorkerHandle,
    )

    free_vram = {0: 30.0 * 1024.0, 1: 20.0 * 1024.0}
    replaced_ids: list[int] = []
    open_attempts: list[int] = []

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
            if not handle.replaced:
                handle.replaced = True
                replaced_ids.append(handle.worker_id)
                mgr._workers.discard(handle)

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]

        w0 = _WorkerHandle(
            0, 0, SimpleNamespace(poll=lambda: None, kill=lambda: None), None, None
        )
        w1 = _WorkerHandle(
            1, 1, SimpleNamespace(poll=lambda: None, kill=lambda: None), None, None
        )

        async def _rpc_w0(payload):
            if payload["op"] == "open":
                open_attempts.append(0)
                raise RuntimeError("CUDA error: out of memory")
            return {"closed": True}

        async def _rpc_w1(payload):
            if payload["op"] == "open":
                open_attempts.append(1)
                return {"done": False, "success": False, "truncated": False}
            if payload["op"] == "execute":
                raise RuntimeError("VK_ERROR_OUT_OF_DEVICE_MEMORY during render")
            return {"closed": True}

        w0.rpc = _rpc_w0  # type: ignore[method-assign]
        w1.rpc = _rpc_w1  # type: ignore[method-assign]
        mgr._workers.update({w0, w1})
        await mgr._idle.put(w0)
        await mgr._idle.put(w1)

        # Open picks GPU 0 first -> OOMs -> replaces w0 -> retries on GPU 1 -> succeeds!
        opened = await mgr.open_session({"task": {}})
        assert open_attempts == [0, 1]
        assert replaced_ids == [0]
        assert mgr.health()["oom_retries"] == 1

        # Mid-execute OOM recycles w1 and raises SimPoolCapacityError (HTTP 503).
        with pytest.raises(SimPoolCapacityError, match="OUT_OF_DEVICE_MEMORY"):
            await mgr.execute(opened["session_id"], "view_env", {})
        await asyncio.sleep(0)
        assert replaced_ids == [0, 1]
        assert opened["session_id"] not in mgr._sessions
        await mgr.shutdown()

    asyncio.run(_run())


def test_sim_pool_pending_vram_identity_fifo_drain_reconciliation() -> None:
    """Verify NVML free-VRAM drops drain reservations FIFO and equal-value tokens release by identity."""
    from robots.rl.pool.server import SimPoolManager, _WorkerHandle
    from robots.rl.pool.vram import _PendingVramTracker

    # 1) Direct identity-release test: two concurrent tokens that both drain to different values or equal 0.0
    # must NEVER remove the wrong token!
    tracker = _PendingVramTracker()
    t1 = tracker.reserve(0, 2048.0, {0: 20000.0})
    t2 = tracker.reserve(0, 2048.0, {0: 20000.0})
    assert t1 is not t2
    # Drop NVML by 2048 -> drains t1 to 0.0, t2 stays 2048.0
    tracker.reconcile({0: 17952.0})
    assert t1.remaining_mb == pytest.approx(0.0)
    assert t2.remaining_mb == pytest.approx(2048.0)
    # Releasing t2 specifically leaves only t1 (remaining 0.0) rather than deleting t1 by value!
    tracker.release(0, t2)
    assert tracker.pending_for_gpu(0) == pytest.approx(0.0)
    tracker.release(0, t1)
    assert tracker.snapshot_mb() == {}

    # 2) End-to-end concurrent open wave reconciliation inside SimPoolManager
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

        wave_tasks = [
            asyncio.create_task(mgr.open_session({"task": {}})) for _ in range(4)
        ]
        await asyncio.wait_for(wave_started.wait(), timeout=2.0)
        assert mgr._pending_open_vram_mb.get(0, 0.0) == pytest.approx(8.0 * 1024.0)

        # Real NVML drop from 20 -> 10 GiB drains the 8 GiB reservation to 0 -> 5th open succeeds immediately!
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


def test_sim_pool_router_cross_host_failover_and_cooldown() -> None:
    """Layer 2: SimPoolRouter fails over on 503/OOM 500, cools down failing host, and succeeds on peer."""
    attempts: list[str] = []

    class _FailoverTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            host = f"http://{request.url.host}:{request.url.port}"
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "workers_target": 4,
                        "workers_total": 4,
                        "workers_idle": 4,
                    },
                )
            if request.url.path == "/sessions/open":
                attempts.append(host)
                if host == "http://host-a:28552":
                    return httpx.Response(
                        503, json={"detail": "GPU VRAM below 5.0 GiB"}
                    )
                return httpx.Response(200, json={"session_id": "ok-b"})
            return httpx.Response(200, json={"closed": True})

    router = SimPoolRouter(
        environment="robotwin",
        backends=["http://host-a:28552", "http://host-b:28552"],
        failover_cooldown_s=30.0,
    )

    async def _run() -> None:
        router._client = httpx.AsyncClient(transport=_FailoverTransport())
        try:
            await router.health()
            opened = await router.open_session({"task": {}, "cohort_id": "c1"})
            assert opened["session_id"] == "ok-b"
            assert "http://host-b:28552" in attempts
            assert router._reserved["http://host-a:28552"] == 0
            assert router._reserved["http://host-b:28552"] == 1
            if "http://host-a:28552" in attempts:
                assert router._failovers >= 1
                # Subsequent open should skip host-a while in cooldown
                attempts.clear()
                opened2 = await router.open_session({"task": {}, "cohort_id": "c1"})
                assert opened2["session_id"] == "ok-b"
                assert attempts == ["http://host-b:28552"]
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_sim_pool_router_cohort_busy_cross_host_probe_and_affinity() -> None:
    """Cohort-busy 503 probes peer hosts without cooldown and retries until a host drains."""
    key1 = SimPoolRouter._affinity_key(
        {
            "task": {
                "environment": "robodojo",
                "task_name": "align_blocks",
                "layout": 2,
                "seed": 1,
            }
        }
    )
    key2 = SimPoolRouter._affinity_key(
        {
            "task": {
                "environment": "robodojo",
                "task_name": "align_blocks",
                "layout": 2,
                "seed": 0,
            }
        }
    )
    assert key1 != key2

    calls: list[tuple[str, str | None]] = []

    class _CohortBusyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            host = f"http://{request.url.host}:{request.url.port}"
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "workers_target": 64,
                        "workers_total": 64,
                        "workers_idle": 0,
                        "slots_per_worker": 8,
                    },
                )
            if request.url.path == "/sessions/open":
                calls.append((host, request.headers.get("x-simpool-acquire-timeout-s")))
                # Round 1: both hosts cohort-busy; Round 2: host-b drains and accepts.
                if len(calls) <= 2 or host == "http://host-a:28563":
                    return httpx.Response(
                        503,
                        json={
                            "detail": "SimPoolManager(robodojo) cohort busy: no idle worker or matching cohort"
                        },
                    )
                return httpx.Response(200, json={"session_id": "cohort-ok-b"})
            return httpx.Response(200, json={"closed": True})

    router = SimPoolRouter(
        environment="robodojo",
        backends=["http://host-a:28563", "http://host-b:28563"],
        failover_cooldown_s=30.0,
        cohort_acquire_timeout_s=0.5,
        cohort_retry_sleep_s=0.02,
    )

    async def _run() -> None:
        router._client = httpx.AsyncClient(transport=_CohortBusyTransport())
        try:
            await router.health()
            opened = await router.open_session(
                {
                    "task": {
                        "environment": "robodojo",
                        "task_name": "build_tower",
                        "layout": 0,
                        "seed": 0,
                    }
                }
            )
            assert opened["session_id"] == "cohort-ok-b"
            assert len(calls) >= 3
            assert all(hdr == "0.5" for _, hdr in calls)
            # Cohort-busy probes must NOT cool down or mark healthy hosts unhealthy.
            assert router._failovers == 0
            assert not router._unhealthy
            assert router._cooldown_until["http://host-a:28563"] == 0.0
        finally:
            await router.shutdown()

    asyncio.run(_run())


def test_multi_slot_close_queues_bg_and_never_kills_on_lock_timeout() -> None:
    """Early-finishing multi-slot episode returns 200 immediately and never kills peers on lock wait."""
    import inspect
    import time
    from types import SimpleNamespace

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle
    from robots.rl.protocol.sim_client import SimPoolClient

    assert (
        inspect.signature(SimPoolClient.__init__).parameters["close_timeout_s"].default
        >= 120.0
    )

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            slots_per_worker=8,
            multi_slot_close_timeout_s=0.08,
        )
        assert mgr.multi_slot_close_timeout_s == pytest.approx(0.08)

        proc = SimpleNamespace(
            poll=lambda: None, pid=12345, kill=lambda: None, wait=lambda timeout=5: 0
        )
        writer = SimpleNamespace(close=lambda: None)
        worker = _WorkerHandle(
            worker_id=0,
            gpu=0,
            proc=proc,
            reader=None,  # type: ignore[arg-type]
            writer=writer,  # type: ignore[arg-type]
            slots_capacity=8,
            active_sessions={"s1", "s2"},
            active_task_key="robolab:t0:",
        )
        mgr._workers.add(worker)
        mgr._cohort_workers.add(worker)
        mgr._sessions["s1"] = worker
        mgr._sessions["s2"] = worker

        replaced: list[int] = []
        close_ops: list[dict] = []

        async def _fake_replace(handle):
            replaced.append(handle.worker_id)

        async def _fake_rpc(payload):
            async with worker.lock:
                close_ops.append(payload)
                return {"closed": True}

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]
        worker.rpc = _fake_rpc  # type: ignore[method-assign]

        try:
            # Hold worker.lock longer than multi_slot_close_timeout_s (0.08s) to simulate 7 busy slots.
            async with worker.lock:
                t0 = time.monotonic()
                res = await mgr.close_session("s1")
                elapsed = time.monotonic() - t0
                assert res == {"closed": True, "recycled": False, "queued": True}
                assert elapsed < 0.05
                assert "s1" not in mgr._sessions
                assert "s2" in mgr._sessions
                assert worker.pending_closes == 1
                assert worker.busy_slots == 2  # s2 active + s1 pending close
                # Wait past the 0.08s background timeout while lock is still held.
                await asyncio.sleep(0.15)
                assert worker.alive is True
                assert replaced == []
            # Wait for background task cleanup to settle.
            await asyncio.sleep(0.02)
            assert worker.alive is True
            assert replaced == []
            assert worker.pending_closes == 0
            assert worker.busy_slots == 1  # only s2 remains

            # Now close s2 with lock free: close RPC executes and drains worker back to _idle.
            res2 = await mgr.close_session("s2")
            assert res2["queued"] is True
            await asyncio.sleep(0.05)
            assert any(op == {"op": "close", "session_id": "s2"} for op in close_ops)
            assert worker.busy_slots == 0
            assert mgr._idle.qsize() == 1
            assert replaced == []
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_multi_slot_close_replaces_only_on_real_disconnect_or_exit() -> None:
    """Multi-slot background close replaces the worker when the process actually exits or disconnects."""
    from types import SimpleNamespace

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            slots_per_worker=8,
            multi_slot_close_timeout_s=5.0,
        )
        proc = SimpleNamespace(
            poll=lambda: None, pid=12346, kill=lambda: None, wait=lambda timeout=5: 0
        )
        writer = SimpleNamespace(close=lambda: None)
        worker = _WorkerHandle(
            worker_id=7,
            gpu=0,
            proc=proc,
            reader=None,  # type: ignore[arg-type]
            writer=writer,  # type: ignore[arg-type]
            slots_capacity=8,
            active_sessions={"s1", "s2"},
        )
        mgr._workers.add(worker)
        mgr._cohort_workers.add(worker)
        mgr._sessions["s1"] = worker
        mgr._sessions["s2"] = worker

        replaced: list[int] = []

        async def _fake_replace(handle):
            handle.replaced = True
            replaced.append(handle.worker_id)

        async def _broken_rpc(_payload):
            worker.alive = False
            raise ConnectionResetError("Connection lost")

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]
        worker.rpc = _broken_rpc  # type: ignore[method-assign]
        try:
            await mgr.close_session("s1")
            await asyncio.sleep(0.05)
            assert replaced == [7]
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_worker_rpc_cancel_during_lock_wait_preserves_alive(monkeypatch) -> None:
    """Cancelling _WorkerHandle.rpc() while waiting for lock must not flip alive=False; EOFError must."""
    from types import SimpleNamespace

    from robots.rl.pool import manager as mgr_mod
    from robots.rl.pool.manager import _WorkerHandle

    async def _run() -> None:
        proc = SimpleNamespace(
            poll=lambda: None, pid=12347, kill=lambda: None, wait=lambda timeout=5: 0
        )
        writer = SimpleNamespace(close=lambda: None)
        worker = _WorkerHandle(
            worker_id=0,
            gpu=0,
            proc=proc,
            reader=None,  # type: ignore[arg-type]
            writer=writer,  # type: ignore[arg-type]
            slots_capacity=8,
        )

        # 1. Cancel while waiting on worker.lock -> alive stays True!
        async with worker.lock:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(worker.rpc({"op": "close"}), timeout=0.03)
        assert worker.alive is True

        # 2. EOFError during actual send/recv -> alive becomes False!
        async def _noop_send(_w, _p):
            return None

        async def _eof_recv(_r):
            raise EOFError("0 bytes read")

        monkeypatch.setattr(mgr_mod, "_async_send", _noop_send)
        monkeypatch.setattr(mgr_mod, "_async_recv", _eof_recv)
        with pytest.raises(EOFError):
            await worker.rpc({"op": "close"})
        assert worker.alive is False

    asyncio.run(_run())


def test_worker_close_unknown_session_id_does_not_wipe_sibling_slots() -> None:
    """Closing a failed-open/unknown session_id on a multi-slot worker must NOT wipe sibling live slots."""
    from types import SimpleNamespace

    from robots.rl.pool.worker import _ActiveSlot, _WorkerSessionHost

    closed_sids: list[str] = []
    closed_toolkits: list[str] = []

    host = object.__new__(_WorkerSessionHost)
    host.slots_per_worker = 8
    host._backend = SimpleNamespace(
        supports_multi_slot=True,
        close_slot=lambda _h, sid: closed_sids.append(sid),
        close_episode=lambda _h: closed_sids.append("__WHOLE_WORKER__"),
    )
    host._toolkit = None
    host._env = None
    host._daemon = None
    host._daemon_log_path = None
    host._sessions = {
        "live-1": _ActiveSlot(
            session_id="live-1",
            slot_id=0,
            env=SimpleNamespace(),
            toolkit=SimpleNamespace(close=lambda: closed_toolkits.append("live-1")),
        ),
        "live-2": _ActiveSlot(
            session_id="live-2",
            slot_id=1,
            env=SimpleNamespace(),
            toolkit=SimpleNamespace(close=lambda: closed_toolkits.append("live-2")),
        ),
    }

    # Closing an unknown/failed-open session_id must be a safe no-op leaving siblings untouched!
    res = host.close(session_id="failed-open-sid")
    assert res == {"closed": False, "active_slots": 2}
    assert set(host._sessions.keys()) == {"live-1", "live-2"}
    assert closed_sids == []
    assert closed_toolkits == []

    # Closing a real sibling only closes that one slot.
    res2 = host.close(session_id="live-1")
    assert res2 == {"closed": True, "active_slots": 1}
    assert set(host._sessions.keys()) == {"live-2"}
    assert closed_sids == ["live-1"]
    assert closed_toolkits == ["live-1"]

    # Closing with session_id=None still cleanly tears down remaining slots.
    host.close(session_id=None)
    assert host._sessions == {}
    assert closed_sids == ["live-1", "live-2", "__WHOLE_WORKER__"]


def test_multi_slot_close_exhausted_timeout_marks_post_drain_recycle() -> None:
    """If all bg-close retries time out, live peers stay intact, and worker recycles once drained."""
    from types import SimpleNamespace

    from robots.rl.pool.manager import SimPoolManager, _WorkerHandle

    async def _run() -> None:
        mgr = SimPoolManager(
            environment="robolab",
            gpus=[0],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            slots_per_worker=8,
            multi_slot_close_timeout_s=0.04,
        )
        proc = SimpleNamespace(
            poll=lambda: None, pid=12349, kill=lambda: None, wait=lambda timeout=5: 0
        )
        writer = SimpleNamespace(close=lambda: None)
        worker = _WorkerHandle(
            worker_id=9,
            gpu=0,
            proc=proc,
            reader=None,  # type: ignore[arg-type]
            writer=writer,  # type: ignore[arg-type]
            slots_capacity=8,
            active_sessions={"s1", "s2"},
            active_task_key="robolab:taskA:",
        )
        mgr._workers.add(worker)
        mgr._cohort_workers.add(worker)
        mgr._sessions["s1"] = worker
        mgr._sessions["s2"] = worker
        replaced: list[int] = []

        async def _fake_replace(handle: _WorkerHandle) -> None:
            handle.replaced = True
            replaced.append(handle.worker_id)

        async def _fake_rpc(payload):
            async with worker.lock:
                return {"closed": True}

        mgr._replace_worker = _fake_replace  # type: ignore[method-assign]
        worker.rpc = _fake_rpc  # type: ignore[method-assign]
        try:
            # Hold lock longer than 3 * 0.04s = 0.12s so all 3 bg-close attempts time out.
            async with worker.lock:
                await mgr.close_session("s1")
                await asyncio.sleep(0.20)
                assert worker.alive is True
                assert worker.needs_recycle is True
                assert replaced == []  # s2 is still alive -> MUST NOT kill yet!
            # Once s2 closes and drains worker (busy_slots == 0), worker safely recycles instead of returning to _idle.
            await mgr.close_session("s2")
            await asyncio.sleep(0.05)
            assert replaced == [9]
            assert mgr._idle.qsize() == 0
        finally:
            await mgr.shutdown()

    asyncio.run(_run())
