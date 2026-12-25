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

"""Multi-node async SimPoolRouter with Layer 2 cross-host failover & zero-Base64 passthrough."""

from __future__ import annotations

import asyncio
import base64
import random
import time
from collections.abc import Sequence
from typing import Any

import httpx
from fastapi import HTTPException, Response

from robots.rl.pool.vram import _is_retryable_open_http_error
from robots.rl.protocol.wire import (
    BINARY_EXECUTE_MEDIA_TYPE,
    pack_execute_response,
    peek_execute_meta,
    unpack_execute_response,
)
from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")

_COHORT_ACQUIRE_HEADER = "X-SimPool-Acquire-Timeout-S"


def _wants_binary(accept: str) -> bool:
    return BINARY_EXECUTE_MEDIA_TYPE in accept or "application/octet-stream" in accept


def _is_cohort_busy_503(status_code: int, detail: str) -> bool:
    if status_code != 503:
        return False
    low = detail.lower()
    return "cohort busy:" in low or "per-case cap busy:" in low


class SimPoolRouter:
    """Load-balance sessions across multiple remote SimPoolManager HTTP backends."""

    def __init__(
        self,
        *,
        environment: str,
        backends: Sequence[str],
        request_timeout_s: float = 1800.0,
        failover_cooldown_s: float = 10.0,
        cohort_acquire_timeout_s: float = 2.0,
        cohort_retry_sleep_s: float = 2.0,
    ) -> None:
        if not backends:
            raise ValueError("SimPoolRouter requires at least one backend URL")
        self.environment = environment
        self.backends = [url.rstrip("/") for url in backends]
        self.request_timeout_s = request_timeout_s
        self.failover_cooldown_s = max(0.0, float(failover_cooldown_s))
        self.cohort_acquire_timeout_s = max(0.0, float(cohort_acquire_timeout_s))
        self.cohort_retry_sleep_s = max(0.0, float(cohort_retry_sleep_s))
        self._client: Any = None
        self._capacity: dict[str, int] = dict.fromkeys(self.backends, 1)
        self._reserved: dict[str, int] = dict.fromkeys(self.backends, 0)
        self._cooldown_until: dict[str, float] = dict.fromkeys(self.backends, 0.0)
        self._unhealthy: set[str] = set()
        self._cohort_backends: set[str] = set()
        self._failovers = 0
        self._sessions: dict[str, tuple[str, str | None]] = {}

    async def start(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=30.0, read=self.request_timeout_s, write=120.0, pool=60.0
            ),
            limits=httpx.Limits(
                max_connections=2048,
                max_keepalive_connections=512,
                keepalive_expiry=30.0,
            ),
            trust_env=False,
        )
        await self._refresh_capacities()
        logger.info(
            "SimPoolRouter(%s) ready across %d backends: total_target=%d (%s)",
            self.environment,
            len(self.backends),
            sum(self._capacity.values()),
            self._capacity,
        )

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _refresh_capacities(self) -> list[dict[str, Any]]:
        assert self._client is not None

        async def _probe(url: str) -> dict[str, Any]:
            try:
                resp = await self._client.get(f"{url}/health", timeout=15.0)
                resp.raise_for_status()
                data = resp.json()
                target = int(data.get("workers_target", data.get("workers_total", 0)))
                if target > 0:
                    self._capacity[url] = target
                if (
                    int(data.get("slots_per_worker", 1)) > 1
                    or int(data.get("max_workers_per_case", 0)) > 0
                ):
                    self._cohort_backends.add(url)
                else:
                    self._cohort_backends.discard(url)
                if data.get("ok") and not data.get("sleeping"):
                    self._unhealthy.discard(url)
                else:
                    self._unhealthy.add(url)
                return {"url": url, **data}
            except Exception as exc:
                self._unhealthy.add(url)
                return {
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        return list(await asyncio.gather(*(_probe(url) for url in self.backends)))

    async def health(self) -> dict[str, Any]:
        rows = await self._refresh_capacities()
        ok = all(bool(r.get("ok")) for r in rows)
        return {
            "ok": ok,
            "environment": self.environment,
            "workers_target": sum(int(r.get("workers_target", 0)) for r in rows),
            "workers_total": sum(int(r.get("workers_total", 0)) for r in rows),
            "workers_idle": sum(int(r.get("workers_idle", 0)) for r in rows),
            "active_sessions": sum(int(r.get("active_sessions", 0)) for r in rows),
            "sleepable": any(bool(r.get("sleepable")) for r in rows),
            "sleeping": any(bool(r.get("sleeping")) for r in rows),
            "failovers": self._failovers,
            "backends": rows,
        }

    @staticmethod
    def _affinity_key(
        payload: dict[str, Any] | None, *, default_env: str = ""
    ) -> str | None:
        if not isinstance(payload, dict):
            return None
        task = payload.get("task")
        if not isinstance(task, dict):
            return None
        env = str(task.get("environment") or default_env or "")
        if env == "robouniverse":
            case = task.get("case") or task.get("task_name") or task.get("task")
            return f"robouniverse:{case}" if case else None
        name = task.get("task_name") or task.get("task")
        if name is None:
            return None
        parts = [str(task.get("suite") or ""), str(name)]
        if env == "robolab":
            from robots.robolab.episode_server import resolve_robolab_shoulder_camera

            shoulder = resolve_robolab_shoulder_camera(
                str(name),
                int(task.get("seed", 0)),
                shoulder_camera=task.get("shoulder_camera"),
                randomize_shoulder_camera=bool(
                    task.get("randomize_shoulder_camera", False)
                ),
            )
            parts.append(f"cam={shoulder}")
        elif env == "robodojo":
            parts.append(str(task.get("env_cfg_type") or "arx_x5"))
            parts.append(f"l={task.get('layout', 0)}")
            parts.append(f"s={task.get('seed', 0)}")
            parts.append(f"r={int(bool(task.get('random', False)))}")
        elif env == "robotwin":
            parts.append(str(task.get("task_config") or "demo_randomized"))
        elif "layout" in task:
            parts.append(f"l={task['layout']}")
        return "|".join(parts)

    def _pick_backend(
        self,
        exclude: set[str] | None = None,
        *,
        payload: dict[str, Any] | None = None,
    ) -> str:
        now = time.monotonic()
        pool = (
            [u for u in self.backends if u not in exclude]
            if exclude
            else list(self.backends)
        )
        healthy = [u for u in pool if u not in self._unhealthy]
        candidates = healthy or pool

        # Soft task-affinity preference for Cohort multi-slot packing (e.g. IsaacSim)
        # and retained single-slot warm runtime reuse (RoboUniverse / PEAR RoboLab).
        preferred: str | None = None
        if len(self.backends) > 1 and (
            self._cohort_backends or self.environment in {"robouniverse", "robolab"}
        ):
            aff = self._affinity_key(payload, default_env=self.environment)
            if aff is not None:
                import hashlib

                idx = int(
                    hashlib.blake2b(aff.encode(), digest_size=4).hexdigest(), 16
                ) % len(self.backends)
                cand = self.backends[idx]
                if (
                    cand in candidates
                    and now >= self._cooldown_until.get(cand, 0.0)
                    and self._reserved.get(cand, 0)
                    < max(self._capacity.get(cand, 1), 1)
                ):
                    preferred = cand

        def _key(url: str) -> tuple[int, int, int, float, int]:
            in_cooldown = 1 if now < self._cooldown_until.get(url, 0.0) else 0
            cap = max(self._capacity.get(url, 1), 1)
            res = self._reserved.get(url, 0)
            full = 1 if res >= cap else 0
            non_pref = 0 if url == preferred else 1
            return (in_cooldown, full, non_pref, res / cap, res)

        return min(candidates, key=_key)

    async def open_session(
        self, payload: dict[str, Any], *, is_disconnected=None, accept: str = ""
    ) -> Any:
        assert self._client is not None
        open_started = time.monotonic()
        tried: set[str] = set()
        cohort_busy_backends: set[str] = set()
        last_exc: HTTPException | None = None

        while True:
            while len(tried) < len(self.backends):
                backend = self._pick_backend(exclude=tried, payload=payload)
                tried.add(backend)
                self._reserved[backend] += 1
                req_headers = {"Accept": BINARY_EXECUTE_MEDIA_TYPE}
                if (
                    len(self.backends) > 1
                    and (
                        backend in self._cohort_backends
                        or self.environment in {"robouniverse", "robolab"}
                    )
                    and self.cohort_acquire_timeout_s > 0.0
                ):
                    req_headers[_COHORT_ACQUIRE_HEADER] = str(
                        self.cohort_acquire_timeout_s
                    )
                pending = asyncio.create_task(
                    self._client.post(
                        f"{backend}/sessions/open",
                        json=payload,
                        headers=req_headers,
                    )
                )
                failover_reason: str | None = None
                mark_unhealthy = False
                is_cohort_busy = False
                try:
                    try:
                        while is_disconnected is not None and not pending.done():
                            await asyncio.wait({pending}, timeout=0.25)
                            if (
                                not pending.done()
                                and await is_disconnected()
                                and not pending.done()
                            ):
                                raise HTTPException(
                                    499, "Client disconnected during open"
                                )
                        resp = await pending
                    except httpx.TransportError as exc:
                        logger.warning(
                            "SimPoolRouter(%s) transport error opening session on %s: %s",
                            self.environment,
                            backend,
                            exc,
                        )
                        last_exc = HTTPException(
                            status_code=503,
                            detail=f"Backend {backend} transport error on open: {exc}",
                        )
                        failover_reason = f"transport error: {exc}"
                        mark_unhealthy = True
                    else:
                        if resp.status_code >= 400:
                            if _is_cohort_busy_503(resp.status_code, resp.text):
                                last_exc = HTTPException(
                                    status_code=resp.status_code, detail=resp.text
                                )
                                is_cohort_busy = True
                                cohort_busy_backends.add(backend)
                            elif _is_retryable_open_http_error(
                                resp.status_code, resp.text
                            ):
                                last_exc = HTTPException(
                                    status_code=resp.status_code, detail=resp.text
                                )
                                failover_reason = f"HTTP {resp.status_code}"
                            else:
                                raise HTTPException(
                                    status_code=resp.status_code, detail=resp.text
                                )
                        else:
                            self._unhealthy.discard(backend)
                            is_binary = BINARY_EXECUTE_MEDIA_TYPE in resp.headers.get(
                                "content-type", ""
                            )
                            meta = (
                                peek_execute_meta(resp.content)
                                if is_binary
                                else resp.json()
                            )
                            sid = str(meta["session_id"])
                            if is_disconnected is not None and await is_disconnected():
                                await self._client.post(
                                    f"{backend}/sessions/{sid}/close", json={}
                                )
                                raise HTTPException(
                                    499, "Client disconnected during open"
                                )
                            self._sessions[sid] = (backend, payload.get("cohort_id"))
                            if is_binary:
                                if _wants_binary(accept):
                                    return Response(
                                        content=resp.content,
                                        status_code=resp.status_code,
                                        media_type=BINARY_EXECUTE_MEDIA_TYPE,
                                    )
                                unpacked_meta, images = unpack_execute_response(
                                    resp.content
                                )
                                unpacked_meta["images_b64"] = [
                                    base64.b64encode(img).decode("ascii")
                                    for img in images
                                ]
                                return unpacked_meta
                            if _wants_binary(accept):
                                images = [
                                    base64.b64decode(b64)
                                    for b64 in meta.pop("images_b64", [])
                                ]
                                return Response(
                                    content=pack_execute_response(meta, images),
                                    status_code=resp.status_code,
                                    media_type=BINARY_EXECUTE_MEDIA_TYPE,
                                )
                            return meta
                except BaseException:
                    self._reserved[backend] = max(0, self._reserved[backend] - 1)
                    raise
                finally:
                    if not pending.done():
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)

                # Retryable backend failure or cohort-busy probe: release reservation.
                self._reserved[backend] = max(0, self._reserved[backend] - 1)
                if is_cohort_busy:
                    continue
                if mark_unhealthy:
                    self._unhealthy.add(backend)
                if self.failover_cooldown_s > 0.0:
                    self._cooldown_until[backend] = (
                        time.monotonic() + self.failover_cooldown_s
                    )
                if len(tried) < len(self.backends):
                    self._failovers += 1
                    logger.warning(
                        "SimPoolRouter(%s) failing over open from %s (%s) to another backend",
                        self.environment,
                        backend,
                        failover_reason,
                    )
                    continue
                break

            # If at least one healthy backend reported cohort-busy (all workers
            # currently pinned by other tasks), wait briefly and re-probe across
            # all backends so we catch the first worker drain on ANY host.
            remaining_s = (
                self.request_timeout_s - (time.monotonic() - open_started) - 5.0
            )
            if cohort_busy_backends and remaining_s > 0.0:
                sleep_s = (
                    min(
                        remaining_s,
                        self.cohort_retry_sleep_s * random.uniform(0.8, 1.2),
                    )
                    if self.cohort_retry_sleep_s > 0.0
                    else 0.0
                )
                deadline = time.monotonic() + sleep_s
                while time.monotonic() < deadline:
                    if is_disconnected is not None and await is_disconnected():
                        raise HTTPException(499, "Client disconnected during open")
                    await asyncio.sleep(
                        min(0.25, max(0.0, deadline - time.monotonic()))
                    )
                tried.clear()
                cohort_busy_backends.clear()
                continue

            assert last_exc is not None
            raise last_exc

    async def execute(
        self, session_id: str, raw_body: bytes, accept: str
    ) -> tuple[int, bytes, str]:
        assert self._client is not None
        entry = self._sessions.get(session_id)
        if entry is None:
            raise KeyError(f"Unknown session {session_id}")
        backend, _ = entry
        headers = {"Content-Type": "application/json"}
        if accept:
            headers["Accept"] = accept
        try:
            resp = await self._client.post(
                f"{backend}/sessions/{session_id}/execute",
                content=raw_body,
                headers=headers,
            )
        except httpx.TransportError as exc:
            logger.warning(
                "SimPoolRouter(%s) transport error executing session %s on %s: %s",
                self.environment,
                session_id,
                backend,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Backend {backend} transport error on execute: {exc}",
            ) from exc
        media_type = resp.headers.get("content-type", "application/json")
        return resp.status_code, resp.content, media_type

    async def execute_batch(
        self, session_id: str, raw_body: bytes, accept: str
    ) -> tuple[int, bytes, str]:
        assert self._client is not None
        entry = self._sessions.get(session_id)
        if entry is None:
            raise KeyError(f"Unknown session {session_id}")
        backend, _ = entry
        headers = {"Content-Type": "application/json"}
        if accept:
            headers["Accept"] = accept
        try:
            resp = await self._client.post(
                f"{backend}/sessions/{session_id}/execute_batch",
                content=raw_body,
                headers=headers,
            )
        except httpx.TransportError as exc:
            logger.warning(
                "SimPoolRouter(%s) transport error execute_batch session %s on %s: %s",
                self.environment,
                session_id,
                backend,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Backend {backend} transport error on execute_batch: {exc}",
            ) from exc
        media_type = resp.headers.get("content-type", "application/json")
        return resp.status_code, resp.content, media_type

    async def close_session(self, session_id: str) -> dict[str, Any]:
        assert self._client is not None
        entry = self._sessions.pop(session_id, None)
        if entry is None:
            return {"closed": False, "already_closed": True}
        backend, _ = entry
        self._reserved[backend] = max(0, self._reserved[backend] - 1)
        try:
            resp = await self._client.post(
                f"{backend}/sessions/{session_id}/close", json={}, timeout=120.0
            )
        except httpx.TransportError as exc:
            logger.warning(
                "SimPoolRouter(%s) transport error closing session %s on %s: %s",
                self.environment,
                session_id,
                backend,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Backend {backend} transport error on close: {exc}",
            ) from exc
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()

    async def close_cohort(self, cohort_id: str) -> dict[str, Any]:
        assert self._client is not None
        for sid, (backend, cid) in list(self._sessions.items()):
            if cid == cohort_id:
                self._sessions.pop(sid, None)
                self._reserved[backend] = max(0, self._reserved[backend] - 1)

        async def _close(url: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{url}/cohorts/{cohort_id}/close", json={}, timeout=120.0
            )
            resp.raise_for_status()
            return resp.json()

        results = await asyncio.gather(
            *(_close(url) for url in self.backends), return_exceptions=True
        )
        closed = sum(int(r.get("closed", 0)) for r in results if isinstance(r, dict))
        return {"cohort_id": cohort_id, "closed": closed}

    async def close_all_sessions(self) -> dict[str, Any]:
        """Close all open sessions across every backend and clear router reservations."""
        assert self._client is not None
        self._sessions.clear()
        for url in self.backends:
            self._reserved[url] = 0

        async def _close_backend(url: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{url}/sessions/close_all", json={}, timeout=180.0
            )
            resp.raise_for_status()
            return {"url": url, **resp.json()}

        rows = list(
            await asyncio.gather(*(_close_backend(url) for url in self.backends))
        )
        health = await self.health()
        return {
            "closed": sum(int(r.get("closed", 0)) for r in rows),
            **health,
        }

    async def lifecycle(self, action: str) -> dict[str, Any]:
        assert self._client is not None
        assert action in ("sleep", "wake")
        timeout_s = 600.0 if action == "wake" else 120.0
        if action == "sleep":
            self._sessions.clear()
            for url in self.backends:
                self._reserved[url] = 0

        async def _call(url: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{url}/pool/{action}", json={}, timeout=timeout_s
            )
            resp.raise_for_status()
            return {"url": url, **resp.json()}

        rows = list(await asyncio.gather(*(_call(url) for url in self.backends)))
        for row in rows:
            target = int(row.get("workers_target", 0))
            if target > 0:
                self._capacity[row["url"]] = target
        return {
            "ok": all(bool(r.get("ok")) for r in rows),
            "action": action,
            "environment": self.environment,
            "workers_target": sum(int(r.get("workers_target", 0)) for r in rows),
            "workers_total": sum(int(r.get("workers_total", 0)) for r in rows),
            "workers_idle": sum(int(r.get("workers_idle", 0)) for r in rows),
            "active_sessions": sum(int(r.get("active_sessions", 0)) for r in rows),
            "sleeping": any(bool(r.get("sleeping")) for r in rows),
            "backends": rows,
        }
