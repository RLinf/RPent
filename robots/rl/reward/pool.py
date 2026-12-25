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

"""Lightweight async load-balancing pool over shared-GPU RoboPaint reward backends."""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from robots.rl.envs.robopaint import RoboPaintError
from robots.rl.reward.client import validate_score_response
from robots.rl.reward.server import _read_png
from rpent.utils.logging import get_logger

logger = get_logger("robopaint_reward_pool")


def create_pool_app(
    backends: Sequence[str],
    *,
    max_pending: int = 512,
    failover_cooldown_s: float = 5.0,
    backend_timeout_s: float = 60.0,
    client_factory: Any = None,
) -> FastAPI:
    """Create a least-inflight HTTP proxy distributing /score across GPU reward servers."""
    urls = [u.rstrip("/") for u in backends if u and u.strip()]
    if not urls:
        raise ValueError("RoboPaintRewardPool requires at least one backend URL")
    if max_pending < 1:
        raise ValueError("max_pending must be >= 1")

    inflight: dict[str, int] = dict.fromkeys(urls, 0)
    cooldown_until: dict[str, float] = dict.fromkeys(urls, 0.0)
    rr_cursor = 0
    pending_total = 0
    scores_completed = 0
    failovers = 0
    client_box: dict[str, httpx.AsyncClient | None] = {"client": None}

    def _get_client() -> httpx.AsyncClient:
        cli = client_box["client"]
        if cli is None:
            if client_factory is not None:
                cli = client_factory()
            else:
                cli = httpx.AsyncClient(
                    trust_env=False,
                    timeout=httpx.Timeout(
                        connect=10.0,
                        read=backend_timeout_s,
                        write=30.0,
                        pool=30.0,
                    ),
                    limits=httpx.Limits(
                        max_connections=max(64, max_pending),
                        max_keepalive_connections=max(32, len(urls) * 8),
                    ),
                )
            client_box["client"] = cli
        return cli

    def _pick_backend(exclude: set[str]) -> str | None:
        nonlocal rr_cursor
        remaining = [u for u in urls if u not in exclude]
        if not remaining:
            return None
        now = time.monotonic()
        n = len(urls)
        start = rr_cursor % n
        rr_cursor = (rr_cursor + 1) % n
        order = {u: (idx - start) % n for idx, u in enumerate(urls)}
        return min(
            remaining,
            key=lambda u: (
                1 if now < cooldown_until[u] else 0,
                inflight[u],
                order[u],
            ),
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_client()
        try:
            yield
        finally:
            cli = client_box["client"]
            client_box["client"] = None
            if cli is not None:
                await cli.aclose()

    app = FastAPI(title="RPent RoboPaint Reward Pool", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        cli = _get_client()

        async def _probe(url: str) -> dict[str, Any]:
            try:
                resp = await cli.get(f"{url}/health", timeout=5.0)
                resp.raise_for_status()
                return {"url": url, **resp.json()}
            except Exception as exc:
                return {
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        rows = list(await asyncio.gather(*(_probe(u) for u in urls)))
        healthy = [r for r in rows if r.get("ok")]
        versions = {
            str(r["scorer_version"]) for r in healthy if r.get("scorer_version")
        }
        return {
            "ok": bool(healthy),
            "scorer_version": next(iter(versions)) if len(versions) == 1 else None,
            "active": sum(int(r.get("active", 0)) for r in healthy),
            "queued": sum(int(r.get("queued", 0)) for r in healthy),
            "pending_proxy": pending_total,
            "scores_completed": scores_completed,
            "failovers": failovers,
            "backends_total": len(urls),
            "backends_healthy": len(healthy),
            "backends": rows,
        }

    @app.post("/score")
    async def score(
        canvas: Annotated[UploadFile, File()],
        reference: Annotated[UploadFile, File()],
        subject_mask: Annotated[UploadFile | None, File()] = None,
        stage: Annotated[int | None, Form(ge=1, le=3)] = None,
    ) -> dict[str, Any]:
        nonlocal pending_total, scores_completed, failovers
        if pending_total >= max_pending:
            err = RoboPaintError(
                "scorer_overloaded",
                "Reward pool queue is full",
                retryable=True,
            )
            raise HTTPException(503, detail=err.as_dict())

        pending_total += 1
        try:
            canvas_bytes = await _read_png(canvas, "canvas")
            reference_bytes = await _read_png(reference, "reference")
            mask_bytes = (
                None
                if subject_mask is None
                else await _read_png(subject_mask, "subject_mask")
            )
            files: dict[str, tuple[str, bytes, str]] = {
                "canvas": ("canvas.png", canvas_bytes, "image/png"),
                "reference": ("reference.png", reference_bytes, "image/png"),
            }
            if mask_bytes is not None:
                files["subject_mask"] = ("subject_mask.png", mask_bytes, "image/png")
            form = {} if stage is None else {"stage": str(stage)}

            cli = _get_client()
            tried: set[str] = set()
            last_exc: RoboPaintError | None = None
            while True:
                backend = _pick_backend(tried)
                if backend is None:
                    break
                tried.add(backend)
                inflight[backend] += 1
                try:
                    resp = await cli.post(f"{backend}/score", data=form, files=files)
                except httpx.TransportError as exc:
                    cooldown_until[backend] = time.monotonic() + failover_cooldown_s
                    failovers += 1
                    last_exc = RoboPaintError(
                        "scorer_transport",
                        f"Reward backend {backend} transport failed: {exc}",
                        retryable=True,
                    )
                    continue
                finally:
                    inflight[backend] = max(0, inflight[backend] - 1)

                if resp.status_code >= 400:
                    try:
                        payload = resp.json()
                    except ValueError:
                        payload = None
                    detail = (
                        payload.get("detail") if isinstance(payload, dict) else None
                    )
                    retryable = (
                        bool(detail["retryable"])
                        if isinstance(detail, dict)
                        and isinstance(detail.get("retryable"), bool)
                        else resp.status_code in (429, 502, 503, 504)
                    )
                    err = RoboPaintError(
                        str(detail.get("kind", "scorer_http"))
                        if isinstance(detail, dict)
                        else "scorer_http",
                        str(detail.get("message", detail))
                        if isinstance(detail, dict)
                        else f"Reward backend HTTP {resp.status_code}: {resp.text[:300]}",
                        retryable=retryable,
                    )
                    if retryable:
                        cooldown_until[backend] = time.monotonic() + min(
                            1.0, failover_cooldown_s
                        )
                        failovers += 1
                        last_exc = err
                        continue
                    raise HTTPException(422, detail=err.as_dict())

                try:
                    result = validate_score_response(resp.json())
                except ValueError as exc:
                    err = RoboPaintError(
                        "scorer_protocol",
                        "Reward backend returned malformed JSON",
                        retryable=False,
                    )
                    raise HTTPException(422, detail=err.as_dict()) from exc
                scores_completed += 1
                return result

            err = last_exc or RoboPaintError(
                "scorer_overloaded",
                "No healthy reward backends available",
                retryable=True,
            )
            raise HTTPException(503 if err.retryable else 422, detail=err.as_dict())
        except RoboPaintError as exc:
            raise HTTPException(
                503 if exc.retryable else 422, detail=exc.as_dict()
            ) from exc
        finally:
            pending_total = max(0, pending_total - 1)

    return app


def main() -> None:
    """Run the RoboPaint reward pool proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28569)
    parser.add_argument("--backends", nargs="+", required=True)
    parser.add_argument("--max-pending", type=int, default=512)
    parser.add_argument("--failover-cooldown-s", type=float, default=5.0)
    parser.add_argument("--backend-timeout-s", type=float, default=60.0)
    args = parser.parse_args()

    app = create_pool_app(
        args.backends,
        max_pending=args.max_pending,
        failover_cooldown_s=args.failover_cooldown_s,
        backend_timeout_s=args.backend_timeout_s,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
