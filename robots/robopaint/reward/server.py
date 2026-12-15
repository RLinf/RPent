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

"""Serve RoboPaint scoring on an explicitly assigned device."""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Protocol

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from robots.robopaint.contract import RoboPaintError
from robots.robopaint.reward.client import validate_score_response

_MAX_PNG_BYTES = 8 * 1024 * 1024


class _Scorer(Protocol):
    scorer_version: str

    def score(
        self,
        canvas: bytes,
        reference: bytes,
        subject_mask: bytes | None = None,
        *,
        stage: int | None = None,
    ) -> dict[str, Any]: ...


def _latency_summary(values: deque[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    return {
        "samples": len(ordered),
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1] if ordered else None,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
        "p99": ordered[math.ceil(0.99 * len(ordered)) - 1] if ordered else None,
    }


async def _read_png(upload: UploadFile, label: str) -> bytes:
    data = await upload.read(_MAX_PNG_BYTES + 1)
    if len(data) > _MAX_PNG_BYTES:
        raise RoboPaintError(
            "scorer_input", f"{label} exceeds {_MAX_PNG_BYTES} bytes", retryable=False
        )
    return data


def create_app(
    scorer: _Scorer,
    *,
    concurrency: int = 1,
    max_pending: int = 8,
    cuda_peak_bytes: Callable[[], dict[str, int]] | None = None,
    transient_errors: tuple[type[Exception], ...] = (),
) -> FastAPI:
    """Build a bounded binary-in, score-out service for a preloaded scorer."""
    if not 1 <= concurrency <= max_pending:
        raise ValueError("Reward service requires 1 <= concurrency <= max_pending")

    sem = asyncio.Semaphore(concurrency)
    jobs: set[asyncio.Task[dict[str, Any]]] = set()
    queue_s: deque[float] = deque(maxlen=2048)
    inference_s: deque[float] = deque(maxlen=2048)
    active = 0
    scores_completed = 0

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if jobs:
            await asyncio.gather(
                *(asyncio.shield(job) for job in tuple(jobs)), return_exceptions=True
            )

    app = FastAPI(title="RPent RoboPaint Reward", lifespan=lifespan)

    async def evaluate(
        queued_at: float,
        canvas: bytes,
        reference: bytes,
        subject_mask: bytes | None,
        stage: int | None,
    ) -> dict[str, Any]:
        nonlocal active, scores_completed
        async with sem:
            started = time.perf_counter()
            queue_s.append(started - queued_at)
            active += 1
            try:
                raw = await asyncio.to_thread(
                    scorer.score, canvas, reference, subject_mask, stage=stage
                )
                result = validate_score_response(raw)
                scores_completed += 1
                return result
            finally:
                inference_s.append(time.perf_counter() - started)
                active -= 1

    def forget_job(job: asyncio.Task[dict[str, Any]]) -> None:
        jobs.discard(job)
        if not job.cancelled():
            job.exception()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        response = {
            "ok": True,
            "scorer_version": scorer.scorer_version,
            "active": active,
            "queued": len(jobs) - active,
            "scores_completed": scores_completed,
            "queue_s": _latency_summary(queue_s),
            "inference_s": _latency_summary(inference_s),
        }
        if cuda_peak_bytes is not None:
            response["cuda_peak_bytes"] = cuda_peak_bytes()
        return response

    @app.post("/score")
    async def score(
        canvas: Annotated[UploadFile, File()],
        reference: Annotated[UploadFile, File()],
        subject_mask: Annotated[UploadFile | None, File()] = None,
        stage: Annotated[int | None, Form(ge=1, le=3)] = None,
    ) -> dict[str, Any]:
        try:
            if len(jobs) >= max_pending:
                raise RoboPaintError(
                    "scorer_overloaded", "Reward service queue is full", retryable=True
                )
            canvas_bytes = await _read_png(canvas, "canvas")
            reference_bytes = await _read_png(reference, "reference")
            mask_bytes = (
                None
                if subject_mask is None
                else await _read_png(subject_mask, "subject_mask")
            )
            if len(jobs) >= max_pending:
                raise RoboPaintError(
                    "scorer_overloaded", "Reward service queue is full", retryable=True
                )
            job = asyncio.create_task(
                evaluate(
                    time.perf_counter(),
                    canvas_bytes,
                    reference_bytes,
                    mask_bytes,
                    stage,
                )
            )
            jobs.add(job)
            job.add_done_callback(forget_job)
            return await asyncio.shield(job)
        except RoboPaintError as exc:
            raise HTTPException(
                503 if exc.retryable else 422, detail=exc.as_dict()
            ) from exc
        except transient_errors as exc:
            error = RoboPaintError("scorer_overloaded", str(exc), retryable=True)
            raise HTTPException(503, detail=error.as_dict()) from exc
        except ValueError as exc:
            error = RoboPaintError("scorer_input", str(exc), retryable=False)
            raise HTTPException(422, detail=error.as_dict()) from exc

    return app


def main() -> None:
    """Load the models once and start the reward HTTP endpoint."""
    from robots.robopaint.reward.robopaint_config import (
        SCORER_CONFIG,
        resolve_production_models,
    )
    from robots.robopaint.reward.robopaint_scorer import (
        DINO_MODEL,
        SIGLIP_MODEL,
    )
    from robots.robopaint.reward.robopaint_v41 import CandidateScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dino-model", default=DINO_MODEL)
    parser.add_argument("--siglip-model", default=SIGLIP_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-pending", type=int, default=256)
    args = parser.parse_args()

    try:
        dino_model, siglip_model = resolve_production_models(
            args.dino_model, args.siglip_model, local_files_only=args.local_files_only
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    scorer = CandidateScorer(
        device=args.device,
        dino_model=dino_model,
        siglip_model=siglip_model,
        local_files_only=True,
        config=SCORER_CONFIG,
    )

    cuda_peak_bytes = None
    transient_errors = ()
    if args.device.startswith("cuda"):
        import torch

        def cuda_peak_bytes() -> dict[str, int]:
            return {
                "allocated": torch.cuda.max_memory_allocated(args.device),
                "reserved": torch.cuda.max_memory_reserved(args.device),
            }

        transient_errors = (torch.OutOfMemoryError,)

    app = create_app(
        scorer,
        concurrency=args.concurrency,
        max_pending=args.max_pending,
        cuda_peak_bytes=cuda_peak_bytes,
        transient_errors=transient_errors,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
