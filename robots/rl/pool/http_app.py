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

"""Shared FastAPI HTTP application builders for SimPoolManager and SimPoolRouter."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, PositiveInt

from robots.rl.envs.registry import get_env_spec
from robots.rl.pool.manager import SimPoolManager
from robots.rl.pool.router import SimPoolRouter, _wants_binary
from robots.rl.pool.vram import SimPoolCapacityError
from robots.rl.pool.worker import WorkerInfrastructureError
from robots.rl.protocol.wire import (
    BINARY_EXECUTE_MEDIA_TYPE,
    pack_execute_batch_response,
    pack_execute_response,
)


class OpenRequest(BaseModel):
    task: dict[str, Any]
    cohort_id: str | None = None
    max_episode_steps: int = 10000
    image_size: int | None = None
    max_actions_per_call: PositiveInt | None = 4
    max_parallel_read_calls: PositiveInt = 1
    native_image_size: bool = False
    reasoning: bool = True
    include_jaw_mm: bool = False
    record_artifacts: bool = False
    output_dir: str | None = None
    sim2real: dict[str, Any] | None = None
    sim2real_group_seed: int | str | None = None


def _open_payload(req: OpenRequest, environment: str) -> dict[str, Any]:
    payload = req.model_dump()
    if (
        environment == "robopaint"
        and "max_actions_per_call" not in req.model_fields_set
    ):
        payload["max_actions_per_call"] = None
    return payload


class ExecuteRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = {}
    finalize: bool = False


class ExecuteBatchRequest(BaseModel):
    calls: list[ExecuteRequest]


def _encode_image_response(result: dict[str, Any], accept: str) -> Any:
    images: list[bytes] = result.pop("images", [])
    if _wants_binary(accept):
        return Response(
            content=pack_execute_response(result, images),
            media_type=BINARY_EXECUTE_MEDIA_TYPE,
        )
    result["images_b64"] = [base64.b64encode(img).decode("ascii") for img in images]
    return result


def _encode_batch_image_response(results: list[dict[str, Any]], accept: str) -> Any:
    images_per_call: list[list[bytes]] = [r.pop("images", []) for r in results]
    if _wants_binary(accept):
        return Response(
            content=pack_execute_batch_response(results, images_per_call),
            media_type=BINARY_EXECUTE_MEDIA_TYPE,
        )
    for res, imgs in zip(results, images_per_call, strict=True):
        res["images_b64"] = [base64.b64encode(img).decode("ascii") for img in imgs]
    return {"results": results}


def _worker_error(exc: WorkerInfrastructureError) -> HTTPException:
    return HTTPException(status_code=503 if exc.retryable else 422, detail=exc.detail)


def _capacity_error(exc: SimPoolCapacityError, environment: str) -> HTTPException:
    detail = str(exc)
    if environment == "robopaint":
        return HTTPException(
            status_code=503,
            detail={"kind": "sim_pool_capacity", "message": detail, "retryable": True},
        )
    return HTTPException(status_code=503, detail=detail)


def _register_common_routes(
    app: FastAPI,
    *,
    health_fn,
    close_cohort_fn,
    close_session_fn,
    close_all_sessions_fn,
    sleep_fn,
    wake_fn,
) -> None:
    @app.get("/health")
    async def health():
        return await health_fn()

    @app.post("/cohorts/{cohort_id}/close")
    async def close_cohort(cohort_id: str):
        return await close_cohort_fn(cohort_id)

    @app.post("/sessions/close_all")
    async def close_all_sessions():
        return await close_all_sessions_fn()

    @app.post("/sessions/{session_id}/close")
    async def close_session(session_id: str):
        return await close_session_fn(session_id)

    @app.post("/pool/sleep")
    async def pool_sleep():
        return await sleep_fn()

    @app.post("/pool/wake")
    async def pool_wake():
        return await wake_fn()


def create_app(manager: SimPoolManager) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            await manager.start()
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title=f"RPent SimPool ({manager.environment})", lifespan=lifespan)

    async def _health():
        return manager.health()

    _register_common_routes(
        app,
        health_fn=_health,
        close_cohort_fn=lambda cid: manager.close_cohort(cid),
        close_session_fn=lambda sid: manager.close_session(sid),
        close_all_sessions_fn=lambda: manager.close_all_sessions(),
        sleep_fn=lambda: manager.sleep(),
        wake_fn=lambda: manager.wake(),
    )

    @app.post("/sessions/open")
    async def open_session(req: OpenRequest, request: Request):
        acquire_timeout_s: float | None = None
        raw_timeout = request.headers.get("x-simpool-acquire-timeout-s")
        if raw_timeout:
            try:
                parsed = float(raw_timeout)
                if parsed > 0:
                    acquire_timeout_s = parsed
            except ValueError:
                pass
        try:
            result = await manager.open_session(
                _open_payload(req, manager.environment),
                is_disconnected=request.is_disconnected,
                acquire_timeout_s=acquire_timeout_s,
            )
        except asyncio.CancelledError:
            raise HTTPException(status_code=499, detail="Client disconnected")
        except WorkerInfrastructureError as exc:
            raise _worker_error(exc) from exc
        except SimPoolCapacityError as exc:
            raise _capacity_error(exc, manager.environment) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _encode_image_response(result, request.headers.get("accept", ""))

    @app.post("/sessions/{session_id}/execute")
    async def execute(session_id: str, req: ExecuteRequest, request: Request):
        if req.finalize and (
            not get_env_spec(manager.environment).finalize_on_exit
            or req.name != "finish"
            or req.arguments
        ):
            raise HTTPException(
                status_code=422, detail="Invalid evaluator finish request"
            )
        try:
            if req.finalize:
                result = await manager.execute(
                    session_id, req.name, req.arguments, finalize=True
                )
            else:
                result = await manager.execute(session_id, req.name, req.arguments)
        except asyncio.CancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except WorkerInfrastructureError as exc:
            raise _worker_error(exc) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SimPoolCapacityError as exc:
            raise _capacity_error(exc, manager.environment) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _encode_image_response(result, request.headers.get("accept", ""))

    @app.post("/sessions/{session_id}/execute_batch")
    async def execute_batch(
        session_id: str, req: ExecuteBatchRequest, request: Request
    ):
        if not 1 <= len(req.calls) <= 16:
            raise HTTPException(
                status_code=422,
                detail="execute_batch requires between 1 and 16 calls",
            )
        if any(c.finalize for c in req.calls):
            raise HTTPException(
                status_code=422,
                detail="execute_batch does not allow finalize=True",
            )
        try:
            results = await manager.execute_batch(
                session_id,
                [{"name": c.name, "arguments": c.arguments} for c in req.calls],
            )
        except asyncio.CancelledError as exc:
            raise HTTPException(status_code=499, detail=str(exc)) from exc
        except WorkerInfrastructureError as exc:
            raise _worker_error(exc) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SimPoolCapacityError as exc:
            raise _capacity_error(exc, manager.environment) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _encode_batch_image_response(results, request.headers.get("accept", ""))

    return app


def create_router_app(router: SimPoolRouter) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await router.start()
        try:
            yield
        finally:
            await router.shutdown()

    app = FastAPI(
        title=f"RPent SimPoolRouter ({router.environment})", lifespan=lifespan
    )

    _register_common_routes(
        app,
        health_fn=router.health,
        close_cohort_fn=router.close_cohort,
        close_session_fn=router.close_session,
        close_all_sessions_fn=router.close_all_sessions,
        sleep_fn=lambda: router.lifecycle("sleep"),
        wake_fn=lambda: router.lifecycle("wake"),
    )

    @app.post("/sessions/open")
    async def open_session(req: OpenRequest, request: Request):
        try:
            return await router.open_session(
                _open_payload(req, router.environment),
                is_disconnected=request.is_disconnected,
                accept=request.headers.get("accept", ""),
            )
        except HTTPException as exc:
            # The router wraps the upstream response body as exception detail.
            if isinstance(exc.detail, str):
                try:
                    upstream = json.loads(exc.detail)
                except ValueError:
                    pass
                else:
                    detail = (
                        upstream.get("detail") if isinstance(upstream, dict) else None
                    )
                    if isinstance(detail, dict) and isinstance(
                        detail.get("retryable"), bool
                    ):
                        raise HTTPException(exc.status_code, detail=detail) from exc
            raise

    @app.post("/sessions/{session_id}/execute")
    async def execute(session_id: str, request: Request):
        # Raw-bytes passthrough preserves zero-copy routing without JSON decode/re-encode.
        raw_body = await request.body()
        accept = request.headers.get("accept", "")
        try:
            status_code, content, media_type = await router.execute(
                session_id, raw_body, accept
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=content, status_code=status_code, media_type=media_type)

    @app.post("/sessions/{session_id}/execute_batch")
    async def execute_batch(session_id: str, request: Request):
        raw_body = await request.body()
        accept = request.headers.get("accept", "")
        try:
            status_code, content, media_type = await router.execute_batch(
                session_id, raw_body, accept
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=content, status_code=status_code, media_type=media_type)

    return app
