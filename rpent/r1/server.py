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

"""Serve one tool-driven episode at a time on an assigned simulator."""

from __future__ import annotations

import asyncio
import base64
import math
import os
import secrets
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager, suppress
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from rpent.r1.scene import SceneCache
from rpent.r1.sim2real import stage3_seed
from rpent.r1.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    READONLY_MEASUREMENT_TOOLS,
)
from rpent.r1.wire import (
    BINARY_EXECUTE_MEDIA_TYPE,
    pack_execute_batch_response,
    pack_execute_response,
)
from rpent.tools import ToolResult
from rpent.utils.logging import get_logger


class OpenRequest(BaseModel):
    """Episode options. Deployment, output paths and device selection stay local."""

    model_config = ConfigDict(extra="forbid", strict=True)
    task: dict[str, Any]
    # Pool routing stays upstream. Only the deterministic seed reaches the robot.
    cohort_id: str | None = Field(default=None, exclude=True)
    sim2real_group_seed: int | str | None = Field(default=None, exclude=True)
    max_episode_steps: PositiveInt = 10000
    image_size: int | None = Field(
        default=None,
        gt=0,
        le=4096,
        description=(
            "Requested long edge in pixels. Some simulators treat 1024 as native. "
            "Use native_image_size to preserve the original resolution."
        ),
    )
    native_image_size: bool = False
    max_actions_per_call: PositiveInt | None = None
    max_parallel_read_calls: PositiveInt = DEFAULT_MAX_PARALLEL_READ_CALLS
    reasoning: bool = True
    include_jaw_mm: bool = False
    # Older clients send these two disabled fields even for in-memory runs.
    record_artifacts: Literal[False] = False
    output_dir: None = None


class ExecuteRequest(BaseModel):
    """One tool call or a private evaluator request."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    finalize: bool = False


class BatchRequest(BaseModel):
    """Independent measurements requested in one model reply."""

    model_config = ConfigDict(extra="forbid", strict=True)
    calls: list[ExecuteRequest] = Field(min_length=1)


def _encode(
    results: list[tuple[dict[str, Any], list[bytes]]], *, batch: bool, binary: bool
) -> Any:
    if binary:
        if batch:
            payload = pack_execute_batch_response(
                [meta for meta, _ in results], [imgs for _, imgs in results]
            )
        else:
            payload = pack_execute_response(*results[0])
        return Response(content=payload, media_type=BINARY_EXECUTE_MEDIA_TYPE)
    encoded = [
        {
            **meta,
            "images_b64": [base64.b64encode(image).decode("ascii") for image in images],
        }
        for meta, images in results
    ]
    return {"results": encoded} if batch else encoded[0]


class EpisodeService:
    """Own one native scene on one thread.

    Set RPENT_SIM2REAL_CONFIG=stage3 before startup to sample depth and camera
    perturbations per task group. Leave it unset for clean observations.
    """

    def __init__(
        self,
        robot: str,
        open_episode: Callable,
        *,
        timeout_s: float,
        options: dict[str, Any],
    ) -> None:
        self._timeout_s = timeout_s
        self._deadline = 0.0
        self.robot = robot
        self._open_episode = open_episode
        mode = os.environ.get("RPENT_SIM2REAL_CONFIG", "").strip().lower()
        if mode not in ("", "stage3"):
            raise ValueError("RPENT_SIM2REAL_CONFIG must be unset or stage3")
        self._stage3 = mode == "stage3"
        self._options = options
        self._active: str | None = None
        self._toolkit: Any = None
        self._stack = ExitStack()
        self._cache = SceneCache()
        self._read_limit = 1
        self._finalized = False

    def health(self) -> dict[str, Any]:
        """Report availability without consuming simulator capacity."""
        return {
            "environment": self.robot,
            "healthy": self._cache.healthy,
            "capacity": 1,
            "active_sessions": int(self._active is not None),
        }

    def _status(self) -> dict[str, Any]:
        kit = self._toolkit
        completion = kit.completion_result()
        terminal = {
            key: value
            for key, value in (completion or {}).items()
            if key not in ("status", "success", "truncated")
        }
        return {
            **terminal,
            "done": completion is not None,
            "success": bool(kit.solved()),
            "truncated": bool(kit.truncated),
            "progress_score": kit.progress(),
        }

    def open(self, req: OpenRequest, binary: bool, sid: str) -> Any:
        """Acquire one unoccupied instance or return a capacity error."""
        self.expire()
        if not self._cache.healthy:
            raise HTTPException(503, "Simulator needs a restart")
        if self._active is not None:
            raise HTTPException(429, "Simulator is occupied")
        if req.task.get("environment", self.robot) != self.robot:
            raise HTTPException(
                422, "Requested environment does not match this endpoint"
            )
        self._read_limit = req.max_parallel_read_calls
        options = req.model_dump(
            exclude={
                "task",
                "max_parallel_read_calls",
                "record_artifacts",
                "output_dir",
            }
        )
        if self._stage3:
            options["sim2real_seed"] = stage3_seed(
                self.robot, req.task, req.sim2real_group_seed
            )
        try:
            kit = self._stack.enter_context(
                self._open_episode(
                    req.task, cache=self._cache, **self._options, **options
                )
            )
            self._toolkit = kit
            system, user = kit.render_prompts(max_parallel_read_calls=self._read_limit)
            initial = kit.initial_observation()
            meta = {
                "session_id": sid,
                "environment": self.robot,
                "system_prompt": system,
                "user_message": user,
                "tools": kit.tool_schemas(),
                "argument_hints": kit.argument_hints,
                "max_parallel_read_calls": self._read_limit,
                "initial_observation": initial.to_text(),
                "image_cameras": [
                    item["camera"] for item in initial.data.get("images", [])
                ],
                "init_state_id": kit.init_state_id,
                **self._status(),
            }
            if kit.finalize_on_exit:
                meta["finalize_on_exit"] = True
            response = _encode([(meta, initial.images)], batch=False, binary=binary)
        except BaseException as exc:
            # Before entry, the scene context already owns cleanup. An invalid
            # request that never entered it must leave a warm scene alone.
            entered = self._toolkit is not None
            self._release(discard=entered)
            if not entered and isinstance(exc, (ValueError, KeyError)):
                raise HTTPException(422, str(exc)) from exc
            raise
        self._finalized = False
        self._active = sid
        self._deadline = time.monotonic() + self._timeout_s
        return response

    def _release(self, *, discard: bool = False) -> None:
        self._active = None
        self._toolkit = None
        try:
            self._stack.close()
            if discard:
                self._cache.discard()
        except BaseException:
            self._cache.healthy = False
            self._cache.close()
            raise

    def drop_session(self, sid: str) -> dict[str, Any]:
        """A late close must not release the next user's scene."""
        if self._active == sid:
            self._release()
        return {"ok": True, "session_id": sid}

    def discard(self, sid: str) -> None:
        """Release only the failed operation's scene, on its owning thread."""
        if self._active == sid:
            self._release(discard=True)

    def expired(self) -> bool:
        """Check the idle deadline without touching the native scene."""
        return self._active is not None and time.monotonic() > self._deadline

    def expire(self) -> None:
        """Reclaim an abandoned session between operations, never mid-action."""
        if self.expired():
            self._release()

    def close(self) -> None:
        """Release any active session and the warm scene."""
        try:
            self._release()
        finally:
            self._cache.close()

    def execute(
        self, sid: str, req: ExecuteRequest | BatchRequest, binary: bool
    ) -> Any:
        """Run one write or a group of read-only measurements."""
        self.expire()
        if self._active != sid:
            raise HTTPException(404, "Unknown or expired session")
        kit = self._toolkit
        batch = isinstance(req, BatchRequest)
        completion = kit.completion_result()
        if isinstance(req, ExecuteRequest) and req.finalize:
            if not kit.finalize_on_exit or req.name != "finish" or req.arguments:
                raise HTTPException(422, "Invalid evaluator request")
            # A step can grade the episode before the trainer asks for its verdict.
            if completion is not None and "verdict" in completion:
                results = [ToolResult(data=dict(completion))]
            elif self._finalized or (
                completion is not None
                and (not kit.truncated or kit.solved() or kit.infrastructure_error)
            ):
                raise HTTPException(409, "Episode has ended")
            else:
                self._finalized = True
                results = [kit.finalize_episode()]
        elif self._finalized or completion is not None:
            raise HTTPException(409, "Episode has ended")
        elif batch:
            if len(req.calls) > self._read_limit or any(
                c.finalize or c.name not in READONLY_MEASUREMENT_TOOLS
                for c in req.calls
            ):
                raise HTTPException(422, "Invalid measurement batch")
            results = kit.execute_readonly_batch(
                [(c.name, c.arguments) for c in req.calls]
            )
        else:
            results = [kit.execute_tool(req.name, req.arguments)]
        self._deadline = time.monotonic() + self._timeout_s
        if kit.infrastructure_error or any(r.execution_uncertain for r in results):
            self.discard(sid)
            raise HTTPException(
                503,
                detail={
                    "kind": "execution_uncertain",
                    "retryable": False,
                    "message": "Native action outcome unknown. Discard this episode.",
                },
            )
        # All receipts in a read-only batch describe the same native snapshot.
        status = self._status()
        receipts = []
        for result in results:
            # Server tracebacks are for local logs, never for the model.
            result.data.pop("traceback", None)
            meta = {
                "text": result.to_text(),
                **status,
                "infrastructure_error": None,
                "sam3_service_errors": list(kit.sam3_service_errors),
            }
            receipts.append((meta, result.images))
        return _encode(receipts, batch=batch, binary=binary)


def create_app(
    robot: str,
    open_episode: Callable,
    *,
    timeout_s: float = 600.0,
    executor: Executor | None = None,
    **options: Any,
) -> FastAPI:
    """Build an asynchronous HTTP interface with one simulator owner thread."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Session timeout must be positive")
    service = EpisodeService(robot, open_episode, timeout_s=timeout_s, options=options)
    # Offscreen renderers bind their GL context to the thread that creates it.
    # Put cleanup and idle expiry on that same thread, including on shutdown.
    owner = executor or ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="rpent-episode"
    )
    busy = asyncio.Lock()

    async def run(operation: Callable, *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(owner, operation, *args)

    async def sweep() -> None:
        while True:
            await asyncio.sleep(min(timeout_s / 2, 30))
            if busy.locked() or not service.expired():
                continue
            async with busy:
                try:
                    await run(service.expire)
                except Exception:
                    get_logger(__name__).exception("Failed to release idle scene")
                    return

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        sweeper = asyncio.create_task(sweep())
        try:
            yield
        finally:
            sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await sweeper
            try:
                await run(service.close)
            finally:
                if executor is None:
                    owner.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {**service.health(), "busy": busy.locked()}

    async def invoke(
        session_id: str,
        req: OpenRequest | ExecuteRequest | BatchRequest,
        request: Request,
    ) -> Any:
        opening = isinstance(req, OpenRequest)
        if busy.locked():
            if opening:
                raise HTTPException(429, "Simulator is occupied")
            raise HTTPException(409, "Another operation is in progress")
        async with busy:
            binary = BINARY_EXECUTE_MEDIA_TYPE in request.headers.get("accept", "")
            try:
                if opening:
                    result = await run(service.open, req, binary, session_id)
                else:
                    result = await run(service.execute, session_id, req, binary)
                if await request.is_disconnected():
                    await run(service.discard, session_id)
                    raise HTTPException(
                        499,
                        "Opening client disconnected"
                        if opening
                        else "Client disconnected",
                    )
                return result
            except HTTPException:
                raise
            except (asyncio.CancelledError, Exception):
                # Native work may still be running. Queue cleanup on its owner
                # before another request can act on an undelivered result.
                await run(service.discard, session_id)
                raise

    @app.post("/sessions/open")
    async def start(req: OpenRequest, request: Request):
        return await invoke(secrets.token_hex(16), req, request)

    @app.post("/sessions/{session_id}/execute")
    async def execute(session_id: str, req: ExecuteRequest, request: Request):
        return await invoke(session_id, req, request)

    @app.post("/sessions/{session_id}/execute_batch")
    async def execute_batch(session_id: str, req: BatchRequest, request: Request):
        return await invoke(session_id, req, request)

    @app.post("/sessions/{session_id}/close")
    async def close(session_id: str):
        async with busy:
            return await run(service.drop_session, session_id)

    return app
