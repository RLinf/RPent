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

"""Stateless code-submission backend over ephemeral Codex SDK threads and MCP."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import CODEX_SANDBOX_CHOICES, REASONING_EFFORTS
from rpent.planner.stateless.backends._codex_config import build_stateless_codex_config
from rpent.planner.stateless.backends._codex_errors import classify_codex_error
from rpent.planner.stateless.contracts import (
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    CodeSubmission,
    TurnImage,
)
from rpent.planner.utils.sdk import get_field, jsonable, status_field, unwrap
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.backends")

DEFAULT_CODEX_STATELESS_EFFORT = "high"
DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S = 0.8
_POST_INTERRUPT_TIMEOUT_S = 15.0
_CLEANUP_TIMEOUT_S = 5.0
_STREAM_CLEANUP_GRACE_S = 0.1
_USAGE_KEYS = (
    ("input_tokens", "inputTokens"),
    ("cached_input_tokens", "cachedInputTokens"),
    ("output_tokens", "outputTokens"),
    ("reasoning_output_tokens", "reasoningOutputTokens"),
)


def _persist_turn_images(
    output_dir: Path | None, turn: int, images: Sequence[TurnImage]
) -> list[dict[str, Any]]:
    """Save turn input images to ``input-images/turn_NNNN_*`` and return metadata."""
    images_dir = output_dir / "input-images" if output_dir else None
    if images_dir is not None and images:
        images_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, img in enumerate(images):
        entry: dict[str, Any] = {"label": img.label, **img.meta}
        if images_dir is not None:
            raw = str(img.meta.get("camera") or f"img{idx}")
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or f"img{idx}"
            ext = "jpg" if img.media_type == "image/jpeg" else "png"
            path = images_dir / f"turn_{turn:04d}_{idx:02d}_{slug}.{ext}"
            path.write_bytes(img.image_bytes)
            entry["path"] = f"input-images/{path.name}"
        records.append(entry)
    return records


def _extract_reasoning_text(value: Any) -> str:
    """Flatten Codex reasoning summary/content items into readable text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "\n".join(p for item in value if (p := _extract_reasoning_text(item)))
    if isinstance(value, dict):
        if isinstance(value.get("text"), str) and value["text"].strip():
            return value["text"].strip()
        for key in ("summary", "content"):
            if nested := _extract_reasoning_text(value.get(key)):
                return nested
    return ""


def _int_any(mapping: Any, *keys: str) -> int:
    for key in keys:
        if (raw := get_field(mapping, key)) is not None:
            with contextlib.suppress(TypeError, ValueError):
                return int(raw)
    return 0


def _extract_usage_tuple(usage: Any) -> tuple[int, int, int, int]:
    """Extract ``(input, cached_input, output, reasoning_output)`` from token usage."""
    if usage is None:
        return (0, 0, 0, 0)
    buckets = [
        b
        for keys in (
            ("total", "total_token_usage", "totalTokenUsage"),
            ("last", "last_token_usage", "lastTokenUsage"),
        )
        if (b := next((v for k in keys if (v := get_field(usage, k))), None))
        is not None
    ] or [usage]
    for bucket in buckets:
        vals = tuple(_int_any(bucket, *pair) for pair in _USAGE_KEYS)
        if any(vals):
            return vals  # type: ignore[return-value]
    return (0, 0, 0, 0)


class _TurnCancelledError(Exception):
    """Internal signal raised when cancel_event interrupts an async wait."""


class _ResetCleanupError(RuntimeError):
    """Non-retryable host error raised when runtime reset teardown fails."""


@dataclass
class _McpStartup:
    """Handshake between the thread starting the MCP server and its stopper.

    ``begun`` and ``cancel`` are read and set under the backend's MCP stop lock,
    so a cancelled startup either never begins or always sets ``done``.
    """

    cancel: threading.Event = field(default_factory=threading.Event)
    begun: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)


def _accepted_snapshot(sub: CodeSubmission) -> tuple[dict[str, Any] | None, str | None]:
    """Return the accepted receipt and source of a closed submission gate."""
    if sub.accepted is None or sub.value is None:
        return None, None
    return dict(sub.accepted), sub.value["code"]


def _reject_running_loop(method: str) -> None:
    """Raise RuntimeError if the calling thread already drives an asyncio loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"CodexStatelessBackend.{method}() is synchronous and cannot run inside an "
        "active event loop; call it from a worker thread instead."
    )


async def _cancel_and_reap(task: asyncio.Task[Any], grace_s: float) -> bool:
    """Cancel ``task`` and wait up to ``grace_s``; return True if it finished."""
    if not task.done():
        task.cancel()
        await asyncio.wait((task,), timeout=grace_s)
    if task.done():
        with contextlib.suppress(asyncio.CancelledError, Exception):
            task.result()
        return True
    return False


async def _await_bounded(
    coro: Any, *, timeout_s: float, grace_s: float = _STREAM_CLEANUP_GRACE_S
) -> bool:
    """Await ``coro`` within ``timeout_s``; return True only if it finished in time."""
    task: asyncio.Task[Any] = asyncio.create_task(coro)
    try:
        done, _ = await asyncio.wait((task,), timeout=timeout_s)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if task in done:
        task.result()
        return True
    await _cancel_and_reap(task, min(grace_s, timeout_s))
    return False


def _reap_loop_tasks(loop: asyncio.AbstractEventLoop, *, grace_s: float) -> bool:
    """Cancel and reap pending tasks on ``loop`` within ``grace_s``."""
    pending = (
        [] if loop.is_closed() else [t for t in asyncio.all_tasks(loop) if not t.done()]
    )
    if not pending:
        return True
    for task in pending:
        task.cancel()
    with contextlib.suppress(Exception):
        loop.run_until_complete(asyncio.wait(pending, timeout=grace_s))
    for task in pending:
        if task.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                task.result()
    return all(t.done() for t in pending)


async def _wait_task_or_cancel(
    task: asyncio.Task[Any], cancel_event: asyncio.Event | None, remaining: float | None
) -> str:
    """Wait for ``task`` up to ``remaining`` seconds unless ``cancel_event`` fires."""
    cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event else None
    wait_set = (task, cancel_task) if cancel_task is not None else (task,)
    try:
        done, _ = await asyncio.wait(
            wait_set, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        if cancel_task is not None:
            await _cancel_and_reap(cancel_task, _STREAM_CLEANUP_GRACE_S)
    if task in done:
        return "done"
    return "cancelled" if (cancel_event and cancel_event.is_set()) else "timeout"


def _check_cancel_deadline(
    cancel_event: asyncio.Event | None,
    deadline: float | None,
    loop: asyncio.AbstractEventLoop,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _TurnCancelledError
    if deadline is not None and loop.time() >= deadline:
        raise asyncio.TimeoutError


async def _await_with_cancel_and_deadline(
    coro: Any,
    cancel_event: asyncio.Event | None,
    deadline: float | None,
    loop: asyncio.AbstractEventLoop,
) -> Any:
    """Await ``coro`` bounded by both ``cancel_event`` and ``deadline``."""
    remaining = None if deadline is None else deadline - loop.time()
    cancelled = cancel_event is not None and cancel_event.is_set()
    if cancelled or (remaining is not None and remaining <= 0):
        if inspect.iscoroutine(coro):
            coro.close()
        raise _TurnCancelledError if cancelled else asyncio.TimeoutError
    op_task: asyncio.Task[Any] = asyncio.create_task(coro)
    outcome = await _wait_task_or_cancel(op_task, cancel_event, remaining)
    if outcome == "done":
        return op_task.result()
    await _cancel_and_reap(op_task, min(_STREAM_CLEANUP_GRACE_S, _CLEANUP_TIMEOUT_S))
    raise _TurnCancelledError if outcome == "cancelled" else asyncio.TimeoutError


class _SubmissionBridgeToolkit(Toolkit):
    """Single-tool MCP bridge exposing only ``python(code)`` for validation."""

    def __init__(self, submission: CodeSubmission) -> None:
        self._submission = submission
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=None, memory=None
        )
        self.add_tool(
            replace(
                self.python,
                description=PYTHON_TOOL_DESCRIPTION,
                _input_schema=dict(PYTHON_TOOL_SCHEMA),
            )
        )

    def _register_common_tools(self) -> None:
        return None

    def list_tools(self):
        return tuple(self._tools.values())

    @tool(readonly=True)
    def python(self, code: str) -> ToolResult:
        """Submit one Python cell for host validation and queued execution."""
        return self.execute_tool(PYTHON_TOOL_NAME, {"code": code})

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        return ToolResult(data=self._submission.submit(name, input_dict))


@dataclass
class _CodexTurnState:
    """Mutable per-turn telemetry and stream outcome collected from Codex events."""

    usage: tuple[int, int, int, int] = (0, 0, 0, 0)
    seen_usage: set[tuple[int, int, int, int]] = field(default_factory=set)
    usage_detail: dict[str, Any] | None = None
    reasoning_items: list[dict[str, Any]] = field(default_factory=list)
    reasoning_deltas: dict[str, list[str]] = field(default_factory=dict)
    agent_texts: list[str] = field(default_factory=list)
    stream_error: str | None = None
    stream_error_payload: Any = None
    turn_failed_msg: str | None = None
    turn_failed_payload: Any = None
    last_retry_error: str | None = None
    retry_count: int = 0
    terminal_status: str | None = None
    accepted_tool_call_id: str | None = None
    gate_opened: bool = False
    thread_id: str | None = None
    turn_id: str | None = None
    saved_images: list[dict[str, Any]] = field(default_factory=list)
    interrupt_sent: bool = False
    interrupted_after_accept: bool = False
    accepted_confirmed: bool = False
    capacity_fast_aborted: bool = False
    turn_finished: bool = False
    timed_out: bool = False
    isolate_abandoned_runtime: bool = False
    cleanup_incomplete: bool = False

    def _flush_partial_reasoning(self) -> None:
        for item_key, parts in self.reasoning_deltas.items():
            if text := "".join(parts).strip():
                entry: dict[str, Any] = {"text": text, "partial": True}
                if item_key != "_default":
                    entry["id"] = item_key
                self.reasoning_items.append(entry)
        self.reasoning_deltas.clear()

    def _update_usage(self, usage: Any) -> None:
        if usage is None:
            return
        if isinstance(dumped := jsonable(usage), dict) and dumped:
            self.usage_detail = dumped
        key = _extract_usage_tuple(usage)
        if any(key) and key not in self.seen_usage:
            self.seen_usage.add(key)
            self.usage = key

    def _apply_turn_completed(self, payload: Any, *, capture_error: bool) -> None:
        self.turn_finished = True
        turn_obj = get_field(payload, "turn")
        self.terminal_status = status_field(turn_obj)
        self._update_usage(
            get_field(turn_obj, "token_usage") or get_field(turn_obj, "usage")
        )
        if capture_error and self.terminal_status == "failed":
            err_obj = get_field(turn_obj, "error")
            self.turn_failed_payload = err_obj
            msg = str(get_field(err_obj, "message", err_obj or "Codex turn failed"))
            details = get_field(err_obj, "additional_details")
            self.turn_failed_msg = (
                f"{msg}: {details}" if details and str(details) not in msg else msg
            )

    def _build_result(
        self,
        submission: CodeSubmission,
        elapsed_s: float,
        *,
        code: str | None = None,
        include_assistant_text: bool = False,
        extra_meta: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BackendTurnResult:
        self._flush_partial_reasoning()
        if metadata is None:
            metadata = {
                "thread_id": self.thread_id,
                "turn_id": self.turn_id,
                "terminal_status": self.terminal_status,
                "retries": self.retry_count,
                "usage_observed": bool(self.seen_usage),
                **({"input_images": self.saved_images} if self.saved_images else {}),
                **({"reasoning": self.reasoning_items} if self.reasoning_items else {}),
                **({"usage_detail": self.usage_detail} if self.usage_detail else {}),
                **({"cleanup_incomplete": True} if self.cleanup_incomplete else {}),
                **(extra_meta or {}),
            }
        inp, cached, out, reasoning = self.usage
        text = (
            "\n".join(self.agent_texts)
            if include_assistant_text and self.agent_texts
            else None
        )
        return BackendTurnResult(
            code=code,
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
            reasoning_output_tokens=reasoning,
            requests=len(self.seen_usage),
            submission_attempts=tuple(submission.attempts),
            assistant_text=text,
            elapsed_s=elapsed_s,
            metadata=metadata,
            **kwargs,
        )


def _classify_turn_failure(
    state: _CodexTurnState, turn_error: str
) -> tuple[bool, dict[str, Any]]:
    """Classify a terminal stream/turn error into ``(retryable, extra_meta)``."""
    kind, capacity = classify_codex_error(
        state.turn_failed_payload,
        state.stream_error_payload,
        turn_error,
        state.stream_error,
    )
    if kind == "non_retryable":
        return False, {}
    retryable = capacity or kind == "transient" or state.retry_count > 0
    if capacity:
        return retryable, {"retry_kind": "capacity_fast_retry"}
    return retryable, ({"retry_kind": "timeout_or_other"} if retryable else {})


class CodexStatelessBackend:
    """Stateless submission backend using ephemeral Codex SDK threads and MCP."""

    transport_name = "codex"

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_CODEX_STATELESS_EFFORT,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 1800.0,
        sandbox: str = "read-only",
        no_images: bool = False,
        cwd: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if sandbox not in CODEX_SANDBOX_CHOICES:
            raise ValueError(f"unsupported sandbox: {sandbox}")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")

        self.model = model or os.environ.get("CODEX_MODEL") or None
        self.model_name = self.model or ""
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url or os.environ.get("CODEX_BASE_URL") or None
        self.api_key = api_key or os.environ.get("CODEX_API_KEY") or None
        self.service_tier = os.environ.get("CODEX_SERVICE_TIER") or None
        self.timeout_s = float(timeout_s)
        self.sandbox = sandbox
        self.no_images = no_images
        self._explicit_cwd = str(Path(cwd).resolve()) if cwd is not None else None
        self._output_dir = Path(output_dir) if output_dir is not None else None
        sub_dir = self._output_dir / "submissions" if self._output_dir else None
        self._submission_dir = sub_dir
        self._submission = CodeSubmission(sub_dir)
        self._run_lock, self._turn_lock = threading.Lock(), threading.Lock()
        self._mcp_stop_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._mcp_server: Any = None
        self._mcp_startup: _McpStartup | None = None
        self._codex: Any = None
        self._needs_reset = self._cancelled = self._closed = self._in_submit = False
        self._cancel_event: asyncio.Event | None = None

    def _resolve_cwd(self) -> str:
        if self._explicit_cwd is not None:
            return self._explicit_cwd
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="rpent_stateless_codex_"
            )
        return self._temp_dir.name

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            loop = asyncio.new_event_loop()
            with self._turn_lock:
                self._loop = loop
        return self._loop

    def cancel(self) -> None:
        with self._turn_lock:
            self._cancelled = True
            cancel_event, loop = self._cancel_event, self._loop
        self._submission.close()
        if cancel_event is not None and loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(cancel_event.set)

    @staticmethod
    async def _safe_interrupt(turn: Any, *, timeout_s: float | None = None) -> bool:
        effective = _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
        try:
            if await _await_bounded(turn.interrupt(), timeout_s=effective):
                return True
            logger.warning("Codex turn.interrupt() timed out after %.1fs", effective)
            return False
        except Exception as exc:
            if getattr(exc, "message", None) != "no active turn to interrupt":
                logger.warning("Codex turn.interrupt() failed: %s", exc)
            return False

    async def _interrupt_once(self, turn_obj: Any, state: _CodexTurnState) -> None:
        if not state.interrupt_sent and turn_obj is not None:
            state.interrupt_sent = True
            if not await self._safe_interrupt(turn_obj):
                state.cleanup_incomplete = True

    def _turn_submission(self, state: _CodexTurnState) -> CodeSubmission:
        """Close the gate and return this turn's submission.

        A turn that failed before opening the gate gets an empty submission, so
        an earlier turn's receipt and attempts never leak into its result.
        """
        self._submission.close()
        return self._submission if state.gate_opened else CodeSubmission()

    def _mcp_start_running(self) -> bool:
        startup = self._mcp_startup
        return (
            startup is not None and startup.begun.is_set() and not startup.done.is_set()
        )

    def _start_mcp_sync(self, server: Any, startup: _McpStartup) -> None:
        with self._mcp_stop_lock:
            if startup.cancel.is_set():
                return
            startup.begun.set()
        try:
            server.start()
        finally:
            try:
                with self._mcp_stop_lock:
                    if startup.cancel.is_set() and self._mcp_server is server:
                        if server.stop():
                            self._mcp_server = None
            except Exception as exc:
                logger.warning("Codex MCP server stop() after start failed: %s", exc)
            finally:
                startup.done.set()

    def _stop_mcp_sync(self, server: Any, *, wait_s: float) -> None:
        with self._mcp_stop_lock:
            if self._mcp_server is not server:
                return
            if (startup := self._mcp_startup) is not None:
                startup.cancel.set()
            running = startup is not None and startup.begun.is_set()
        if running and not startup.done.wait(timeout=wait_s):
            raise TimeoutError(
                f"Codex MCP server start() still running after {wait_s:.1f}s"
            )
        with self._mcp_stop_lock:
            if self._mcp_server is server:
                if not server.stop():
                    raise TimeoutError("Codex MCP server thread did not exit")
                self._mcp_server = None
            if self._mcp_server is None and self._mcp_startup is startup:
                self._mcp_startup = None

    async def _teardown_runtime_async(
        self, *, timeout_s: float | None = None, raise_errors: bool = False
    ) -> bool:
        """Tear down SDK and MCP server, keeping handles until each step succeeds."""
        effective = _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
        first_error: Exception | None = None
        incomplete = False
        cancelled: BaseException | None = None

        async def _run_step(label: str, coro: Any) -> bool:
            nonlocal first_error, incomplete
            try:
                if await _await_bounded(coro, timeout_s=effective):
                    return True
                msg = f"{label} timed out after {effective:.1f}s"
                logger.warning("%s", msg)
                first_error = first_error or TimeoutError(msg)
            except Exception as exc:
                logger.warning("%s failed: %s", label, exc)
                first_error = first_error or exc
            incomplete = True
            return False

        if (codex := self._codex) is not None:
            try:
                if await _run_step("Codex close()", codex.close()):
                    self._codex = None
            except asyncio.CancelledError as exc:
                cancelled, incomplete = exc, True
        if (server := self._mcp_server) is not None:
            try:
                await _run_step(
                    "Codex MCP server stop()",
                    asyncio.to_thread(self._stop_mcp_sync, server, wait_s=effective),
                )
            except asyncio.CancelledError as exc:
                cancelled, incomplete = cancelled or exc, True
        if cancelled is not None:
            raise cancelled
        if raise_errors and first_error is not None:
            raise first_error
        return not incomplete

    async def _ensure_runtime_async(
        self,
        cancel_event: asyncio.Event | None,
        deadline: float | None,
        loop: asyncio.AbstractEventLoop,
    ) -> Any:
        import openai_codex

        from rpent.planner.utils.http_mcp_server import HttpMcpServer

        _check_cancel_deadline(cancel_event, deadline, loop)
        if self._needs_reset:
            # Close old gate and tear down Codex + MCP so late calls cannot leak in.
            self._submission.close()
            if self._codex or self._mcp_server:
                rem = None if deadline is None else max(0.01, deadline - loop.time())
                budget = (
                    _CLEANUP_TIMEOUT_S if rem is None else min(_CLEANUP_TIMEOUT_S, rem)
                )
                try:
                    cleaned = await _await_with_cancel_and_deadline(
                        self._teardown_runtime_async(timeout_s=budget),
                        cancel_event,
                        deadline,
                        loop,
                    )
                except asyncio.TimeoutError:
                    cleaned = False
                if (
                    not cleaned
                    or self._codex is not None
                    or self._mcp_server is not None
                ):
                    raise _ResetCleanupError(
                        "Codex runtime reset failed: previous SDK or MCP server "
                        "did not shut down cleanly"
                    )
            self._submission, self._needs_reset = (
                CodeSubmission(self._submission_dir),
                False,
            )

        if self._mcp_server is None:
            server = HttpMcpServer(_SubmissionBridgeToolkit(self._submission))
            startup = _McpStartup()
            self._mcp_server, self._mcp_startup = server, startup
            try:
                await _await_with_cancel_and_deadline(
                    asyncio.to_thread(self._start_mcp_sync, server, startup),
                    cancel_event,
                    deadline,
                    loop,
                )
            except BaseException:
                with self._mcp_stop_lock:
                    startup.cancel.set()
                self._needs_reset = True
                raise
            self._mcp_startup = None

        if self._codex is None:
            _check_cancel_deadline(cancel_event, deadline, loop)
            cfg = build_stateless_codex_config(
                mcp_url=self._mcp_server.url,
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                cwd=self._resolve_cwd(),
                sandbox=self.sandbox,
                output_dir=self._output_dir,
            )
            self._codex = openai_codex.AsyncCodex(cfg)
        return self._codex

    def _teardown_and_close_loop(
        self, loop: asyncio.AbstractEventLoop
    ) -> Exception | None:
        first_error: Exception | None = None
        try:
            _reap_loop_tasks(loop, grace_s=_STREAM_CLEANUP_GRACE_S)
            if self._codex is not None or self._mcp_server is not None:
                loop.run_until_complete(self._teardown_runtime_async(raise_errors=True))
        except Exception as exc:
            first_error = exc
        finally:
            _reap_loop_tasks(loop, grace_s=_STREAM_CLEANUP_GRACE_S)
            try:
                ok = loop.run_until_complete(
                    _await_bounded(
                        loop.shutdown_asyncgens(), timeout_s=_STREAM_CLEANUP_GRACE_S
                    )
                )
                if not ok:
                    first_error = first_error or TimeoutError(
                        "Codex event loop asyncgen shutdown timed out"
                    )
            except Exception as exc:
                first_error = first_error or exc
            with contextlib.suppress(Exception):
                loop.close()
        return first_error

    def close(self) -> None:
        _reject_running_loop("close")
        with self._turn_lock:
            self._closed = True
        self.cancel()
        if not self._run_lock.acquire(timeout=_CLEANUP_TIMEOUT_S):
            raise TimeoutError(
                f"Codex close() timed out waiting for active turn after "
                f"{_CLEANUP_TIMEOUT_S:.1f}s"
            )
        first_error: Exception | None = None
        try:
            with self._turn_lock:
                loop, self._loop = self._loop, None
            if loop is not None and not loop.is_closed():
                first_error = self._teardown_and_close_loop(loop)
            elif self._codex is not None or self._mcp_server is not None:
                first_error = self._teardown_and_close_loop(asyncio.new_event_loop())
            temp_dir, self._temp_dir = self._temp_dir, None
        finally:
            self._run_lock.release()
        if temp_dir is not None:
            try:
                temp_dir.cleanup()
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        _reject_running_loop("submit_turn")
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        with self._turn_lock:
            if self._in_submit:
                raise RuntimeError(
                    "CodexStatelessBackend.submit_turn() does not support concurrent calls"
                )
            self._in_submit = True
        try:
            with self._run_lock:
                with self._turn_lock:
                    if self._closed or self._cancelled:
                        return BackendTurnResult(
                            code=None,
                            status="cancelled",
                            error="cancelled",
                            elapsed_s=0.0,
                        )
                loop = self._ensure_loop()
                task = loop.create_task(
                    self._submit_turn_async(
                        turn,
                        next_cell_index,
                        system_prompt,
                        user_text,
                        images,
                        eff_timeout,
                    )
                )
                try:
                    return loop.run_until_complete(task)
                except BaseException:
                    _reap_loop_tasks(loop, grace_s=_STREAM_CLEANUP_GRACE_S)
                    raise
                finally:
                    self._submission.close()
                    with self._turn_lock:
                        self._cancel_event = None
        finally:
            with self._turn_lock:
                self._in_submit = False

    async def _drain_cancelled_stream(
        self,
        stream_iter: Any,
        pending: asyncio.Task[Any] | None,
        active_turn: Any,
        state: _CodexTurnState,
        deadline: float,
        loop: asyncio.AbstractEventLoop,
    ) -> asyncio.Task[Any] | None:
        await self._interrupt_once(active_turn, state)
        drain_end = min(deadline, loop.time() + min(1.0, _CLEANUP_TIMEOUT_S))
        while not state.turn_finished and (rem := drain_end - loop.time()) > 0:
            pending = pending or asyncio.create_task(stream_iter.__anext__())
            if await _wait_task_or_cancel(pending, None, rem) != "done":
                break
            task, pending = pending, None
            try:
                event = task.result()
            except (StopAsyncIteration, Exception):
                break
            method = str(get_field(event, "method", ""))
            payload = get_field(event, "payload")
            if method == "thread/tokenUsage/updated":
                state._update_usage(
                    get_field(payload, "token_usage")
                    or get_field(payload, "tokenUsage")
                )
            elif method == "turn/completed":
                state._apply_turn_completed(payload, capture_error=False)
        if not state.turn_finished:
            self._needs_reset = state.isolate_abandoned_runtime = True
        return pending

    def _handle_completed_item(self, item: Any, state: _CodexTurnState) -> str | None:
        item = unwrap(item)
        item_type = str(get_field(item, "type", ""))
        if item_type == "agentMessage":
            if text := str(get_field(item, "text", "")).strip():
                state.agent_texts.append(text)
        elif item_type == "reasoning":
            item_id = get_field(item, "id")
            summary, content = (
                jsonable(get_field(item, "summary")),
                jsonable(get_field(item, "content")),
            )
            delta_text = "".join(
                state.reasoning_deltas.pop(str(item_id), ())
                if item_id is not None
                else ()
            ).strip()
            text = (
                _extract_reasoning_text(summary)
                or _extract_reasoning_text(content)
                or delta_text
            )
            entry = {
                k: v
                for k, v in (
                    ("id", None if item_id is None else str(item_id)),
                    ("text", text),
                    ("summary", summary),
                    ("content", content),
                )
                if v
            }
            if entry:
                state.reasoning_items.append(entry)
        elif (
            item_type == "mcpToolCall"
            and not state.accepted_confirmed
            and str(get_field(item, "server", "")) == "rpent"
            and str(get_field(item, "tool", "")) == PYTHON_TOOL_NAME
            and status_field(item) == "completed"
            and not get_field(item, "error")
            and self._submission.accepted is not None
            and self._submission.value is not None
            and jsonable(get_field(item, "arguments")) == self._submission.value
        ):
            state.accepted_confirmed = True
            state.accepted_tool_call_id = str(get_field(item, "id", "")) or None
            wait = DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S
            return (
                "interrupt" if state.seen_usage or wait <= 0 else "schedule_interrupt"
            )
        return None

    async def _handle_stream_error(
        self, payload: Any, turn: int, active_turn: Any, state: _CodexTurnState
    ) -> bool:
        """Record a stream error event; return True when aborting early."""
        summary = json.dumps(jsonable(payload), ensure_ascii=False, default=str)[:500]
        if not bool(get_field(payload, "will_retry", False)):
            state.stream_error, state.stream_error_payload = summary, payload
            logger.warning("Codex turn %d stream error: %s", turn, summary)
            return False
        state.retry_count += 1
        state.last_retry_error = summary
        logger.warning(
            "Codex turn %d retrying (%d): %s", turn, state.retry_count, summary
        )
        if (
            not state.accepted_confirmed
            and self._submission.accepted is None
            and classify_codex_error(payload)[1]
        ):
            # Close the gate before checking accepted so an in-flight MCP accept
            # cannot slip in during interrupt() and be retried.
            self._submission.close()
            if self._submission.accepted is None:
                state.capacity_fast_aborted = True
            self._needs_reset = True
            logger.warning("Codex turn %d aborting immediately on capacity retry", turn)
            await self._interrupt_once(active_turn, state)
            return True
        return False

    async def _dispatch_stream_event(
        self, event: Any, turn: int, active_turn: Any, state: _CodexTurnState
    ) -> str | None:
        method, payload = (
            str(get_field(event, "method", "")),
            get_field(event, "payload"),
        )
        if method == "thread/tokenUsage/updated":
            state._update_usage(
                get_field(payload, "token_usage") or get_field(payload, "tokenUsage")
            )
            if (
                state.accepted_confirmed
                and not state.interrupted_after_accept
                and state.seen_usage
            ):
                return "interrupt"
        elif method in {"item/reasoning/summaryTextDelta", "item/reasoning/textDelta"}:
            delta = get_field(payload, "delta")
            if isinstance(delta, str) and delta:
                key = str(
                    get_field(payload, "item_id")
                    or get_field(payload, "itemId")
                    or "_default"
                )
                state.reasoning_deltas.setdefault(key, []).append(delta)
        elif (
            method == "item/started"
            and state.accepted_confirmed
            and not state.interrupted_after_accept
        ):
            return "interrupt"
        elif method == "item/completed":
            return self._handle_completed_item(get_field(payload, "item"), state)
        elif method in {"error", "fatal"}:
            if await self._handle_stream_error(payload, turn, active_turn, state):
                return "break"
        elif method == "turn/completed":
            state._apply_turn_completed(payload, capture_error=True)
            return "break"
        return None

    async def _read_turn_stream(
        self,
        turn: int,
        active_turn: Any,
        state: _CodexTurnState,
        cancel_event: asyncio.Event,
        deadline: float,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Consume turn stream events until terminal state, cancel, timeout, or abort."""
        stream_iter = aiter(active_turn.stream())
        pending_next: asyncio.Task[Any] | None = None
        pending_int_deadline: float | None = None
        post_int_deadline: float | None = None

        async def _interrupt_post_accept() -> None:
            nonlocal pending_int_deadline, post_int_deadline
            if state.interrupted_after_accept:
                return
            pending_int_deadline = None
            await self._interrupt_once(active_turn, state)
            state.interrupted_after_accept = True
            post_int_deadline = min(deadline, loop.time() + _POST_INTERRUPT_TIMEOUT_S)

        try:
            while True:
                if cancel_event.is_set():
                    pending_next = await self._drain_cancelled_stream(
                        stream_iter, pending_next, active_turn, state, deadline, loop
                    )
                    break

                if state.interrupted_after_accept and post_int_deadline is not None:
                    wait_deadline = post_int_deadline
                elif state.accepted_confirmed and pending_int_deadline is not None:
                    wait_deadline = pending_int_deadline
                else:
                    wait_deadline = deadline

                if (rem := wait_deadline - loop.time()) <= 0:
                    outcome = "timeout"
                else:
                    pending_next = pending_next or asyncio.create_task(
                        stream_iter.__anext__()
                    )
                    outcome = await _wait_task_or_cancel(
                        pending_next, cancel_event, rem
                    )

                if outcome == "cancelled":
                    continue
                if outcome == "timeout":
                    grace_expired = (
                        state.accepted_confirmed
                        and not state.interrupted_after_accept
                        and pending_int_deadline is not None
                        and loop.time() < deadline
                    )
                    if grace_expired:
                        await _interrupt_post_accept()
                        continue
                    state.timed_out = self._needs_reset = True
                    if not state.interrupted_after_accept:
                        await self._interrupt_once(active_turn, state)
                    break

                assert pending_next is not None
                task, pending_next = pending_next, None
                try:
                    event = task.result()
                except StopAsyncIteration:
                    break

                action = await self._dispatch_stream_event(
                    event, turn, active_turn, state
                )
                if action == "break":
                    break
                if action == "interrupt":
                    await _interrupt_post_accept()
                elif action == "schedule_interrupt":
                    wait = DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S
                    pending_int_deadline = min(deadline, loop.time() + wait)
        finally:
            if pending_next is not None and not await _cancel_and_reap(
                pending_next, _STREAM_CLEANUP_GRACE_S
            ):
                state.cleanup_incomplete = True
                self._needs_reset = state.isolate_abandoned_runtime = True

    def _finalize_turn_result(
        self,
        turn: int,
        timeout_s: float,
        started: float,
        state: _CodexTurnState,
        cancelled: bool,
    ) -> BackendTurnResult:
        """Convert accumulated Codex stream state into a terminal ``BackendTurnResult``."""
        elapsed, sub = time.monotonic() - started, self._turn_submission(state)
        accepted_cell, accepted_code = _accepted_snapshot(sub)
        retry_note = (
            f"(retries={state.retry_count}, last_retry={state.last_retry_error})"
        )

        def _err(
            msg: str, *, retryable: bool = False, text: bool = False, **extra: Any
        ) -> BackendTurnResult:
            meta = {"non_retryable": not retryable, **extra}
            return state._build_result(
                sub,
                elapsed,
                code=accepted_code,
                accepted_cell=accepted_cell,
                tool_call_id=state.accepted_tool_call_id if accepted_cell else None,
                status="error",
                error=msg,
                retryable=retryable,
                include_assistant_text=text,
                extra_meta=meta,
            )

        if cancelled:
            return state._build_result(
                sub, elapsed, status="cancelled", error="cancelled"
            )
        if state.capacity_fast_aborted and accepted_cell is None:
            msg = f"Codex turn {turn} aborted on upstream retry event {retry_note}"
            return _err(
                msg,
                retryable=True,
                retry_kind="capacity_fast_retry",
                fast_retry_abort=True,
            )
        if state.timed_out:
            post = state.interrupted_after_accept
            limit = _POST_INTERRUPT_TIMEOUT_S if post else timeout_s
            kind = "post-accept interrupt" if post else "submission"
            detail = f"Codex {kind} timed out after {limit:g}s"
            if state.last_retry_error:
                detail = f"{detail} {retry_note}"
            logger.warning("Codex turn %d timed out: %s", turn, detail)
            return _err(detail, retryable=not post and accepted_cell is None)

        if accepted_cell is not None and accepted_code is not None:
            ok = (
                state.accepted_confirmed
                and state.turn_finished
                and state.terminal_status in {"completed", "interrupted"}
                and not (state.turn_failed_msg or state.stream_error)
            )
            if ok:
                return state._build_result(
                    sub,
                    elapsed,
                    code=accepted_code,
                    accepted_cell=accepted_cell,
                    tool_call_id=state.accepted_tool_call_id,
                    status="completed",
                    include_assistant_text=True,
                )
            self._needs_reset = True
            fallback = (
                "Codex accepted code lacked confirmed terminal state "
                f"(accepted_confirmed={state.accepted_confirmed}, "
                f"turn_finished={state.turn_finished}, status={state.terminal_status!r})"
            )
            err = state.turn_failed_msg or state.stream_error or fallback
            logger.warning("Codex turn %d rejected unconfirmed accept: %s", turn, err)
            return _err(err, text=True)

        if (turn_error := state.turn_failed_msg or state.stream_error) is not None:
            self._needs_reset = True
            retryable, extra = _classify_turn_failure(state, turn_error)
            return _err(turn_error, retryable=retryable, text=True, **extra)
        if state.turn_finished and state.terminal_status not in (
            "completed",
            "interrupted",
        ):
            self._needs_reset = True
            return _err(
                f"Codex turn ended with unexpected status {state.terminal_status!r}",
                text=True,
            )
        return state._build_result(
            sub, elapsed, status="no_code", include_assistant_text=True
        )

    def _build_turn_request(
        self,
        turn: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        state: _CodexTurnState,
    ) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        turn_inputs: list[Any] = [openai_codex.TextInput(user_text)]
        if images and not self.no_images:
            state.saved_images = _persist_turn_images(self._output_dir, turn, images)
            # Send in-memory image bytes via data URLs; saved files are archival only.
            for img in images:
                if img.label:
                    turn_inputs.append(openai_codex.TextInput(img.label))
                b64 = base64.b64encode(img.image_bytes).decode("ascii")
                turn_inputs.append(
                    openai_codex.ImageInput(f"data:{img.media_type};base64,{b64}")
                )

        common: dict[str, Any] = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": self._resolve_cwd(),
            "sandbox": getattr(openai_codex.Sandbox, self.sandbox.replace("-", "_")),
            **({"model": self.model} if self.model else {}),
            **({"service_tier": self.service_tier} if self.service_tier else {}),
        }
        thread_opts = {
            **common,
            "ephemeral": True,
            "base_instructions": system_prompt,
            "developer_instructions": "",
        }
        turn_opts = {
            **common,
            "effort": getattr(ReasoningEffort, self.reasoning_effort),
        }
        return turn_inputs, thread_opts, turn_opts

    async def _submit_turn_async(
        self,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float,
    ) -> BackendTurnResult:
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        cancel_event = asyncio.Event()
        with self._turn_lock:
            if self._cancelled:
                cancel_event.set()
            self._cancel_event = cancel_event

        state = _CodexTurnState()
        turn_inputs, thread_opts, turn_opts = self._build_turn_request(
            turn, system_prompt, user_text, images, state
        )
        active_turn: Any = None
        try:
            codex = await self._ensure_runtime_async(cancel_event, deadline, loop)
            self._submission.begin(turn=turn, next_cell_index=next_cell_index)
            state.gate_opened = True
            thread = await _await_with_cancel_and_deadline(
                codex.thread_start(**thread_opts), cancel_event, deadline, loop
            )
            state.thread_id = getattr(thread, "id", None)
            active_turn = await _await_with_cancel_and_deadline(
                thread.turn(turn_inputs, **turn_opts), cancel_event, deadline, loop
            )
            state.turn_id = getattr(active_turn, "id", None)
            with self._turn_lock:
                already_cancelled = self._cancelled
            if already_cancelled:
                cancel_event.set()
                await self._interrupt_once(active_turn, state)
            await self._read_turn_stream(
                turn, active_turn, state, cancel_event, deadline, loop
            )
        except _TurnCancelledError:
            cancel_event.set()
            self._needs_reset = state.isolate_abandoned_runtime = True
        except asyncio.TimeoutError:
            state.timed_out = self._needs_reset = True
            if active_turn is not None and not state.interrupted_after_accept:
                await self._interrupt_once(active_turn, state)
            else:
                state.isolate_abandoned_runtime = True
        except Exception as exc:
            # Close the gate first so any in-flight MCP submit finishes before we
            # snapshot accepted state and decide retryability.
            sub = self._turn_submission(state)
            self._needs_reset = True
            if self._codex is None and not isinstance(exc, _ResetCleanupError):
                state.isolate_abandoned_runtime = True
            if isinstance(exc, _ResetCleanupError):
                state.cleanup_incomplete = True
            accepted_cell, accepted_code = _accepted_snapshot(sub)
            err_text = f"{type(exc).__name__}: {exc}"
            kind, _ = classify_codex_error(exc, err_text)
            net_exc = isinstance(exc, (TimeoutError, ConnectionError))
            retryable = (
                accepted_cell is None
                and not isinstance(exc, _ResetCleanupError)
                and (kind == "transient" or (kind != "non_retryable" and net_exc))
            )
            meta: dict[str, Any] = {
                "thread_id": state.thread_id,
                "turn_id": state.turn_id,
                "retries": state.retry_count,
                "non_retryable": not retryable,
                **({"cleanup_incomplete": True} if state.cleanup_incomplete else {}),
            }
            return state._build_result(
                sub,
                time.monotonic() - started,
                code=accepted_code,
                accepted_cell=accepted_cell,
                tool_call_id=state.accepted_tool_call_id if accepted_cell else None,
                status="error",
                error=err_text,
                retryable=retryable,
                metadata=meta,
            )
        finally:
            self._submission.close()
            if state.isolate_abandoned_runtime and (self._codex or self._mcp_server):
                teardown_budget = (
                    _STREAM_CLEANUP_GRACE_S
                    if self._mcp_start_running()
                    else _CLEANUP_TIMEOUT_S
                )
                if not await self._teardown_runtime_async(timeout_s=teardown_budget):
                    state.cleanup_incomplete = True
            with self._turn_lock:
                self._cancel_event = None

        return self._finalize_turn_result(
            turn, timeout_s, started, state, cancel_event.is_set()
        )
