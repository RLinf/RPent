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

"""Codex stateless backends (text-flattened and structured-items) over Codex SDK."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    _wait_for_cleanup,
)
from rpent.planner.context.adapters import request_to_responses_payload
from rpent.planner.context.strategy import Capability, Request
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ImagePart,
    Item,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    infer_image_media_type,
)
from rpent.planner.driver.backends._codex_runtime import (
    _CodexTurnState,
    _McpBridge,
    _ResetCleanupError,
    _TurnCancelledError,
    apply_drain_event,
    build_exception_result,
    build_stateless_codex_config,
    dispatch_stream_event,
    resolve_turn_result,
)
from rpent.planner.driver.driver import BackendTurnResult
from rpent.planner.utils.sdk import get_field
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.driver.gate import _ToolGate

logger = get_logger("stateless.backends.codex")

DEFAULT_CODEX_STATELESS_EFFORT = "high"
DEFAULT_CODEX_TURN_TIMEOUT_S = 1800.0
_POST_INTERRUPT_TIMEOUT_S = 15.0
_CLEANUP_TIMEOUT_S = 5.0
_STREAM_CLEANUP_GRACE_S = 0.1

PreTurnHook = Callable[[Any, str], Awaitable[None]]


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
    *,
    grace_s: float = _STREAM_CLEANUP_GRACE_S,
) -> Any:
    """Await ``coro`` bounded by both ``cancel_event`` and ``deadline``."""
    remaining = None if deadline is None else deadline - loop.time()
    cancelled = cancel_event is not None and cancel_event.is_set()
    if cancelled or (remaining is not None and remaining <= 0):
        if inspect.iscoroutine(coro):
            coro.close()
        raise _TurnCancelledError if cancelled else asyncio.TimeoutError
    op_task: asyncio.Task[Any] = asyncio.create_task(coro)
    grace = min(grace_s, _CLEANUP_TIMEOUT_S)
    if remaining is not None:
        grace = min(grace, remaining)
    try:
        outcome = await _wait_task_or_cancel(op_task, cancel_event, remaining)
    except asyncio.CancelledError:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(_cancel_and_reap(op_task, grace))
        raise
    if outcome == "done":
        return op_task.result()
    await _cancel_and_reap(op_task, grace)
    raise _TurnCancelledError if outcome == "cancelled" else asyncio.TimeoutError


def _flatten_request_to_turn_input(
    request: Request, *, no_images: bool
) -> list[dict[str, Any]]:
    """Flatten ``Request.items`` into a single Codex ``thread.turn`` input list."""
    text_parts: list[str] = []
    images: list[ImagePart] = []

    for item in request.items:
        for part in item.parts:
            if isinstance(part, TextPart):
                if part.text:
                    text_parts.append(part.text)
            elif isinstance(part, ImagePart):
                if part.data:
                    images.append(part)
            elif isinstance(part, ToolCallPart):
                args_json = dump_json_strict(dict(part.arguments))
                text_parts.append(f"[tool_call {part.name}: {args_json}]\n")
            elif isinstance(part, ToolResultPart):
                content_json = dump_json_strict(part.content)
                text_parts.append(f"[tool_result {part.name}: {content_json}]\n")

    text = "".join(text_parts)
    if no_images and not text and images:
        text = "[images omitted]"
    turn_input: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if no_images:
        return turn_input

    for img in images:
        if img.label:
            turn_input.append({"type": "text", "text": f"[{img.label}]"})
        media_type = img.media_type or infer_image_media_type(img.data)
        b64 = base64.b64encode(img.data).decode("ascii")
        turn_input.append(
            {
                "type": "image",
                "url": f"data:{media_type};base64,{b64}",
            }
        )
    return turn_input


async def _inject_items(
    client: Any,
    thread_id: str,
    items: list[dict[str, Any]],
) -> None:
    """Invoke Codex ``thread/inject_items`` RPC for non-empty ``items``."""
    from openai_codex.generated.v2_all import ThreadInjectItemsResponse

    params = {"threadId": thread_id, "items": items}
    await client._client.request(
        "thread/inject_items",
        params,
        response_model=ThreadInjectItemsResponse,
    )


class _BaseCodexBackend:
    """Shared ephemeral Codex SDK + MCP transport and lifecycle for stateless backends."""

    submission_tool_name = f"tools.mcp__rpent__{PYTHON_TOOL_NAME}"
    supports_operator_tools: bool = False

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_CODEX_STATELESS_EFFORT,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_CODEX_TURN_TIMEOUT_S,
        sandbox: str = "read-only",
        no_images: bool = False,
        cwd: str | Path | None = None,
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
        self._turn_lock = threading.Lock()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._mcp = _McpBridge()
        self._codex: Any = None
        self._needs_reset = False
        self._cancelled = False
        self._closed = False
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._cancel_event: asyncio.Event | None = None
        self._capture_state: Any = None
        self._trace_root: Path | None = None
        self._trace_stats: dict[str, Any] | None = None

    @property
    def trace_stats(self) -> dict[str, Any] | None:
        """Return finalized Codex rollout trace statistics, if any."""
        return self._trace_stats

    def attach_capture(self, state: Any | None, conversation_id: str = "") -> None:
        """Enable native Codex rollout tracing for ``--record-trajectory``."""
        del conversation_id
        self._trace_stats = None
        self._mcp.bind_state(state)
        if state is None or state.get_task() is None:
            self._capture_state = None
            self._trace_root = None
            return
        self._capture_state = state
        self._trace_root = state.trajectory_dir / "codex" / uuid.uuid4().hex

    def resolve_cwd(self) -> str:
        """Return the resolved working directory, creating a temp dir if needed."""
        if self._explicit_cwd is not None:
            return self._explicit_cwd
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="rpent_stateless_codex_"
            )
        return self._temp_dir.name

    def cancel(self) -> None:
        """Cancel any active turn and signal its async wait loop."""
        with self._turn_lock:
            self._cancelled = True
            cancel_event, loop = self._cancel_event, self._active_loop
        if cancel_event is not None and loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(cancel_event.set)

    @staticmethod
    async def _safe_interrupt(turn: Any, *, timeout_s: float | None = None) -> bool:
        effective = _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
        loop = asyncio.get_running_loop()
        try:
            await _await_with_cancel_and_deadline(
                turn.interrupt(), None, loop.time() + effective, loop
            )
            return True
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning("Codex turn.interrupt() timed out after %.1fs", effective)
            return False
        except Exception as exc:
            if getattr(exc, "message", None) == "no active turn to interrupt":
                return True
            logger.warning("Codex turn.interrupt() failed: %s", exc)
            return False

    async def _interrupt_once(self, turn_obj: Any, state: _CodexTurnState) -> None:
        if not state.interrupt_sent and turn_obj is not None:
            state.interrupt_sent = True
            if not await self._safe_interrupt(turn_obj):
                state.cleanup_incomplete = True

    async def teardown_runtime_async(
        self, *, timeout_s: float | None = None, raise_errors: bool = False
    ) -> bool:
        """Close the active ``AsyncCodex`` client and stop the MCP bridge."""
        effective = _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + effective
        first_error: Exception | None = None
        incomplete = False
        cancelled: BaseException | None = None

        async def _run_step(
            label: str, coro: Any, step_deadline: float | None = None
        ) -> bool:
            nonlocal first_error, incomplete, cancelled
            eff_deadline = deadline if step_deadline is None else step_deadline
            try:
                await _await_with_cancel_and_deadline(coro, None, eff_deadline, loop)
                return True
            except (asyncio.TimeoutError, TimeoutError):
                msg = f"{label} timed out after {effective:.1f}s"
                logger.warning("%s", msg)
                first_error = first_error or TimeoutError(msg)
            except asyncio.CancelledError as exc:
                cancelled, incomplete = cancelled or exc, True
                return False
            except Exception as exc:
                logger.warning("%s failed: %s", label, exc)
                first_error = first_error or exc
            incomplete = True
            return False

        if (codex := self._codex) is not None and await _run_step(
            "Codex close()", codex.close()
        ):
            self._codex = None
        if self._mcp.is_running:
            rem_mcp = max(min(2.0, effective), deadline - loop.time())
            mcp_deadline = loop.time() + rem_mcp
            await _run_step(
                "Codex MCP server stop()",
                asyncio.to_thread(self._mcp.stop, wait_s=rem_mcp),
                step_deadline=mcp_deadline,
            )
        if cancelled is not None:
            raise cancelled
        if raise_errors and first_error is not None:
            raise first_error
        return not incomplete

    async def ensure_runtime_async(
        self,
        cancel_event: asyncio.Event | None,
        deadline: float | None,
        loop: asyncio.AbstractEventLoop,
    ) -> Any:
        """Ensure the MCP bridge and ``AsyncCodex`` client are ready for a turn."""
        import openai_codex

        _check_cancel_deadline(cancel_event, deadline, loop)

        async def _wait(coro: Any) -> Any:
            return await _await_with_cancel_and_deadline(
                coro, cancel_event, deadline, loop
            )

        if self._needs_reset:
            self._mcp.bind_gate(None)
            if self._codex is not None or self._mcp.is_running:
                rem = None if deadline is None else max(0.01, deadline - loop.time())
                budget = (
                    _CLEANUP_TIMEOUT_S if rem is None else min(_CLEANUP_TIMEOUT_S, rem)
                )
                try:
                    cleaned = await _wait(self.teardown_runtime_async(timeout_s=budget))
                except (asyncio.TimeoutError, TimeoutError):
                    _check_cancel_deadline(cancel_event, deadline, loop)
                    cleaned = False
                if not cleaned or self._codex is not None or self._mcp.is_running:
                    _check_cancel_deadline(cancel_event, deadline, loop)
                    raise _ResetCleanupError(
                        "Codex runtime reset failed: previous SDK or MCP server "
                        "did not shut down cleanly"
                    )
            self._needs_reset = False

        if not self._mcp.is_running:
            start_id = self._mcp.prepare_start()
            try:
                await _wait(asyncio.to_thread(self._mcp.start, start_id))
            except BaseException:
                self._mcp.cancel_start(start_id)
                self._needs_reset = True
                raise

        if self._codex is None:
            _check_cancel_deadline(cancel_event, deadline, loop)
            cfg = build_stateless_codex_config(
                mcp_url=self._mcp.url,
                base_url=self.base_url,
                api_key=self.api_key,
                cwd=self.resolve_cwd(),
                sandbox=self.sandbox,
                trace_root=self._trace_root,
            )
            self._codex = openai_codex.AsyncCodex(cfg)
        return self._codex

    async def aclose(self) -> None:
        """Close the transport session, finalize trace capture, and clean temp cwd."""
        with self._turn_lock:
            self._closed = True
        self.cancel()
        first_error: Exception | None = None
        try:
            if self._codex is not None or self._mcp.is_running:
                await self.teardown_runtime_async(raise_errors=True)
        except Exception as exc:
            first_error = exc
        finally:
            capture_state, self._capture_state = self._capture_state, None
            trace_root, self._trace_root = self._trace_root, None
            if capture_state is not None and trace_root is not None:
                try:
                    from rpent.session.codex_capture import finalize_codex_capture

                    self._trace_stats = finalize_codex_capture(
                        capture_state, trace_root
                    )
                except Exception as exc:
                    logger.warning("Codex trace capture finalization failed: %s", exc)
            temp_dir, self._temp_dir = self._temp_dir, None
            if temp_dir is not None:
                try:
                    temp_dir.cleanup()
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    async def _drain_cancelled_stream(
        self,
        stream_iter: Any,
        pending_box: list[asyncio.Task[Any] | None],
        active_turn: Any,
        state: _CodexTurnState,
        deadline: float,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        await self._interrupt_once(active_turn, state)
        drain_end = min(deadline, loop.time() + min(1.0, _CLEANUP_TIMEOUT_S))
        while not state.turn_finished and (rem := drain_end - loop.time()) > 0:
            if pending_box[0] is None:
                pending_box[0] = asyncio.create_task(stream_iter.__anext__())
            if await _wait_task_or_cancel(pending_box[0], None, rem) != "done":
                break
            task, pending_box[0] = pending_box[0], None
            try:
                apply_drain_event(task.result(), state)
            except (StopAsyncIteration, Exception):
                break
        if not state.turn_finished:
            self._needs_reset = True

    async def _read_turn_stream(
        self,
        active_turn: Any,
        state: _CodexTurnState,
        tools: _ToolGate,
        cancel_event: asyncio.Event,
        deadline: float,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        stream_iter = aiter(active_turn.stream())
        pending_box: list[asyncio.Task[Any] | None] = [None]
        post_int_deadline: float | None = None

        async def _interrupt_post_accept() -> None:
            nonlocal post_int_deadline
            if state.interrupted_after_accept:
                return
            await self._interrupt_once(active_turn, state)
            state.interrupted_after_accept = True
            post_int_deadline = min(deadline, loop.time() + _POST_INTERRUPT_TIMEOUT_S)

        try:
            try:
                while True:
                    if cancel_event.is_set():
                        await self._drain_cancelled_stream(
                            stream_iter,
                            pending_box,
                            active_turn,
                            state,
                            deadline,
                            loop,
                        )
                        break
                    wait_deadline = (
                        post_int_deadline
                        if state.interrupted_after_accept
                        and post_int_deadline is not None
                        else deadline
                    )
                    if (rem := wait_deadline - loop.time()) <= 0:
                        outcome = "timeout"
                    else:
                        if pending_box[0] is None:
                            pending_box[0] = asyncio.create_task(
                                stream_iter.__anext__()
                            )
                        outcome = await _wait_task_or_cancel(
                            pending_box[0], cancel_event, rem
                        )
                    if outcome == "cancelled":
                        continue
                    if outcome == "timeout":
                        state.timed_out = self._needs_reset = True
                        if not state.interrupted_after_accept:
                            await self._interrupt_once(active_turn, state)
                        break

                    assert pending_box[0] is not None
                    task, pending_box[0] = pending_box[0], None
                    try:
                        event = task.result()
                    except StopAsyncIteration:
                        break

                    action = dispatch_stream_event(event, state, tools)
                    if action == "break":
                        break
                    if action == "abort_capacity":
                        self._needs_reset = True
                        await self._interrupt_once(active_turn, state)
                        break
                    if action == "interrupt":
                        await _interrupt_post_accept()
            except asyncio.CancelledError:
                drain_task = asyncio.create_task(
                    self._drain_cancelled_stream(
                        stream_iter, pending_box, active_turn, state, deadline, loop
                    )
                )
                with contextlib.suppress(asyncio.CancelledError):
                    await _wait_for_cleanup(drain_task)
                raise
        finally:
            pending_finished = True
            if pending_box[0] is not None:
                pending_finished = await _cancel_and_reap(
                    pending_box[0], _STREAM_CLEANUP_GRACE_S
                )
                if not pending_finished:
                    self._needs_reset = True
                    logger.warning(
                        "Codex turn stream __anext__() did not finish within "
                        "%.1fs; skipping stream_iter.aclose() and resetting runtime",
                        _STREAM_CLEANUP_GRACE_S,
                    )
            aclose = getattr(stream_iter, "aclose", None)
            if pending_finished and callable(aclose):
                try:
                    await _await_with_cancel_and_deadline(
                        aclose(),
                        None,
                        loop.time() + _STREAM_CLEANUP_GRACE_S,
                        loop,
                        grace_s=_STREAM_CLEANUP_GRACE_S,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    self._needs_reset = True
                except Exception as exc:
                    self._needs_reset = True
                    logger.warning("Codex turn stream_iter.aclose() failed: %s", exc)

    async def run_turn(
        self,
        *,
        base_instructions: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        pre_turn_hook: PreTurnHook | None = None,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Run one ephemeral Codex thread/turn with ``tools`` bound over MCP."""
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")

        with self._turn_lock:
            if self._closed or self._cancelled:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )
            loop = asyncio.get_running_loop()
            cancel_event = asyncio.Event()
            self._active_loop, self._cancel_event = loop, cancel_event

        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        from rpent.planner._codex_shared import _resolve_sandbox

        started = time.monotonic()
        deadline = loop.time() + eff_timeout
        state = _CodexTurnState()

        async def _wait(coro: Any) -> Any:
            return await _await_with_cancel_and_deadline(
                coro, cancel_event, deadline, loop
            )

        result: BackendTurnResult | None = None
        needs_reset = False
        try:
            codex = await self.ensure_runtime_async(cancel_event, deadline, loop)
            self._mcp.bind_gate(tools)

            common_kwargs: dict[str, Any] = {
                "approval_mode": openai_codex.ApprovalMode.deny_all,
                "cwd": self.resolve_cwd(),
                "model": self.model,
                "sandbox": _resolve_sandbox(self.sandbox),
                **({"service_tier": self.service_tier} if self.service_tier else {}),
            }
            thread = await _wait(
                codex.thread_start(
                    **common_kwargs,
                    ephemeral=True,
                    base_instructions=base_instructions or None,
                )
            )
            state.thread_id = str(get_field(thread, "id", "") or "") or None

            if pre_turn_hook is not None:
                await _wait(pre_turn_hook(codex, state.thread_id or ""))

            active_turn = await _wait(
                thread.turn(
                    turn_input,
                    **common_kwargs,
                    effort=getattr(ReasoningEffort, self.reasoning_effort),
                )
            )

            await self._read_turn_stream(
                active_turn,
                state,
                tools,
                cancel_event,
                deadline,
                loop,
            )
        except asyncio.CancelledError as exc:
            current = asyncio.current_task()
            if (
                current is not None
                and hasattr(current, "cancelling")
                and current.cancelling() > 0
                and not cancel_event.is_set()
            ):
                needs_reset = True
                raise
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        except Exception as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        else:
            result, needs_reset = resolve_turn_result(
                state,
                tools,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
                cancelled=cancel_event.is_set(),
            )
        finally:
            if (
                result is None
                or result.status != "completed"
                or tools.accepted_code is None
            ):
                accepted_cap = tools.accepted_tool_capture
                if accepted_cap is not None and not accepted_cap.finished:
                    accepted_cap.finish("cancelled")
                tools.accepted_tool_capture = None
            tools.close()
            self._mcp.bind_gate(None)
            with self._turn_lock:
                self._cancel_event = self._active_loop = None
            if needs_reset:
                self._needs_reset = True
        return result

    @staticmethod
    def _reject_operator_tools(source: Any) -> None:
        names = source.operator_tool_names()
        if names:
            joined = ", ".join(names)
            raise ValueError(
                f"Stateless Codex planner does not support operator tools ({joined}); "
                "use --planner api instead."
            )

    def validate_policy_tools(self, policy_tools: Any) -> None:
        """Reject unsupported operator tools before starting a stateless Codex solve."""
        self._reject_operator_tools(policy_tools)

    def adapt_system_prompt(
        self, raw_system_prompt: str, *, has_operator_tools: bool = False
    ) -> str:
        """Adapt the shared stateless system prompt for Codex MCP transport."""
        if not raw_system_prompt:
            return ""
        return adapt_stateless_system_prompt(
            raw_system_prompt,
            transport="codex",
            python_tool_format=False,
            has_operator_tools=has_operator_tools,
        )

    async def _run_transport_turn(
        self,
        *,
        base_instructions: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        timeout_s: float | None = None,
        pre_turn_hook: PreTurnHook | None = None,
    ) -> BackendTurnResult:
        self._reject_operator_tools(tools)
        return await self.run_turn(
            base_instructions=base_instructions,
            turn_input=turn_input,
            tools=tools,
            pre_turn_hook=pre_turn_hook,
            timeout_s=timeout_s,
        )


class CodexTextBackend(_BaseCodexBackend):
    """Stateless text-flattening submission backend over ephemeral Codex SDK threads."""

    transport_name = "codex"
    capability: Capability = Capability.PROMPT_ONLY

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Flatten ``request`` into a text/image turn and run over Codex transport."""
        turn_input = _flatten_request_to_turn_input(request, no_images=self.no_images)
        return await self._run_transport_turn(
            base_instructions=request.system or None,
            turn_input=turn_input,
            tools=tools,
            timeout_s=timeout_s,
        )


class CodexItemsBackend(_BaseCodexBackend):
    """Full-capability Codex backend injecting structured history via ``thread/inject_items``."""

    transport_name = "codex-items"
    capability: Capability = Capability.FULL

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Inject structured history via ``thread/inject_items`` and run the turn."""
        payload = request_to_responses_payload(
            request, include_images=not self.no_images
        )

        pre_turn_hook: PreTurnHook | None = None
        if payload.injected_items:
            injected_list = list(payload.injected_items)

            async def _inject_hook(client: Any, thread_id: str) -> None:
                await _inject_items(client, thread_id, injected_list)

            pre_turn_hook = _inject_hook

        turn_item = payload.final_user_item or Item(
            role="user", parts=(TextPart("Continue."),)
        )
        turn_input = _flatten_request_to_turn_input(
            Request(system="", items=(turn_item,)),
            no_images=self.no_images,
        )

        return await self._run_transport_turn(
            base_instructions=payload.base_instructions or None,
            turn_input=turn_input,
            tools=tools,
            timeout_s=timeout_s,
            pre_turn_hook=pre_turn_hook,
        )


__all__ = [
    "CodexItemsBackend",
    "CodexTextBackend",
    "DEFAULT_CODEX_STATELESS_EFFORT",
    "DEFAULT_CODEX_TURN_TIMEOUT_S",
]
