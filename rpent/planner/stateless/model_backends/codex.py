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

"""Stateless Codex SDK backends (text-flattened and structured-items)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    _wait_for_cleanup,
    add_mcp_prefix,
)
from rpent.planner.context.adapters import (
    _tool_call_arguments_json,
    request_to_responses_payload,
)
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ImagePart,
    InvalidRequestError,
    Item,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    format_tool_result_content,
    infer_image_media_type,
)
from rpent.planner.stateless._types import (
    BackendTurnResult,
    external_cancel_requested,
    uncancel_current_task,
)
from rpent.planner.stateless.model_backends._codex_runtime import (
    _CodexTurnState,
    _McpBridge,
    _reject_host_mcp_servers,
    build_exception_result,
    build_stateless_codex_config,
    dispatch_stream_event,
    resolve_turn_result,
)
from rpent.planner.utils.sdk import get_field
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.stateless.gate import _ToolGate

logger = get_logger("stateless.codex")

DEFAULT_CODEX_STATELESS_EFFORT = "high"
DEFAULT_CODEX_TURN_TIMEOUT_S = 300.0
_POST_INTERRUPT_TIMEOUT_S = 15.0
_CLEANUP_TIMEOUT_S = 5.0

PreTurnHook = Callable[[Any, str], Awaitable[None]]


def _resolve_inject_requester(
    codex: Any,
) -> tuple[Callable[..., Awaitable[Any]], type[Any], type[Any], type[Any]]:
    """Resolve Codex ``thread/inject_items`` RPC requester and schema models."""
    import openai_codex

    try:
        sdk_version = str(openai_codex.__version__)
    except AttributeError:
        sdk_version = "unknown"
    try:
        from openai_codex.generated.v2_all import (
            ResponseItem,
            ThreadInjectItemsParams,
            ThreadInjectItemsResponse,
        )

        request = codex._client.request
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"openai_codex=={sdk_version} does not expose thread/inject_items "
            f"RPC support ({type(exc).__name__}: {exc})"
        ) from exc
    if not callable(request):
        raise RuntimeError(
            f"openai_codex=={sdk_version} does not expose a callable "
            "codex._client.request for thread/inject_items"
        )
    return request, ResponseItem, ThreadInjectItemsParams, ThreadInjectItemsResponse


async def _inject_items(
    client: Any,
    thread_id: str,
    items: Sequence[dict[str, Any]],
) -> None:
    """Invoke Codex ``thread/inject_items`` RPC for non-empty ``items``."""
    if not thread_id:
        raise ValueError("thread_id must be a non-empty string")
    request, response_item_cls, params_cls, response_cls = _resolve_inject_requester(
        client
    )
    item_list = list(items)
    for item in item_list:
        response_item_cls.model_validate(item)
    params: dict[str, Any] = {"threadId": thread_id, "items": item_list}
    params_cls.model_validate(params)
    await request(
        "thread/inject_items",
        params,
        response_model=response_cls,
    )


def _user_item_to_turn_input(item: Item, *, no_images: bool) -> list[dict[str, Any]]:
    """Validate and convert a final user ``Item`` into Codex turn entries."""
    if item.role != "user":
        raise InvalidRequestError(
            f"CodexItemsBackend requires final turn item with role='user', "
            f"got {item.role!r}"
        )
    for part in item.parts:
        if not isinstance(part, (TextPart, ImagePart)):
            raise InvalidRequestError(
                "CodexItemsBackend final user item only supports TextPart and "
                f"ImagePart, got {type(part).__name__}"
            )
    return _flatten_request_to_turn_input(
        Request(system="", items=(item,)),
        no_images=no_images,
    )


def _flatten_request_to_turn_input(
    request: Request, *, no_images: bool
) -> list[dict[str, Any]]:
    """Flatten ``Request.items`` into an ordered list of text/image entries."""
    entries: list[dict[str, Any]] = []
    text_buf: list[str] = []
    saw_image = False
    multi_item = len(request.items) > 1

    def _flush_text() -> None:
        if text_buf:
            entries.append({"type": "text", "text": "".join(text_buf)})
            text_buf.clear()

    for idx, item in enumerate(request.items):
        if multi_item and idx > 0:
            text_buf.append("\n\n")
        prev_structured = False
        for part in item.parts:
            if isinstance(part, TextPart) and part.text:
                if prev_structured and text_buf and not text_buf[-1].endswith("\n"):
                    text_buf.append("\n")
                text_buf.append(part.text)
                prev_structured = False
            elif isinstance(part, ThinkingPart) and part.text:
                if text_buf and not text_buf[-1].endswith("\n"):
                    text_buf.append("\n")
                text_buf.append(f"[Thinking]\n{part.text}")
                prev_structured = True
            elif isinstance(part, ToolCallPart):
                if text_buf and not text_buf[-1].endswith("\n"):
                    text_buf.append("\n")
                args_json = _tool_call_arguments_json(part)
                text_buf.append(
                    f"[Tool Call: {part.name} (id={part.call_id})]\n{args_json}"
                )
                prev_structured = True
            elif isinstance(part, ToolResultPart):
                if text_buf and not text_buf[-1].endswith("\n"):
                    text_buf.append("\n")
                body = format_tool_result_content(part.content)
                status = " error" if part.is_error else ""
                text_buf.append(
                    f"[Tool Result{status}: {part.name} (id={part.call_id})]\n{body}"
                )
                prev_structured = True
            elif isinstance(part, ImagePart) and part.data:
                saw_image = True
                if no_images:
                    continue
                prev_structured = False
                if part.label:
                    text_buf.append(
                        f"\n[{part.label}]\n" if text_buf else f"[{part.label}]"
                    )
                _flush_text()
                media_type = part.media_type or infer_image_media_type(part.data)
                b64 = base64.b64encode(part.data).decode("ascii")
                entries.append(
                    {"type": "image", "url": f"data:{media_type};base64,{b64}"}
                )

    _flush_text()
    if not entries:
        text = "[images omitted]" if (no_images and saw_image) else ""
        entries.append({"type": "text", "text": text})
    return entries


def _to_codex_sdk_input(entries: list[dict[str, Any]], openai_codex: Any) -> list[Any]:
    """Convert flattened turn entries to ``openai_codex.TextInput`` / ``ImageInput``."""
    sdk_items: list[Any] = []
    for entry in entries:
        if entry["type"] == "image":
            sdk_items.append(openai_codex.ImageInput(entry["url"]))
        else:
            sdk_items.append(openai_codex.TextInput(entry["text"]))
    return sdk_items


class _BaseCodexBackend:
    """Shared ephemeral Codex SDK + MCP transport and lifecycle for stateless backends."""

    transport_name = "codex"
    submission_tool_name = f"tools.mcp__rpent__{PYTHON_TOOL_NAME}"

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
        if (
            isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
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
        self._codex_started = False
        self._needs_reset = False
        self._cancelled = False
        self._closed = False
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._capture_state: Any = None
        self._trace_root: Path | None = None
        self._trace_stats: dict[str, Any] | None = None

    def extra_stats(self) -> dict[str, Any]:
        """Return finalized Codex rollout trace stats when captured."""
        return (
            {"codex_trace": self._trace_stats} if self._trace_stats is not None else {}
        )

    def attach_capture(self, state: Any | None, conversation_id: str = "") -> None:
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
        if self._explicit_cwd is not None:
            return self._explicit_cwd
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="rpent_stateless_codex_"
            )
        return self._temp_dir.name

    def cancel(self) -> None:
        with self._turn_lock:
            already_cancelled = self._cancelled
            self._cancelled = True
            loop, task = self._active_loop, self._active_task
        if (
            not already_cancelled
            and loop is not None
            and task is not None
            and not loop.is_closed()
        ):
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def adapt_system_prompt(self, raw_system_prompt: str) -> str:
        if not raw_system_prompt:
            return ""
        return adapt_stateless_system_prompt(
            raw_system_prompt, transport="codex", python_tool_format=False
        )

    @staticmethod
    async def _safe_interrupt(turn: Any) -> bool:
        try:
            await asyncio.wait_for(turn.interrupt(), timeout=_CLEANUP_TIMEOUT_S)
            return True
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning("Codex turn.interrupt() timed out")
            return False
        except Exception as exc:
            if getattr(exc, "message", None) == "no active turn to interrupt":
                return True
            logger.warning("Codex turn.interrupt() failed: %s", exc)
            return False

    async def _teardown_runtime(self, *, raise_errors: bool = False) -> None:
        first_error: Exception | None = None
        if (codex := self._codex) is not None:
            try:
                await asyncio.wait_for(codex.close(), timeout=_CLEANUP_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Codex close() failed: %s", exc)
                first_error = first_error or exc
            else:
                self._codex = None
        if self._mcp.is_running:
            try:
                await asyncio.to_thread(self._mcp.stop, wait_s=_CLEANUP_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Codex MCP server stop() failed: %s", exc)
                first_error = first_error or exc
        if raise_errors and first_error is not None:
            raise first_error

    async def _ensure_runtime(self) -> Any:
        import openai_codex

        if self._needs_reset:
            self._mcp.bind_gate(None)
            await self._teardown_runtime(raise_errors=True)
            self._needs_reset = False

        cwd = self.resolve_cwd()
        if self._codex is None:
            # Validate host MCP isolation before binding a local HTTP server.
            _reject_host_mcp_servers(cwd)

        started_mcp = False
        if self._mcp.url is None:
            await asyncio.to_thread(self._mcp.start)
            started_mcp = True

        if self._codex is None:
            mcp_url = self._mcp.url
            if mcp_url is None:
                raise RuntimeError("Codex MCP server did not expose a URL")
            try:
                cfg = build_stateless_codex_config(
                    mcp_url=mcp_url,
                    base_url=self.base_url,
                    api_key=self.api_key,
                    cwd=cwd,
                    sandbox=self.sandbox,
                    trace_root=self._trace_root,
                    validate_host_mcp=False,
                )
                self._codex = openai_codex.AsyncCodex(cfg)
                self._codex_started = True
            except BaseException:
                if started_mcp and self._mcp.is_running:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            self._mcp.stop, wait_s=_CLEANUP_TIMEOUT_S
                        )
                raise
        return self._codex

    async def aclose(self) -> None:
        with self._turn_lock:
            self._closed = True
            active_loop, active_task = self._active_loop, self._active_task
        self.cancel()
        if (
            active_task is not None
            and active_loop is asyncio.get_running_loop()
            and not active_task.done()
        ):
            with contextlib.suppress(BaseException):
                await _wait_for_cleanup(active_task)
        first_error: Exception | None = None
        try:
            if self._codex is not None or self._mcp.is_running:
                await self._teardown_runtime(raise_errors=True)
        except Exception as exc:
            first_error = exc
        finally:
            capture_state, self._capture_state = self._capture_state, None
            trace_root, self._trace_root = self._trace_root, None
            codex_started, self._codex_started = self._codex_started, False
            if codex_started and capture_state is not None and trace_root is not None:
                try:
                    import openai_codex

                    from rpent.session.codex_capture import finalize_codex_capture

                    skip_reason = (
                        f"codex close failed: {type(first_error).__name__}: {first_error}"
                        if first_error is not None
                        else None
                    )
                    capture_stats = finalize_codex_capture(
                        capture_state, trace_root, skip_reason=skip_reason
                    )
                    self._trace_stats = {
                        "sdk_version": getattr(openai_codex, "__version__", "unknown"),
                        **capture_stats,
                    }
                except Exception as exc:
                    logger.warning("Codex trace capture finalization failed: %s", exc)
            temp_dir, self._temp_dir = self._temp_dir, None
            if temp_dir is not None:
                with contextlib.suppress(Exception):
                    temp_dir.cleanup()
        if first_error is not None:
            raise first_error

    async def _stream_turn(
        self, active_turn: Any, state: _CodexTurnState, tools: _ToolGate
    ) -> None:
        stream_iter = aiter(active_turn.stream())
        post_interrupt_deadline: float | None = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                if post_interrupt_deadline is not None:
                    rem = post_interrupt_deadline - loop.time()
                    if rem <= 0:
                        self._needs_reset = True
                        state.cleanup_incomplete = True
                        break
                    try:
                        event = await asyncio.wait_for(anext(stream_iter), timeout=rem)
                    except StopAsyncIteration:
                        break
                    except (asyncio.TimeoutError, TimeoutError):
                        self._needs_reset = True
                        state.cleanup_incomplete = True
                        break
                else:
                    try:
                        event = await anext(stream_iter)
                    except StopAsyncIteration:
                        break

                action = dispatch_stream_event(event, state, tools)
                if action == "break":
                    break
                if action == "interrupt" and not state.interrupt_sent:
                    state.interrupt_sent = True
                    if not await self._safe_interrupt(active_turn):
                        state.cleanup_incomplete = True
                    post_interrupt_deadline = loop.time() + _POST_INTERRUPT_TIMEOUT_S
        except asyncio.CancelledError:
            if not state.interrupt_sent:
                state.interrupt_sent = True
                with contextlib.suppress(BaseException):
                    await asyncio.shield(self._safe_interrupt(active_turn))
            self._needs_reset = True
            raise
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(aclose(), timeout=0.5)

    async def _run_turn_inner(
        self,
        *,
        base_instructions: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        state: _CodexTurnState,
        pre_turn_hook: PreTurnHook | None = None,
    ) -> Exception | None:
        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        from rpent.planner._codex_shared import _resolve_sandbox

        try:
            try:
                codex = await self._ensure_runtime()
            except Exception as exc:
                if self._needs_reset:
                    state.cleanup_incomplete = True
                return exc
            self._mcp.bind_gate(tools)
            common_kwargs: dict[str, Any] = {
                "approval_mode": openai_codex.ApprovalMode.deny_all,
                "cwd": self.resolve_cwd(),
                "model": self.model,
                "sandbox": _resolve_sandbox(self.sandbox),
                **({"service_tier": self.service_tier} if self.service_tier else {}),
            }
            thread = await codex.thread_start(
                **common_kwargs,
                ephemeral=True,
                base_instructions=base_instructions or None,
            )
            state.thread_id = str(get_field(thread, "id", "") or "") or None
            if not state.thread_id:
                raise RuntimeError("Codex thread_start did not return a thread id")
            if pre_turn_hook is not None:
                await pre_turn_hook(codex, state.thread_id)
            active_turn = await thread.turn(
                _to_codex_sdk_input(turn_input, openai_codex),
                **common_kwargs,
                effort=getattr(ReasoningEffort, self.reasoning_effort),
            )
            await self._stream_turn(active_turn, state, tools)
        except Exception as exc:
            return exc
        return None

    async def _run_transport_turn(
        self,
        *,
        base_instructions: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        timeout_s: float | None = None,
        pre_turn_hook: PreTurnHook | None = None,
    ) -> BackendTurnResult:
        """Execute one ephemeral Codex thread/turn with optional ``pre_turn_hook``."""
        if isinstance(timeout_s, bool):
            raise ValueError("timeout_s must be finite and positive")
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")

        loop = asyncio.get_running_loop()
        started = time.monotonic()
        state = _CodexTurnState()

        with self._turn_lock:
            if self._closed or self._cancelled:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )
            inner_task = asyncio.create_task(
                self._run_turn_inner(
                    base_instructions=base_instructions,
                    turn_input=turn_input,
                    tools=tools,
                    state=state,
                    pre_turn_hook=pre_turn_hook,
                )
            )
            self._active_loop, self._active_task = loop, inner_task

        result: BackendTurnResult | None = None
        needs_reset = False
        try:
            inner_exc = await asyncio.wait_for(inner_task, timeout=eff_timeout)
        except asyncio.CancelledError as exc:
            if not inner_task.done():
                inner_task.cancel()
                with contextlib.suppress(BaseException):
                    await _wait_for_cleanup(inner_task)
            if external_cancel_requested(cancel_requested=self._cancelled):
                needs_reset = True
                raise
            uncancel_current_task()
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        except (asyncio.TimeoutError, TimeoutError) as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
                is_turn_timeout=True,
            )
        except Exception as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        else:
            if inner_exc is not None:
                result, needs_reset = build_exception_result(
                    state,
                    inner_exc,
                    elapsed_s=round(time.monotonic() - started, 4),
                    timeout_s=eff_timeout,
                )
            else:
                result, needs_reset = resolve_turn_result(
                    state,
                    tools,
                    elapsed_s=round(time.monotonic() - started, 4),
                    timeout_s=eff_timeout,
                    cancelled=self._cancelled,
                )
        finally:
            if (
                result is None
                or result.status != "completed"
                or tools.accepted_code is None
            ):
                tools.abort_accepted_capture()
            tools.close()
            self._mcp.bind_gate(None)
            with self._turn_lock:
                self._active_loop = self._active_task = None
            if needs_reset:
                self._needs_reset = True
        return result


class CodexTextBackend(_BaseCodexBackend):
    """Stateless text-flattening submission backend over ephemeral Codex SDK threads."""

    transport_name = "codex"
    submission_tool_name = f"tools.mcp__rpent__{PYTHON_TOOL_NAME}"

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
    """Structured Codex backend injecting history items via ``thread/inject_items``."""

    transport_name = "codex-items"
    submission_tool_name = f"tools.mcp__rpent__{PYTHON_TOOL_NAME}"

    async def _ensure_runtime(self) -> Any:
        codex = await super()._ensure_runtime()
        try:
            _resolve_inject_requester(codex)
        except Exception:
            await self._teardown_runtime(raise_errors=False)
            raise
        return codex

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Inject structured history via ``thread/inject_items`` and run the turn."""
        payload = request_to_responses_payload(
            request,
            include_images=not self.no_images,
            tool_name_fn=add_mcp_prefix,
        )
        if payload.final_user_item is None:
            tools.abort_accepted_capture()
            tools.close()
            raise InvalidRequestError(
                "CodexItemsBackend requires Request.items to end with a 'user' item"
            )
        try:
            turn_input = _user_item_to_turn_input(
                payload.final_user_item, no_images=self.no_images
            )
        except InvalidRequestError:
            tools.abort_accepted_capture()
            tools.close()
            raise

        pre_turn_hook: PreTurnHook | None = None
        if payload.injected_items:
            injected_list = list(payload.injected_items)

            async def _inject_hook(client: Any, thread_id: str) -> None:
                await _inject_items(client, thread_id, injected_list)

            pre_turn_hook = _inject_hook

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
