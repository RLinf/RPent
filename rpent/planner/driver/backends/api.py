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

"""Async stateless code-submission backend over Pydantic AI / OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool

from rpent.planner.base import cancel_and_wait
from rpent.planner.context.adapters import request_to_pydantic_ai
from rpent.planner.context.strategy import Capability, Decision, Request
from rpent.planner.context.types import (
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_NAME,
    InputTokenBudgetExceeded,
    ToolCallPart,
    estimate_tokens,
)
from rpent.planner.driver._types import (
    BackendTurnResult,
    external_cancel_requested,
    uncancel_current_task,
)
from rpent.planner.driver.gate import (
    DEFAULT_MAX_SUBMISSION_RETRIES,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
    _ToolGate,
)
from rpent.planner.driver.retry import (
    classify_error,
    is_context_window_error,
    is_response_truncation,
)
from rpent.planner.model_settings import (
    ModelRequestOverrides,
    build_model_settings,
    should_omit_reasoning_effort,
)
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage
    from pydantic_ai.models import Model

    from rpent.session import EnvState

logger = get_logger("stateless.api")

_MAX_REPAIR_ATTEMPTS = DEFAULT_MAX_SUBMISSION_RETRIES
_MAX_OPERATOR_STEPS = 8
_DICT_ARGS_VALIDATOR = TypeAdapter(dict[str, Any]).validator


def _estimate_request_input_tokens(messages: Sequence[ModelMessage]) -> int:
    """Estimate input tokens across Pydantic AI request/response messages."""
    from pydantic_ai import BinaryContent
    from pydantic_ai import ToolCallPart as PydanticToolCallPart

    texts: list[str] = []
    image_count = 0
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, PydanticToolCallPart):
                args = (
                    part.args
                    if isinstance(part.args, str)
                    else json.dumps(part.args, ensure_ascii=False, default=str)
                )
                texts.append(
                    json.dumps(
                        {"name": part.tool_name, "arguments": args}, ensure_ascii=False
                    )
                )
                continue
            content = getattr(part, "content", None)
            for item in content if isinstance(content, (list, tuple)) else (content,):
                if isinstance(item, BinaryContent):
                    image_count += 1
                elif isinstance(item, str):
                    texts.append(item)
                elif item is not None:
                    texts.append(json.dumps(item, ensure_ascii=False, default=str))
    return estimate_tokens(*texts, image_count=image_count)


@dataclass
class _TurnUsage:
    started: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    assistant_texts: list[str] = field(default_factory=list)


def _extract_reasoning_tokens(usage: Any) -> int:
    details = getattr(usage, "details", None)
    if isinstance(details, dict):
        for key in ("reasoning_tokens", "thoughts_tokens", "thinking_tokens"):
            val = details.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return 0


def _build_tool_definitions(tools: _ToolGate) -> list[ToolDefinition]:
    defs: list[ToolDefinition] = [
        ToolDefinition(
            name=PYTHON_TOOL_NAME,
            description=PYTHON_TOOL_DESCRIPTION,
            parameters_json_schema=PYTHON_TOOL_SCHEMA,
        )
    ]
    seen_names = {PYTHON_TOOL_NAME}
    for tool in tools.operator_tools():
        if isinstance(tool, ToolDefinition):
            td = tool
        elif tool.name:
            td = ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=substitute(dict(tool.input_schema)),
            )
        else:
            continue
        if td.name not in seen_names:
            defs.append(td)
            seen_names.add(td.name)
    return defs


class _ToolGateToolset(AbstractToolset[None]):
    """Pydantic AI toolset routing all tool calls through ``ToolGate``."""

    def __init__(
        self,
        *,
        gate: _ToolGate,
        tool_defs: Sequence[ToolDefinition],
        capture: Any = None,
    ) -> None:
        self._gate = gate
        self._tool_defs = tuple(tool_defs)
        self._capture = capture
        self._call_seq = 0
        self.end_turn = False
        self.repair_attempts = 0
        self.operator_steps = 0

    @property
    def id(self) -> str | None:
        return "rpent-tool-gate"

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        return {
            td.name: ToolsetTool(
                toolset=self,
                tool_def=td,
                max_retries=DEFAULT_MAX_SUBMISSION_RETRIES,
                args_validator=_DICT_ARGS_VALIDATOR,
            )
            for td in self._tool_defs
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[None],
        tool: ToolsetTool[None],
    ) -> Any:
        self._call_seq += 1
        call_id = ctx.tool_call_id or f"call_{self._call_seq}"
        call_part = ToolCallPart(
            call_id=call_id,
            name=name,
            arguments=dict(tool_args) if isinstance(tool_args, Mapping) else {},
        )
        cap_handle = (
            self._capture.calls.get((ctx.run_id, ctx.run_step, call_id))
            if self._capture is not None
            else None
        )
        bind_ctx = (
            cap_handle.bind() if cap_handle is not None else contextlib.nullcontext()
        )
        with bind_ctx:
            worker = asyncio.create_task(
                asyncio.to_thread(self._gate.handle, call_part)
            )
            try:
                result_part, decision = await asyncio.shield(worker)
            except asyncio.CancelledError:
                drain_ok = False

                def _cancel_bounded() -> bool:
                    nonlocal drain_ok
                    drain_ok = bool(self._gate.cancel_active(5.0))
                    return drain_ok

                try:
                    drain_ok = bool(await cancel_and_wait(_cancel_bounded))
                except asyncio.CancelledError:
                    pass
                except BaseException:
                    drain_ok = False
                if drain_ok:
                    loop = asyncio.get_running_loop()
                    deadline = loop.time() + 2.0
                    while not worker.done():
                        rem = deadline - loop.time()
                        if rem <= 0:
                            break
                        try:
                            await asyncio.wait((worker,), timeout=rem)
                        except asyncio.CancelledError:
                            pass
                    if worker.done():
                        with contextlib.suppress(BaseException):
                            worker.result()
                    else:
                        drain_ok = False
                if not drain_ok:
                    self._gate.mark_worker_unreaped()
                if cap_handle is not None and not cap_handle.finished:
                    with contextlib.suppress(Exception):
                        cap_handle.finish("cancelled", "Cancelled during tool call.")
                raise
        content = result_part.content
        is_python = name == PYTHON_TOOL_NAME
        accepted = (
            is_python and isinstance(content, dict) and bool(content.get("accepted"))
        )

        if self._capture is not None:
            payload = content if isinstance(content, dict) else {"result": content}
            if accepted:
                self._gate.accepted_tool_capture = cap_handle
                if cap_handle is not None:
                    self._capture.feedback(ctx, "rpent.stateless.submission", payload)
                    self._capture.calls.pop((ctx.run_id, ctx.run_step, call_id), None)
            elif cap_handle is not None:
                kind = (
                    "rpent.stateless.submission"
                    if is_python
                    else "rpent.stateless.operator_tool"
                )
                self._capture.feedback(ctx, kind, payload)
                if not cap_handle.finished:
                    if is_python:
                        cap_handle.finish(
                            "failed", str(payload.get("error") or "rejected")
                        )
                    else:
                        raw_err = (
                            content.get("error")
                            if isinstance(content, dict) and result_part.is_error
                            else None
                        )
                        err_msg = str(raw_err) if raw_err is not None else None
                        cap_handle.finish(
                            "cancelled"
                            if payload.get("code") == "tool_cancelled"
                            else ("failed" if result_part.is_error else "completed"),
                            err_msg or "",
                        )

        if is_python:
            if not accepted:
                self.repair_attempts += 1
        else:
            self.operator_steps += 1

        if decision == Decision.END_TURN:
            self.end_turn = True

        return content


class ApiBackend:
    """Native async stateless submission backend over any Pydantic AI ``Model``."""

    transport_name = "api"
    submission_tool_name = PYTHON_TOOL_NAME
    capability = Capability.FULL
    supports_operator_tools: bool = True
    trace_stats: dict[str, Any] | None = None

    def __init__(
        self,
        *,
        model: Model,
        max_tokens: int = 8192,
        reasoning_effort: str = "none",
        model_overrides: ModelRequestOverrides | None = None,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        no_images: bool = False,
        timeout_s: float = 600.0,
    ) -> None:
        self.model = model
        self.model_name = str(model.model_name or "")
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.model_overrides = model_overrides
        self._tool_choice, _ = self._resolve_api_settings()
        self.max_input_tokens = max_input_tokens
        self.no_images = no_images
        self.timeout_s = timeout_s
        self._capture: Any = None
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._closed = False

    def attach_capture(self, state: EnvState | None, conversation_id: str) -> None:
        """Wrap the underlying model in ``CapturingModel`` for ``planners.jsonl``."""
        if state is None or state.get_task() is None:
            self._capture = None
            return
        from rpent.session.planner_capture import CapturingModel

        self._capture = CapturingModel(self.model, state, conversation_id)

    def cancel(self) -> None:
        """Cancel any active turn and mark the backend cancelled."""
        with self._active_lock:
            self._cancel_event.set()
            loop = self._active_loop
            task = self._active_task
        if loop is not None and task is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    async def aclose(self) -> None:
        """Close the backend and cancel any active turn."""
        with self._active_lock:
            self._closed = True
        self.cancel()

    def validate_policy_tools(self, policy_tools: Any) -> None:
        """Validate policy tools for API execution (no-op for API backend)."""
        return None

    def _resolve_api_settings(
        self, *, has_operator_tools: bool = False
    ) -> tuple[Literal["auto", "python"], Any]:
        from pydantic_ai.models.anthropic import AnthropicModel

        settings = build_model_settings(
            self.model,
            self.max_tokens,
            self.reasoning_effort,
            overrides=self.model_overrides,
            default_parallel_tool_calls=False,
            anthropic_cache_messages=False,
            include_thinking=True,
        )
        omit = should_omit_reasoning_effort(self.reasoning_effort, self.model_overrides)
        extra_thinking = (
            (self.model_overrides.extra_body or {}).get("thinking")
            if self.model_overrides is not None
            else None
        )
        thinking_enabled = (
            not omit and settings.get("thinking") not in (None, False)
        ) or (
            isinstance(extra_thinking, Mapping)
            and str(extra_thinking.get("type", "")).strip().lower() != "disabled"
        )
        if (
            self.model_overrides is not None
            and self.model_overrides.tool_choice == "auto"
        ):
            tool_choice: Literal["auto", "python"] = "auto"
        elif isinstance(self.model, AnthropicModel) and thinking_enabled:
            logger.debug(
                "Downgrading API tool_choice from 'python' to 'auto' for Anthropic "
                "model %r because extended thinking is enabled",
                self.model_name,
            )
            tool_choice = "auto"
        else:
            tool_choice = "python"
        tc_val: Any = (
            ("required" if has_operator_tools else [PYTHON_TOOL_NAME])
            if tool_choice == "python"
            else "auto"
        )
        return tool_choice, {**settings, "tool_choice": tc_val}

    def adapt_system_prompt(
        self, raw_system_prompt: str, *, has_operator_tools: bool = False
    ) -> str:
        """Adapt the shared stateless system prompt for the API transport."""
        return adapt_stateless_system_prompt(
            raw_system_prompt,
            transport=self.transport_name,
            python_tool_format=(self._tool_choice == "auto"),
            has_operator_tools=has_operator_tools,
        )

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Execute one stateless planner turn and return its result."""
        effective_timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)

        loop = asyncio.get_running_loop()
        usage = _TurnUsage()
        with self._active_lock:
            if self._cancel_event.is_set() or self._closed:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )
            inner_task = asyncio.create_task(
                self._submit_turn_inner(
                    request=request,
                    tools=tools,
                    usage=usage,
                )
            )
            self._active_loop = loop
            self._active_task = inner_task
        result: BackendTurnResult | None = None
        try:
            result = await asyncio.wait_for(
                inner_task,
                timeout=effective_timeout_s,
            )
            return result
        except asyncio.CancelledError:
            if not inner_task.done():
                inner_task.cancel()
                while not inner_task.done():
                    try:
                        await asyncio.shield(inner_task)
                    except asyncio.CancelledError:
                        if inner_task.done():
                            break
                    except Exception:
                        break
                with contextlib.suppress(BaseException):
                    inner_task.result()
            if not external_cancel_requested(
                cancel_requested=self._cancel_event.is_set()
            ):
                uncancel_current_task()
                return self._make_result(
                    code=None,
                    usage=usage,
                    status="cancelled",
                    error="cancelled",
                )
            raise
        except (asyncio.TimeoutError, TimeoutError):
            return self._make_result(
                code=None,
                usage=usage,
                status="error",
                error=f"TimeoutError: API turn timed out after {effective_timeout_s:g}s",
                retryable=True,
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
            with self._active_lock:
                self._active_loop = None
                self._active_task = None

    async def _submit_turn_inner(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        usage: _TurnUsage,
    ) -> BackendTurnResult:
        from pydantic_ai import TextPart as PydanticTextPart

        active_model = self._capture if self._capture is not None else self.model
        tool_defs = _build_tool_definitions(tools)
        has_operator_tools = any(td.name != PYTHON_TOOL_NAME for td in tool_defs)
        _, settings = self._resolve_api_settings(has_operator_tools=has_operator_tools)

        user_prompt, message_history = request_to_pydantic_ai(
            request,
            include_images=not self.no_images,
        )
        toolset = _ToolGateToolset(
            gate=tools,
            tool_defs=tool_defs,
            capture=self._capture,
        )

        # Pass settings via a callable: pydantic-ai rejects static
        # tool_choice=['python']/'required' on Agent(...) because output tools
        # are excluded from static tool_choice validation.
        agent: Agent[None, str] = Agent(
            model=active_model,
            toolsets=[toolset],
            model_settings=lambda _ctx: settings,
            retries=DEFAULT_MAX_SUBMISSION_RETRIES,
            defer_model_check=True,
        )

        active_run_id: str | None = None
        try:
            async with agent.iter(
                user_prompt=user_prompt,
                message_history=message_history,
            ) as run:
                active_run_id = run.run_id
                async for node in run:
                    if Agent.is_model_request_node(node):
                        if toolset.end_turn:
                            break
                        if toolset.repair_attempts > _MAX_REPAIR_ATTEMPTS:
                            return self._make_result(
                                code=None,
                                usage=usage,
                                status="invalid_submission",
                                error=(
                                    f"python submission failed validation after "
                                    f"{_MAX_REPAIR_ATTEMPTS + 1} attempts"
                                ),
                            )
                        if toolset.operator_steps > _MAX_OPERATOR_STEPS:
                            return self._make_result(
                                code=None,
                                usage=usage,
                                status="invalid_submission",
                                error=(
                                    f"operator tool calls exceeded limit "
                                    f"({_MAX_OPERATOR_STEPS}) without submitting python code"
                                ),
                            )
                        estimated = _estimate_request_input_tokens(
                            [*run.all_messages(), node.request],
                        )
                        if estimated > self.max_input_tokens:
                            partial = self._make_result(
                                code=None,
                                usage=usage,
                                status="token_window_exceeded",
                                error=(
                                    f"token_window_exceeded: estimated_input_tokens={estimated} "
                                    f"limit={self.max_input_tokens}"
                                ),
                            )
                            raise InputTokenBudgetExceeded(
                                estimated_tokens=estimated,
                                limit=self.max_input_tokens,
                                partial_result=partial,
                            )
                        if self._capture is not None:
                            self._capture.before_request(
                                SimpleNamespace(
                                    run_id=run.run_id,
                                    run_step=getattr(run.ctx.state, "run_step", 0) + 1,
                                )
                            )
                    elif Agent.is_call_tools_node(node):
                        usage.requests += 1
                        resp = node.model_response
                        if resp.usage is not None:
                            usage.input_tokens += int(resp.usage.input_tokens or 0)
                            usage.cached_input_tokens += int(
                                getattr(resp.usage, "cache_read_tokens", 0) or 0
                            )
                            usage.output_tokens += int(resp.usage.output_tokens or 0)
                            usage.reasoning_output_tokens += _extract_reasoning_tokens(
                                resp.usage
                            )
                        for part in resp.parts:
                            if isinstance(part, PydanticTextPart) and part.content:
                                usage.assistant_texts.append(part.content)
                        finish_reason = getattr(resp, "finish_reason", None)
                        if finish_reason not in {
                            None,
                            "stop",
                            "tool_call",
                            "tool_calls",
                        }:
                            is_truncated = finish_reason == "length"
                            err_msg = (
                                "model response truncated (finish_reason=length)"
                                if is_truncated
                                else f"unexpected model finish_reason={finish_reason!r}"
                            )
                            return self._make_result(
                                code=None,
                                usage=usage,
                                status="no_code",
                                error=err_msg,
                                metadata={
                                    "finish_reason": finish_reason,
                                    "no_code_reason": (
                                        "response_truncated"
                                        if is_truncated
                                        else "unexpected_finish_reason"
                                    ),
                                },
                            )
                    elif Agent.is_end_node(node):
                        break
        except asyncio.CancelledError:
            raise
        except InputTokenBudgetExceeded:
            raise
        except UnexpectedModelBehavior as exc:
            if is_response_truncation(exc):
                return self._make_result(
                    code=None,
                    usage=usage,
                    status="no_code",
                    error=f"{type(exc).__name__}: {exc}",
                    metadata={
                        "finish_reason": "length",
                        "no_code_reason": "response_truncated",
                    },
                )
            return self._make_result(
                code=None,
                usage=usage,
                status="invalid_submission",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            if is_context_window_error(exc):
                return self._make_result(
                    code=None,
                    usage=usage,
                    status="token_window_exceeded",
                    error=f"{type(exc).__name__}: {exc}",
                )
            kind, cap = classify_error(exc)
            return self._make_result(
                code=None,
                usage=usage,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                retryable=(kind == "transient" or cap),
                is_capacity=cap,
            )
        finally:
            if self._capture is not None and active_run_id is not None:
                self._capture.settle(active_run_id, "Stateless turn ended.")

        if tools.accepted_code is not None and tools.accepted_cell is not None:
            return self._make_result(
                code=tools.accepted_code,
                usage=usage,
                status="completed",
            )
        if tools.finish_result is not None or toolset.end_turn:
            return self._make_result(
                code=None,
                usage=usage,
                status="completed",
            )
        return self._make_result(
            code=None,
            usage=usage,
            status="no_code",
        )

    def _make_result(
        self,
        *,
        code: str | None,
        usage: _TurnUsage,
        status: str,
        error: str | None = None,
        retryable: bool = False,
        is_capacity: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> BackendTurnResult:
        assistant_text = "\n".join(usage.assistant_texts).strip() or None
        return BackendTurnResult(
            code=code,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_output_tokens=usage.reasoning_output_tokens,
            requests=usage.requests,
            status=status,
            error=error,
            retryable=retryable,
            is_capacity=is_capacity,
            assistant_text=assistant_text,
            elapsed_s=round(time.monotonic() - usage.started, 4),
            metadata=dict(metadata) if metadata is not None else {},
        )


__all__ = [
    "ApiBackend",
]
