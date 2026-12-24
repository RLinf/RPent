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
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool

from rpent.planner.api_loop import build_model_settings, stream_pydantic_ai_events
from rpent.planner.base import REASONING_EFFORTS, _wait_for_cleanup, cancel_and_wait
from rpent.planner.context.adapters import request_to_pydantic_ai
from rpent.planner.context.strategy import Request
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ToolCallPart,
)
from rpent.planner.stateless._types import (
    BackendTurnResult,
    external_cancel_requested,
    uncancel_current_task,
)
from rpent.planner.stateless.gate import (
    DEFAULT_MAX_SUBMISSION_RETRIES,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
    _ToolGate,
)
from rpent.planner.stateless.retry import (
    DEFAULT_TURN_TIMEOUT_S,
    classify_error,
    is_context_window_error,
    is_response_truncation,
)
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from rpent.session import EnvState

logger = get_logger("stateless.api")

_MAX_REPAIR_ATTEMPTS = DEFAULT_MAX_SUBMISSION_RETRIES
_DICT_ARGS_VALIDATOR = TypeAdapter(dict[str, Any]).validator


@dataclass
class _TurnUsage:
    started: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    assistant_texts: list[str] = field(default_factory=list)


def _supports_stream(model: Any) -> bool:
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.wrapper import WrapperModel

    while isinstance(model, WrapperModel):
        model = model.wrapped
    if isinstance(model, FunctionModel):
        return model.stream_function is not None
    return True


def _extract_reasoning_tokens(usage: Any) -> int:
    details = usage.details
    if isinstance(details, dict):
        for key in ("reasoning_tokens", "thoughts_tokens", "thinking_tokens"):
            val = details.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return 0


class _ToolGateToolset(AbstractToolset[None]):
    """Pydantic AI toolset routing ``python`` submissions through ``_ToolGate``."""

    def __init__(
        self, *, gate: _ToolGate, capture: Any = None, stream_toolkit: Any = None
    ) -> None:
        self._gate = gate
        self._capture = capture
        self._stream_toolkit = stream_toolkit
        self._tool_def = ToolDefinition(
            name=PYTHON_TOOL_NAME,
            description=PYTHON_TOOL_DESCRIPTION,
            parameters_json_schema=PYTHON_TOOL_SCHEMA,
        )
        self._call_seq = 0
        self.end_turn = False
        self.repair_attempts = 0

    @property
    def id(self) -> str | None:
        return "rpent-tool-gate"

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        return {
            PYTHON_TOOL_NAME: ToolsetTool(
                toolset=self,
                tool_def=self._tool_def,
                max_retries=DEFAULT_MAX_SUBMISSION_RETRIES,
                args_validator=_DICT_ARGS_VALIDATOR,
            )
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
        result_part, end_turn = self._gate.handle(call_part)
        content = result_part.content
        accepted = (
            name == PYTHON_TOOL_NAME
            and isinstance(content, dict)
            and bool(content.get("accepted"))
        )
        if not accepted and self._stream_toolkit is not None:
            await cancel_and_wait(self._stream_toolkit.abort_code_stream)
            if self._stream_toolkit.execution_uncertain:
                if isinstance(content, dict):
                    content = dict(content)
                    content["motion_attempted"] = True
                self._gate.close()
                end_turn = True

        if self._capture is not None and cap_handle is not None:
            payload = content if isinstance(content, dict) else {"result": content}
            self._capture.feedback(ctx, "rpent.stateless.submission", payload)
            if accepted:
                self._gate.attach_accepted_capture(
                    cap_handle,
                    expected_turn=int(payload["planner_turn"])
                    if isinstance(payload.get("planner_turn"), int)
                    else None,
                )
                self._capture.calls.pop((ctx.run_id, ctx.run_step, call_id), None)
            elif not cap_handle.finished:
                cap_handle.finish("failed", str(payload.get("error") or "rejected"))

        if name == PYTHON_TOOL_NAME and not accepted:
            self.repair_attempts += 1
        if end_turn:
            self.end_turn = True
        return content


class _CaptureCapability(AbstractCapability[None]):
    """Notify ``CapturingModel`` before each model request using Pydantic AI's real ctx."""

    def __init__(self, capture: Any) -> None:
        self._capture = capture

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self._capture.before_request(ctx)
        return request_context


_GOOGLE_THINKING_BUDGET_MAP: dict[str, int] = {
    "minimal": 128,
    "low": 2048,
    "medium": 8192,
    "high": 24576,
    "xhigh": 24576,
}


def _min_thinking_budget(model: Any, thinking: Any) -> int:
    if not isinstance(thinking, str):
        return 0
    from pydantic_ai.models.anthropic import (
        ANTHROPIC_THINKING_BUDGET_MAP,
        AnthropicModel,
    )
    from pydantic_ai.models.google import GoogleModel

    if isinstance(model, AnthropicModel) and not model.profile.get(
        "anthropic_supports_adaptive_thinking", False
    ):
        return int(ANTHROPIC_THINKING_BUDGET_MAP.get(thinking, 0))
    if isinstance(model, GoogleModel) and not model.profile.get(
        "google_supports_thinking_level", True
    ):
        return _GOOGLE_THINKING_BUDGET_MAP.get(thinking, 0)
    return 0


class ApiBackend:
    """Native async stateless submission backend over any Pydantic AI ``Model``."""

    transport_name = "api"
    submission_tool_name = PYTHON_TOOL_NAME

    def __init__(
        self,
        *,
        model: Model,
        max_tokens: int = 8192,
        reasoning_effort: str = "none",
        no_images: bool = False,
        timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if (
            isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        self.model = model
        self.model_name = str(model.model_name or "")
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self._tool_choice, self._settings = self._resolve_api_settings()
        self.no_images = no_images
        self.timeout_s = float(timeout_s)
        self._capture: Any = None
        self._stream_toolkit: Any = None
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._closed = False

    def extra_stats(self) -> Mapping[str, Any]:
        """Return backend-specific stats (none for API backend)."""
        return {}

    def attach_stream_toolkit(self, toolkit: Any) -> None:
        """Attach a ``CodePolicyTools`` target for streaming Python statements."""
        self._stream_toolkit = toolkit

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
            already_cancelled = self._cancel_event.is_set()
            self._cancel_event.set()
            loop = self._active_loop
            task = self._active_task
        if (
            not already_cancelled
            and loop is not None
            and task is not None
            and not loop.is_closed()
        ):
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    async def aclose(self) -> None:
        """Close the backend and cancel any active turn."""
        with self._active_lock:
            self._closed = True
        self.cancel()

    def _resolve_api_settings(self) -> tuple[Literal["auto", "python"], dict[str, Any]]:
        from pydantic_ai.models.anthropic import AnthropicModel

        base = dict(
            build_model_settings(self.model, self.max_tokens, self.reasoning_effort)
        )
        base["parallel_tool_calls"] = False
        if isinstance(self.model, AnthropicModel):
            base["anthropic_cache_messages"] = False
        thinking = False if self.reasoning_effort == "none" else self.reasoning_effort
        base["thinking"] = thinking
        thinking_budget = _min_thinking_budget(self.model, thinking)
        if thinking_budget > 0 and base["max_tokens"] <= thinking_budget:
            base["max_tokens"] = thinking_budget + self.max_tokens
        # Anthropic rejects forced tool_choice when extended thinking is enabled.
        tool_choice: Literal["auto", "python"] = (
            "auto"
            if isinstance(self.model, AnthropicModel) and thinking is not False
            else "python"
        )
        base["tool_choice"] = [PYTHON_TOOL_NAME] if tool_choice == "python" else "auto"
        return tool_choice, base

    def adapt_system_prompt(self, raw_system_prompt: str) -> str:
        """Adapt the shared stateless system prompt for the API transport."""
        return adapt_stateless_system_prompt(
            raw_system_prompt,
            transport=self.transport_name,
            python_tool_format=(self._tool_choice == "auto"),
        )

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Execute one stateless planner turn and return at most one Python cell."""
        if isinstance(timeout_s, bool):
            raise ValueError("timeout_s must be finite and positive")
        effective_timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(effective_timeout_s) or effective_timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        loop = asyncio.get_running_loop()
        usage = _TurnUsage()
        with self._active_lock:
            if self._cancel_event.is_set() or self._closed:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )
            inner_task = asyncio.create_task(
                self._submit_turn_inner(request=request, tools=tools, usage=usage)
            )
            self._active_loop = loop
            self._active_task = inner_task

        result: BackendTurnResult | None = None
        try:
            result = await asyncio.wait_for(inner_task, timeout=effective_timeout_s)
        except asyncio.CancelledError:
            if not inner_task.done():
                inner_task.cancel()
                with contextlib.suppress(BaseException):
                    await _wait_for_cleanup(inner_task)
            if not external_cancel_requested(
                cancel_requested=self._cancel_event.is_set()
            ):
                uncancel_current_task()
                result = self._make_result(
                    code=None, usage=usage, status="cancelled", error="cancelled"
                )
            else:
                raise
        except (asyncio.TimeoutError, TimeoutError):
            result = self._make_result(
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
                tools.abort_accepted_capture()
                if self._stream_toolkit is not None:
                    await cancel_and_wait(self._stream_toolkit.abort_code_stream)
                    if (
                        result is not None
                        and result.retryable
                        and self._stream_toolkit.execution_uncertain
                    ):
                        result = replace(result, retryable=False)
            tools.close()
            with self._active_lock:
                self._active_loop = None
                self._active_task = None
        return result

    async def _submit_turn_inner(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        usage: _TurnUsage,
    ) -> BackendTurnResult:
        from pydantic_ai.messages import (
            TextPart as PydanticTextPart,
        )
        from pydantic_ai.messages import (
            ToolCallPart as PydanticToolCallPart,
        )

        active_model = self._capture if self._capture is not None else self.model
        user_prompt, message_history = request_to_pydantic_ai(
            request, include_images=not self.no_images
        )
        toolset = _ToolGateToolset(
            gate=tools, capture=self._capture, stream_toolkit=self._stream_toolkit
        )
        settings = self._settings

        # Callable model_settings bypasses pydantic-ai's static tool_choice check.
        capabilities: list[AbstractCapability[None]] = (
            [_CaptureCapability(self._capture)] if self._capture is not None else []
        )
        agent: Agent[None, str] = Agent(
            model=active_model,
            toolsets=[toolset],
            capabilities=capabilities,
            model_settings=lambda _ctx: settings,
            retries=DEFAULT_MAX_SUBMISSION_RETRIES,
            defer_model_check=True,
        )

        active_run_id: str | None = None
        saw_tool_call = False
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
                        if (
                            toolset.repair_attempts > _MAX_REPAIR_ATTEMPTS
                            or usage.requests >= _MAX_REPAIR_ATTEMPTS + 1
                        ):
                            return self._make_result(
                                code=None,
                                usage=usage,
                                status=(
                                    "invalid_submission"
                                    if toolset.repair_attempts > 0 or saw_tool_call
                                    else "no_code"
                                ),
                                error=(
                                    f"python submission failed validation after "
                                    f"{max(usage.requests, toolset.repair_attempts)} attempts"
                                ),
                            )
                        if self._stream_toolkit is not None and _supports_stream(
                            active_model
                        ):
                            async with node.stream(run.ctx) as req_stream:
                                await stream_pydantic_ai_events(
                                    self._stream_toolkit, req_stream
                                )
                    elif Agent.is_call_tools_node(node):
                        usage.requests += 1
                        resp = node.model_response
                        if resp.usage is not None:
                            usage.input_tokens += int(resp.usage.input_tokens or 0)
                            usage.cached_input_tokens += int(
                                resp.usage.cache_read_tokens or 0
                            )
                            usage.output_tokens += int(resp.usage.output_tokens or 0)
                            usage.reasoning_output_tokens += _extract_reasoning_tokens(
                                resp.usage
                            )
                        for part in resp.parts:
                            if isinstance(part, PydanticTextPart) and part.content:
                                usage.assistant_texts.append(part.content)
                            elif isinstance(part, PydanticToolCallPart):
                                saw_tool_call = True
                        finish_reason = resp.finish_reason
                        if finish_reason not in {
                            None,
                            "stop",
                            "tool_call",
                            "tool_calls",
                        }:
                            if finish_reason in {"error", "content_filter"}:
                                return self._make_result(
                                    code=None,
                                    usage=usage,
                                    status="error",
                                    error=f"model turn ended with finish_reason={finish_reason!r}",
                                    retryable=finish_reason == "error",
                                    metadata={"finish_reason": finish_reason},
                                )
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
                status=(
                    "invalid_submission"
                    if toolset.repair_attempts > 0 or saw_tool_call
                    else "no_code"
                ),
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
            return self._make_result(
                code=None,
                usage=usage,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                retryable=classify_error(exc),
            )
        finally:
            if self._capture is not None and active_run_id is not None:
                self._capture.settle(active_run_id, "Stateless turn ended.")

        if tools.accepted_code is not None and tools.accepted_cell is not None:
            return self._make_result(
                code=tools.accepted_code, usage=usage, status="completed"
            )
        if tools.finish_result is not None or toolset.end_turn:
            return self._make_result(code=None, usage=usage, status="completed")
        return self._make_result(code=None, usage=usage, status="no_code")

    def _make_result(
        self,
        *,
        code: str | None,
        usage: _TurnUsage,
        status: str,
        error: str | None = None,
        retryable: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> BackendTurnResult:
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
            assistant_text="\n".join(usage.assistant_texts).strip() or None,
            elapsed_s=round(time.monotonic() - usage.started, 4),
            metadata=dict(metadata) if metadata is not None else {},
        )


__all__ = ["ApiBackend"]
