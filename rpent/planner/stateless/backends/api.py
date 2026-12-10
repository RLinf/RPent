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

"""Stateless code-submission backend over Pydantic AI / OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rpent.planner.model_settings import (
    ModelRequestOverrides,
    build_model_settings,
    should_omit_reasoning_effort,
)
from rpent.planner.stateless.contracts import (
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_SUBMISSION_RETRIES,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    CodeSubmission,
    InputTokenBudgetExceeded,
    TurnImage,
)
from rpent.planner.stateless.retry import classify_error

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage
    from pydantic_ai.models import Model, ModelRequestParameters

    from rpent.session import EnvState
    from rpent.session.env_capture import ToolCallCapture

_MAX_REPAIR_ATTEMPTS = DEFAULT_MAX_SUBMISSION_RETRIES


def _estimate_request_input_tokens(
    messages: Sequence[ModelMessage],
    *,
    model_request_parameters: ModelRequestParameters | None = None,
) -> int:
    """Estimate input tokens as total UTF-8 text/tool-call bytes ``// 3``."""
    from pydantic_ai import (
        BinaryContent,
        ModelRequest,
        ModelResponse,
        TextPart,
        ThinkingPart,
        ToolCallPart,
        ToolReturnPart,
    )
    from pydantic_ai.messages import (
        ImageUrl,
        RetryPromptPart,
        SystemPromptPart,
        TextContent,
        UserPromptPart,
    )

    def _collect(value: Any, parts: list[str]) -> None:
        if value is None or isinstance(value, (ImageUrl, BinaryContent)):
            return
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, TextContent):
            parts.append(value.content)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _collect(item, parts)
        else:
            parts.append(json.dumps(value, ensure_ascii=False, default=str))

    text_parts: list[str] = []
    if model_request_parameters is not None:
        for item in model_request_parameters.instruction_parts or ():
            if isinstance(item.content, str) and item.content:
                text_parts.append(item.content)

    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    if part.content:
                        text_parts.append(part.content)
                elif isinstance(
                    part, (UserPromptPart, ToolReturnPart, RetryPromptPart)
                ):
                    _collect(part.content, text_parts)
        elif isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, (TextPart, ThinkingPart)):
                    if part.content:
                        text_parts.append(part.content)
                elif isinstance(part, ToolCallPart):
                    args = part.args
                    args_text = (
                        args
                        if isinstance(args, str)
                        else json.dumps(args, ensure_ascii=False, default=str)
                    )
                    text_parts.append(
                        json.dumps(
                            {"name": part.tool_name, "arguments": args_text},
                            ensure_ascii=False,
                        )
                    )

    return sum(len(part.encode("utf-8")) for part in text_parts) // 3


StatelessToolChoice = Literal["auto", "python"]


@dataclass(frozen=True)
class _ResolvedStatelessApiRequest:
    """Resolved stateless API request options shared by validation and backend."""

    tool_choice: StatelessToolChoice
    effective_reasoning_effort: str | None

    @property
    def python_tool_format_prompt(self) -> bool:
        """Whether ``tool_choice='auto'`` requires explicit tool-format guidance."""
        return self.tool_choice == "auto"


def resolve_stateless_api_request(
    *,
    reasoning_effort: str | None = None,
    model_overrides: ModelRequestOverrides | None = None,
) -> _ResolvedStatelessApiRequest:
    """Resolve stateless API ``tool_choice``, prompt format flag, and ``reasoning_effort``."""
    tool_choice: StatelessToolChoice = (
        "auto"
        if model_overrides is not None and model_overrides.tool_choice == "auto"
        else "python"
    )
    base_extra = (
        dict(model_overrides.extra_body)
        if model_overrides is not None and isinstance(model_overrides.extra_body, dict)
        else {}
    )
    effective_reasoning_effort: str | None = (
        None
        if should_omit_reasoning_effort(reasoning_effort, model_overrides)
        else reasoning_effort
    )
    if "reasoning_effort" in base_extra:
        eb_effort = base_extra["reasoning_effort"]
        if effective_reasoning_effort is None:
            raise ValueError(
                "conflicting reasoning_effort configuration: "
                "reasoning_effort is omitted, "
                f"while --model-settings sets extra_body.reasoning_effort={eb_effort!r}; "
                "remove extra_body.reasoning_effort from --model-settings"
            )
        if eb_effort != effective_reasoning_effort:
            raise ValueError(
                f"conflicting reasoning_effort configuration: "
                f"--reasoning-effort resolves to {effective_reasoning_effort!r}, "
                f"while --model-settings sets extra_body.reasoning_effort={eb_effort!r}; "
                f"pass --reasoning-effort {eb_effort} or remove extra_body.reasoning_effort"
            )

    return _ResolvedStatelessApiRequest(
        tool_choice=tool_choice,
        effective_reasoning_effort=effective_reasoning_effort,
    )


@dataclass
class _TurnUsage:
    started: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    assistant_texts: list[str] = field(default_factory=list)


class ApiStatelessBackend:
    """Stateless submission backend over any Pydantic AI / OpenAI-compatible model."""

    transport_name = "api"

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
        output_dir: str | Path | None = None,
    ) -> None:
        self.model = model
        self.model_name = str(model.model_name or "")
        self.max_tokens = max_tokens
        self.model_overrides = model_overrides
        self.resolved_request = resolve_stateless_api_request(
            reasoning_effort=reasoning_effort,
            model_overrides=model_overrides,
        )
        self.max_input_tokens = max_input_tokens
        self.no_images = no_images
        self.timeout_s = timeout_s
        self._submission_dir = (
            Path(output_dir) / "submissions" if output_dir is not None else None
        )
        self._submission = CodeSubmission(self._submission_dir)
        self._capture: Any = None
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._run_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def attach_capture(self, state: EnvState | None, conversation_id: str) -> None:
        """Wrap the underlying model in ``CapturingModel`` for ``planners.jsonl``."""
        if state is None or state.get_task() is None:
            self._capture = None
            return
        from rpent.session.planner_capture import CapturingModel

        self._capture = CapturingModel(self.model, state, conversation_id)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        # Reuse one event loop across turns so HTTP connection pools stay warm.
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._active_lock:
            loop = self._active_loop
            task = self._active_task
        if loop is not None and task is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def close(self) -> None:
        self._closed = True
        self.cancel()
        self._submission.close()
        with self._run_lock:
            loop = self._loop
            self._loop = None
            if loop is not None:
                with contextlib.suppress(Exception):
                    loop.run_until_complete(loop.shutdown_asyncgens())
                    loop.run_until_complete(loop.shutdown_default_executor())
                loop.close()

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
        effective_timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)
        if self._cancel_event.is_set() or self._closed:
            return BackendTurnResult(
                code=None, status="cancelled", error="cancelled", elapsed_s=0.0
            )
        with self._run_lock:
            if self._cancel_event.is_set() or self._closed:
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )
            loop = self._ensure_loop()
            return loop.run_until_complete(
                self._submit_turn_async(
                    turn=turn,
                    next_cell_index=next_cell_index,
                    system_prompt=system_prompt,
                    user_text=user_text,
                    images=images,
                    timeout_s=effective_timeout_s,
                )
            )

    def _build_turn_request(
        self,
        *,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
    ) -> tuple[list[ModelMessage], dict[str, Any], ModelRequestParameters]:
        from pydantic_ai import BinaryContent, ModelRequest
        from pydantic_ai.messages import SystemPromptPart, UserPromptPart
        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.tools import ToolDefinition

        user_content: list[Any] = [user_text]
        if images and not self.no_images:
            for img in images:
                if img.label:
                    user_content.append(img.label)
                user_content.append(
                    BinaryContent(data=img.image_bytes, media_type=img.media_type)
                )

        messages: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    SystemPromptPart(content=system_prompt),
                    UserPromptPart(
                        content=user_content if len(user_content) > 1 else user_text
                    ),
                ]
            )
        ]

        tool_choice_mode = self.resolved_request.tool_choice
        model_settings = build_model_settings(
            self.model,
            self.max_tokens,
            self.resolved_request.effective_reasoning_effort,
            overrides=self.model_overrides,
        )
        if (
            self.model_overrides is None
            or self.model_overrides.parallel_tool_calls is None
        ):
            model_settings["parallel_tool_calls"] = False
        model_settings["tool_choice"] = (
            "auto" if tool_choice_mode == "auto" else [PYTHON_TOOL_NAME]
        )

        request_params = ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name=PYTHON_TOOL_NAME,
                    description=PYTHON_TOOL_DESCRIPTION,
                    parameters_json_schema=dict(PYTHON_TOOL_SCHEMA),
                )
            ],
            allow_text_output=(tool_choice_mode == "auto"),
        )
        return messages, model_settings, request_params

    def _build_result(
        self,
        usage: _TurnUsage,
        *,
        status: str = "completed",
        error: str | None = None,
        retryable: bool = False,
        include_assistant_text: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> BackendTurnResult:
        texts = usage.assistant_texts
        return BackendTurnResult(
            code=None,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            requests=usage.requests,
            submission_attempts=tuple(self._submission.attempts),
            status=status,
            error=error,
            retryable=retryable,
            assistant_text=(
                "\n".join(texts) if include_assistant_text and texts else None
            ),
            elapsed_s=time.monotonic() - usage.started,
            metadata=metadata if metadata is not None else {},
        )

    def _submit_tool_call(
        self, call: Any, run_id: str, attempt: int
    ) -> tuple[dict[str, Any], ToolCallCapture | None]:
        raw_args = call.args
        if isinstance(raw_args, str):
            try:
                parsed_args: Any = json.loads(raw_args)
            except json.JSONDecodeError:
                receipt: dict[str, Any] = {
                    "accepted": False,
                    "error": "arguments must be a valid JSON object",
                    "motion_attempted": False,
                }
                self._submission.attempts.append(
                    {"arguments": raw_args, "result": dict(receipt)}
                )
            else:
                receipt = self._submission.submit(PYTHON_TOOL_NAME, parsed_args)
        elif isinstance(raw_args, dict):
            receipt = self._submission.submit(PYTHON_TOOL_NAME, raw_args)
        else:
            receipt = {
                "accepted": False,
                "error": "arguments must be a JSON object",
                "motion_attempted": False,
            }
            self._submission.attempts.append(
                {"arguments": raw_args, "result": dict(receipt)}
            )

        accepted_capture: ToolCallCapture | None = None
        if self._capture is not None:
            # Pop only once settled so the turn-end settle covers a failed start.
            key = (run_id, attempt, call.tool_call_id)
            cap_call = self._capture.calls.get(key)
            if cap_call is not None:
                cap_call.start()
                cap_call.finish(
                    "completed" if receipt.get("accepted") else "failed",
                    str(receipt.get("error", "")),
                )
                del self._capture.calls[key]
                if receipt.get("accepted") and self._submission.value is not None:
                    from rpent.session.env_capture import ToolCallCapture

                    accepted_capture = ToolCallCapture(
                        self._capture.state, cap_call.tool_call_id
                    )
                else:
                    from rpent.session.planner_capture import sdk_payload

                    self._capture.state.update_tool_call(
                        cap_call.tool_call_id,
                        feedback=sdk_payload("rpent.submission_receipt", receipt),
                        missing={"feedback": None},
                    )
        return receipt, accepted_capture

    def _error_result(self, exc: Exception, usage: _TurnUsage) -> BackendTurnResult:
        err_text = f"{type(exc).__name__}: {exc}"
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
        kind = classify_error(exc, err_text)
        is_retryable = kind == "transient" or (
            kind != "non_retryable" and isinstance(exc, (TimeoutError, ConnectionError))
        )
        return self._build_result(
            usage,
            status="error",
            error=err_text,
            retryable=is_retryable,
            metadata={"status_code": status_code, "non_retryable": not is_retryable},
        )

    def _inspect_response(
        self, response: Any, usage: _TurnUsage
    ) -> tuple[Any | None, BackendTurnResult | None]:
        from pydantic_ai import TextPart, ToolCallPart

        usage.requests += 1
        if response.usage is not None:
            usage.input_tokens += int(response.usage.input_tokens or 0)
            usage.cached_input_tokens += int(response.usage.cache_read_tokens or 0)
            usage.output_tokens += int(response.usage.output_tokens or 0)
        for part in response.parts:
            if isinstance(part, TextPart) and part.content:
                usage.assistant_texts.append(part.content)

        finish_reason = response.finish_reason
        if finish_reason not in {"tool_call", "tool_calls", "stop", None}:
            is_truncated = finish_reason == "length"
            err_msg = (
                "model response truncated (finish_reason=length)"
                if is_truncated
                else f"unexpected model finish_reason={finish_reason!r}"
            )
            return None, self._build_result(
                usage,
                status="no_code",
                error=err_msg,
                include_assistant_text=True,
                metadata={
                    "finish_reason": finish_reason,
                    "no_code_reason": (
                        "response_truncated"
                        if is_truncated
                        else "unexpected_finish_reason"
                    ),
                },
            )

        tool_calls = [p for p in response.parts if isinstance(p, ToolCallPart)]
        if len(tool_calls) != 1 or tool_calls[0].tool_name != PYTHON_TOOL_NAME:
            return None, self._build_result(
                usage,
                status="no_code",
                error=(
                    "expected exactly one python tool call; "
                    f"got {[c.tool_name for c in tool_calls]}"
                ),
                include_assistant_text=True,
            )
        return tool_calls[0], None

    def _post_request_error_result(
        self, exc: Exception, usage: _TurnUsage, last_tool_call_id: str | None
    ) -> BackendTurnResult:
        accepted = (
            dict(self._submission.accepted)
            if self._submission.accepted is not None
            else None
        )
        code = (
            self._submission.value["code"]
            if self._submission.value is not None
            else None
        )
        return replace(
            self._build_result(
                usage,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                retryable=False,
                include_assistant_text=True,
                metadata={"non_retryable": True},
            ),
            code=code,
            accepted_cell=accepted,
            tool_call_id=last_tool_call_id if accepted is not None else None,
        )

    def _check_attempt_budget(
        self, messages: list[Any], request_params: Any, usage: _TurnUsage
    ) -> None:
        estimated = _estimate_request_input_tokens(
            messages, model_request_parameters=request_params
        )
        if estimated <= self.max_input_tokens:
            return
        partial = (
            self._build_result(usage, status="no_code", include_assistant_text=True)
            if (usage.requests > 0 or self._submission.attempts)
            else None
        )
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=self.max_input_tokens,
            partial_result=partial,
        )

    async def _submit_turn_async(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float,
    ) -> BackendTurnResult:
        from pydantic_ai import ModelRequest, ToolReturnPart

        usage = _TurnUsage(started=time.monotonic())
        self._submission.begin(turn=turn, next_cell_index=next_cell_index)
        messages, model_settings, request_params = self._build_turn_request(
            system_prompt=system_prompt, user_text=user_text, images=images
        )
        active_model = self._capture if self._capture is not None else self.model
        run_id = f"stateless_turn_{turn:04d}"
        last_tool_call_id: str | None = None

        with self._active_lock:
            self._active_loop = asyncio.get_running_loop()
            self._active_task = asyncio.current_task()
        try:
            for attempt in range(1, _MAX_REPAIR_ATTEMPTS + 1):
                if self._cancel_event.is_set():
                    return self._build_result(
                        usage, status="cancelled", error="cancelled"
                    )
                self._check_attempt_budget(messages, request_params, usage)
                remaining = timeout_s - (time.monotonic() - usage.started)
                if remaining <= 0:
                    return self._build_result(
                        usage,
                        status="error",
                        error=f"API submission timed out after {timeout_s:g}s",
                        retryable=True,
                    )
                if self._capture is not None:
                    self._capture.run_key = (run_id, attempt)

                attempt_settings = model_settings.copy()
                attempt_settings["timeout"] = min(remaining, timeout_s)
                # Only the model request is retryable; later errors keep the receipt.
                try:
                    response = await asyncio.wait_for(
                        active_model.request(
                            messages, attempt_settings, request_params
                        ),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    return self._build_result(
                        usage,
                        status="error",
                        error=f"API submission timed out after {timeout_s:g}s",
                        retryable=True,
                    )
                except Exception as exc:
                    return self._error_result(exc, usage)

                call, early_result = self._inspect_response(response, usage)
                if early_result is not None:
                    return early_result
                last_tool_call_id = call.tool_call_id

                receipt, accepted_capture = self._submit_tool_call(
                    call, run_id, attempt
                )
                if receipt.get("accepted") and self._submission.value is not None:
                    return replace(
                        self._build_result(
                            usage, status="completed", include_assistant_text=True
                        ),
                        code=self._submission.value["code"],
                        accepted_cell=dict(self._submission.accepted or {}),
                        tool_call_id=call.tool_call_id,
                        accepted_tool_capture=accepted_capture,
                    )
                messages.append(response)
                messages.append(
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                tool_name=PYTHON_TOOL_NAME,
                                content=json.dumps(receipt, ensure_ascii=False),
                                tool_call_id=call.tool_call_id,
                            )
                        ]
                    )
                )
            return self._build_result(
                usage,
                status="no_code",
                error=f"model did not submit valid source after {_MAX_REPAIR_ATTEMPTS} attempt(s)",
                include_assistant_text=True,
            )
        except InputTokenBudgetExceeded:
            raise
        except asyncio.CancelledError:
            return self._build_result(usage, status="cancelled", error="cancelled")
        except Exception as exc:
            return self._post_request_error_result(exc, usage, last_tool_call_id)
        finally:
            try:
                if self._capture is not None:
                    self._capture.settle(run_id, "Stateless submission turn ended.")
            finally:
                self._submission.close()
                with self._active_lock:
                    self._active_loop = None
                    self._active_task = None
