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

"""API planner composed from Pydantic AI and Harness capabilities.

The SDK owns model requests, tool scheduling, retries, queued-message delivery,
and cancellation. Harness owns compaction; clai owns terminal interaction.
RPent's runner saves the returned transcript through its existing output flow.
"""

import asyncio
import json
import re
import threading
from collections.abc import AsyncIterable, AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import replace
from functools import partial
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator
from pydantic_ai import (
    Agent,
    BinaryContent,
    CallToolsNode,
    CancellationToken,
    EnqueuedMessagesEvent,
    FunctionToolset,
    ModelRequestNode,
    ModelRetry,
    ModelSettings,
    PartEndEvent,
    RunCancelled,
    RunContext,
    RunUsage,
    StructuredDict,
    TextPart,
    ThinkingPart,
    Tool,
    ToolCallPart,
    ToolOutput,
    ToolReturn,
    UsageLimits,
)
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability, Thinking, on_event
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, WrapRunHandler
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    SystemPromptPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.result import FinalResult
from pydantic_ai.run import AgentRun, AgentRunResult
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClampOversizedMessages,
    ClearToolResults,
    ContextUsageEvent,
    DeduplicateFileReads,
    FallbackCompaction,
    ReportContextUsage,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    drain_summary_events,
    resolve_context_window,
)
from pydantic_graph import End

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import DashboardEventSink, TranscriptEvent, UsageEvent
from rpent.dashboard.interaction import DashboardInteractionPort, DashboardMessage
from rpent.dashboard.planner_control import PlannerInteractionControl
from rpent.planner.base import (
    REASONING_EFFORTS,
    Planner,
    PlannerCancellation,
    PlannerResult,
    _wait_for_cleanup,
    cancel_and_wait,
    execute_tool,
    run_blocking_with_cancel,
    run_planner_loop,
)
from rpent.prompt.api import (
    API_COMPACTION_SUMMARY_PROMPT,
    API_PLANNER_INSTRUCTIONS,
    render_environment_context,
)
from rpent.session.env_capture import current_tool_call
from rpent.session.planner_capture import CapturingModel, sdk_payload
from rpent.tools.base import finish_payload
from rpent.tools.toolkit import Toolkit, ToolLimitExceeded, ToolResult
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

logger = get_logger("api")


def _is_response_truncation(exc: UnexpectedModelBehavior) -> bool:
    """Match the SDK's token-limit-without-usable-output failure."""
    message = str(exc).lower()
    return "token limit" in message and "before any response was generated" in message


class ApiAgentLoop(Planner):
    """Implement ``Planner`` with a native Agent and reusable Harness capabilities."""

    def __init__(
        self,
        *,
        model: Model,
        dashboard_events: DashboardEventSink,
        max_tokens: int = 8192,
        context_window: int | None = None,
        reasoning_effort: str = "none",
        no_images: bool = False,
        timeout_s: float = 1200,
        interactive: bool = False,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if max_tokens < 1 or timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive")
        if context_window is not None and context_window < 1:
            raise ValueError("context_window must be positive")
        self.model = model
        self.dashboard_events = dashboard_events
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.reasoning_effort = reasoning_effort
        self.no_images = no_images
        self.timeout_s = timeout_s
        self.interactive = interactive

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue=None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
    ) -> PlannerResult:
        """Run a conversation and return its transcript for RPent to save."""
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        if input_queue is not None:
            raise ValueError("api does not use RPent's terminal input queue")
        if self.interactive and dashboard_interaction is not None:
            raise ValueError("clai and Dashboard cannot run together")
        try:
            return run_planner_loop(
                self._solve(
                    system_prompt,
                    user_message,
                    toolkit,
                    max_turns,
                    dashboard_interaction,
                ),
                cancellation,
            )
        finally:
            toolkit.set_tool_budget(None)

    async def _solve(
        self,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        interaction: DashboardInteractionPort | None,
    ) -> PlannerResult:
        toolkit.set_tool_budget(max_turns)
        conversation_id = uuid4().hex
        try:
            state = toolkit.state
        except RuntimeError:
            state = None
        capture = (
            CapturingModel(self.model, state, conversation_id)
            if state is not None and state.get_task() is not None
            else None
        )
        adapter = _HarnessToolkit(
            toolkit,
            dashboard_events=self.dashboard_events,
            no_images=self.no_images,
            capture=capture,
        )
        session = _Session(adapter, conversation_id, interactive=self.interactive)
        agent = Agent(
            capture if capture is not None else self.model,
            name="rpent_api",
            system_prompt=(API_PLANNER_INSTRUCTIONS, system_prompt),
            output_type=adapter.output_types,
            toolsets=[adapter],
            # Accepted finish skips sibling tool calls in the same response.
            end_strategy="early",
            # Finish refusals consume tool budget too.
            retries={"output": max_turns},
            model_settings=build_model_settings(
                self.model,
                self.max_tokens,
                self.reasoning_effort,
                parallel_tool_calls=not isinstance(toolkit, CodePolicyTools),
            ),
            capabilities=[
                # Enforce the tool-call budget before compaction can summarize.
                session,
                _build_compaction(
                    self.model,
                    max_tokens=self.max_tokens,
                    context_window=self.context_window,
                ),
                ReportContextUsage(
                    context_window=self.context_window,
                    tokenizer=_estimate_tokens,
                ),
                Thinking(
                    False if self.reasoning_effort == "none" else self.reasoning_effort
                ),
            ],
        )
        if interaction is not None:
            session.control = PlannerInteractionControl(
                interaction=interaction,
                cancel_active_and_wait=adapter.cancel_active_and_wait,
                resume_calls=toolkit.resume_calls,
                emit_user=session.emit_user,
                emit_initial_user=lambda: session.emit_user(user_message),
                defer_message_ack=True,
                submit_while_busy=True,
            )
        run_task = asyncio.create_task(
            session.run(_ConversationAgent(agent), user_message)
        )
        try:
            done, _ = await asyncio.wait(
                (run_task,), timeout=None if self.interactive else self.timeout_s
            )
            if not done:
                session.stop_reason = "timeout"
                session.diagnostics.append(
                    f"planner timed out after {self.timeout_s:g}s"
                )
                session._closing = True
                run_task.cancel()
                with suppress(asyncio.CancelledError):
                    await run_task
            else:
                await run_task
        except ToolLimitExceeded as exc:
            if not session.diagnostics:
                session.stop_reason = "tool_limit"
            logger.info("%s", exc)
        except Exception as exc:
            session.record_failure(exc)
            if session.stop_reason == "response_truncated":
                logger.warning("%s", session.diagnostics[-1])
            else:
                logger.exception("Harness planner failed")
        finally:
            if not run_task.done():
                run_task.cancel()
                with suppress(asyncio.CancelledError):
                    await _wait_for_cleanup(run_task)
            session.emit_usage()
        return PlannerResult(
            finish_result=adapter.finish_result,
            messages=adapter.messages,
            stats={
                "total_input_tokens": session.usage.input_tokens,
                "total_output_tokens": session.usage.output_tokens,
                "total_cached_input_tokens": session.usage.cache_read_tokens,
                "turns_used": toolkit.tool_calls_used,
                "tool_calls": adapter.tool_calls,
            },
            error="; ".join(session.diagnostics) or None,
            stop_reason=session.stop_reason,
            stop_info=session.stop_info,
        )


async def stream_pydantic_ai_events(
    toolkit: CodePolicyTools,
    events: AsyncIterable[Any],
    *,
    tool_name: str = "python",
) -> None:
    """Forward Pydantic AI tool-call stream deltas to ``CodePolicyTools``."""
    from pydantic_ai.messages import (
        PartDeltaEvent,
        PartStartEvent,
        ToolCallPart,
        ToolCallPartDelta,
    )

    saw_tool_call = False
    stream_index: int | None = None
    streamed_call_id: str | None = None
    async for event in events:
        if isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
            if not saw_tool_call:
                saw_tool_call = True
                if event.part.tool_name == tool_name:
                    call_id = event.part.tool_call_id or f"part-{event.index}"
                    stream_index = event.index
                    streamed_call_id = call_id
                    toolkit.begin_code_stream(call_id)
                    initial = event.part.args
                    if isinstance(initial, str) and initial:
                        toolkit.feed_code_json_delta(call_id, initial)
        elif isinstance(event, PartDeltaEvent) and isinstance(
            event.delta, ToolCallPartDelta
        ):
            if event.index != stream_index or streamed_call_id is None:
                continue
            delta = event.delta.args_delta
            if isinstance(delta, str) and delta:
                toolkit.feed_code_json_delta(streamed_call_id, delta)


def build_model_settings(
    model: Model,
    max_tokens: int,
    reasoning_effort: str | None = None,
    *,
    parallel_tool_calls: bool = True,
) -> ModelSettings:
    """Configure tool-call parallelism and preserve Anthropic prompt caching."""
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.profiles.openai import OPENAI_REASONING_EFFORT_MAP

    if isinstance(model, AnthropicModel):
        return AnthropicModelSettings(
            max_tokens=max_tokens,
            parallel_tool_calls=parallel_tool_calls,
            anthropic_cache_instructions=True,
            anthropic_cache_tool_definitions=True,
            anthropic_cache_messages=True,
        )
    if isinstance(model, OpenAIChatModel) and reasoning_effort is not None:
        return OpenAIChatModelSettings(
            max_tokens=max_tokens,
            parallel_tool_calls=parallel_tool_calls,
            openai_reasoning_effort=OPENAI_REASONING_EFFORT_MAP.get(
                reasoning_effort, reasoning_effort
            ),
        )
    return ModelSettings(max_tokens=max_tokens, parallel_tool_calls=parallel_tool_calls)


def _build_summary_model_settings(model: Model, max_tokens: int) -> ModelSettings:
    """Cap summary output tokens and disable optional thinking."""
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings

    summary_max_tokens = min(max_tokens, 4096)
    if isinstance(model, OpenAIChatModel) and not model.profile.get(
        "supports_thinking", False
    ):
        return OpenAIChatModelSettings(
            max_tokens=summary_max_tokens,
            openai_reasoning_effort="none",
        )
    return ModelSettings(max_tokens=summary_max_tokens, thinking=False)


_IMAGE_REF_RE = re.compile(r"See file [0-9a-f]{6}\.")
_ESTIMATED_IMAGE_TOKENS = 1_200


def _estimate_tokens(text: str) -> int:
    """Estimate text tokens while giving _ToolReturnImage refs realistic weight."""
    stripped, images = _IMAGE_REF_RE.subn("", text)
    return len(stripped) // 4 + images * _ESTIMATED_IMAGE_TOKENS


def _read_file_key(call: ToolCallPart) -> str | None:
    if call.tool_name != "read_text_file":
        return None
    path = call.args_as_dict().get("path")
    return str(path) if path else None


def _dedupe_leading_system_prompts(
    messages: list[ModelMessage],
) -> list[ModelMessage]:
    """Strip duplicates of leading system prompts from later request messages."""
    if len(messages) <= 1 or not isinstance(messages[0], ModelRequest):
        return messages
    leading = {
        part.content for part in messages[0].parts if isinstance(part, SystemPromptPart)
    }
    if not leading:
        return messages
    cleaned = [messages[0]]
    for msg in messages[1:]:
        if isinstance(msg, ModelRequest) and any(
            isinstance(part, SystemPromptPart) and part.content in leading
            for part in msg.parts
        ):
            parts = [
                part
                for part in msg.parts
                if not (isinstance(part, SystemPromptPart) and part.content in leading)
            ]
            if parts:
                cleaned.append(replace(msg, parts=parts))
        else:
            cleaned.append(msg)
    return cleaned


class _SummarizingCompaction(SummarizingCompaction):
    """Avoid repeating leading system prompts already copied into the summary."""

    async def compact(
        self, messages: list[ModelMessage], ctx: RunContext
    ) -> list[ModelMessage]:
        return _dedupe_leading_system_prompts(await super().compact(messages, ctx))


class _SlidingWindowCompaction(SlidingWindowCompaction):
    """Keep leading system prompts ahead of the receipt on fallback."""

    async def compact(
        self, messages: list[ModelMessage], ctx: RunContext
    ) -> list[ModelMessage]:
        leading_system: list[SystemPromptPart] = []
        if messages and isinstance(messages[0], ModelRequest):
            for part in messages[0].parts:
                if not isinstance(part, SystemPromptPart):
                    break
                leading_system.append(part)
        result = await super().compact(messages, ctx)
        if not leading_system or result == messages:
            return result
        return _dedupe_leading_system_prompts(
            [ModelRequest(parts=list(leading_system)), *result]
        )


def _build_compaction(
    model: Model,
    *,
    max_tokens: int,
    context_window: int | None = None,
) -> TieredCompaction:
    """Assemble tiered compaction: zero-LLM cleanup first, then incremental summary."""
    effective_window = (
        context_window
        if context_window is not None
        else resolve_context_window(model) or DEFAULT_CONTEXT_WINDOW
    )
    max_part_tokens = max(512, min(30_000, int(effective_window * 0.25)))
    min_clear_tokens = max(1, min(12_000, int(effective_window * 0.05)))
    keep_tokens = max(256, min(24_000, int(effective_window * 0.20)))
    return TieredCompaction(
        target_fraction=0.8,
        context_window=context_window,
        tokenizer=_estimate_tokens,
        tiers=[
            ClampOversizedMessages(
                max_part_tokens=max_part_tokens,
                tokenizer=_estimate_tokens,
            ),
            DeduplicateFileReads(
                file_key=_read_file_key,
                tokenizer=_estimate_tokens,
            ),
            ClearToolResults(
                max_tokens=1,
                keep_pairs=6,
                min_clear_tokens=min_clear_tokens,
                tokenizer=_estimate_tokens,
            ),
            FallbackCompaction(
                fallback_on=(
                    ModelAPIError,
                    FallbackExceptionGroup,
                    UsageLimitExceeded,
                    UnexpectedModelBehavior,
                ),
                fallback_chain=[
                    _SummarizingCompaction(
                        model=model,
                        model_settings=_build_summary_model_settings(model, max_tokens),
                        max_messages=1,
                        keep_messages=16,
                        keep_tokens=keep_tokens,
                        summary_prompt=API_COMPACTION_SUMMARY_PROMPT,
                        incremental=True,
                        receipts=True,
                        preserve_first_user_message=True,
                        keep_user_messages=False,
                        tool_return_max_chars=1500,
                        event_stream_handler=drain_summary_events,
                        tokenizer=_estimate_tokens,
                    ),
                    _SlidingWindowCompaction(
                        max_messages=1,
                        keep_messages=16,
                        keep_tokens=keep_tokens,
                        receipts=True,
                        preserve_first_user_message=True,
                        tokenizer=_estimate_tokens,
                    ),
                ],
            ),
        ],
    )


class _ConversationAgent(WrapperAgent):
    """Preserve completed operations across failed and cancelled runs.

    This checkpoint takes precedence over the CLI's last successful history.
    """

    def __init__(self, agent: Agent) -> None:
        super().__init__(agent)
        self.history: list[ModelMessage] | None = None

    @asynccontextmanager
    async def iter(
        self,
        user_prompt: str | Sequence[UserContent] | None = None,
        *,
        message_history: Sequence[ModelMessage] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AgentRun]:
        run: AgentRun | None = None
        try:
            async with self.wrapped.iter(
                user_prompt,
                message_history=(
                    self.history if self.history is not None else message_history
                ),
                **kwargs,
            ) as run:
                yield run
        finally:
            # Read after the SDK exits so cancellation cleanup is included.
            if run is not None:
                self.history = run.all_messages()


class _ToolReturnImage(BinaryContent):
    """Represent the image by its file reference when Harness 0.53 sizes a tool result."""

    def __repr__(self) -> str:
        return f"See file {self.identifier}."


class _HarnessToolkit(FunctionToolset):
    """Expose Toolkit tools and a read-only image artifact reader."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        dashboard_events: DashboardEventSink,
        no_images: bool,
        capture: CapturingModel | None = None,
    ) -> None:
        super().__init__(id="rpent")
        self.toolkit = toolkit
        self.dashboard_events = dashboard_events
        self.no_images = no_images
        self.capture = capture
        self.finish_result: dict[str, Any] | None = None
        self.tool_calls = 0
        self.messages: list[dict[str, Any]] = []
        self.stopping = threading.Event()
        self.validators: dict[str, Draft202012Validator] = {}
        self.output_types: list[Any] = [str]
        self.add_tool(Tool(self.read_image, takes_ctx=True, sequential=True))
        for declaration in toolkit.list_tools():
            spec = {
                "name": declaration.name,
                "description": declaration.description,
                "input_schema": substitute(declaration.input_schema),
            }
            name = declaration.name
            self.validators[name] = Draft202012Validator(spec["input_schema"])
            if name == "finish":
                # Eager annotations bind this toolkit's schema to the output
                # function. Keep this module free of postponed annotations.
                FinishArguments = StructuredDict(
                    spec["input_schema"], name="FinishArguments"
                )

                async def finish(
                    ctx: RunContext, arguments: FinishArguments
                ) -> dict[str, Any]:
                    with self.capture.tool(ctx) if self.capture else nullcontext():
                        result = await self.execute("finish", arguments, ctx)
                        verdict = finish_payload("finish", result.data)
                        if verdict is None:
                            raise ModelRetry(self._text(result))
                        self.finish_result = verdict
                        if self.capture is not None:
                            self.capture.feedback(ctx, "json", verdict)
                        return verdict

                self.output_types.append(
                    ToolOutput(
                        finish, name="finish", description=spec.get("description")
                    )
                )
            else:
                self.add_tool(
                    Tool.from_schema(
                        partial(self.call, name),
                        name=name,
                        description=spec.get("description"),
                        json_schema=spec["input_schema"],
                        takes_ctx=True,
                    )
                )

    async def read_image(
        self, ctx: RunContext, name: str, step: int = -1
    ) -> ToolReturn:
        """Read a saved image by artifact filename and step (-1 selects the latest)."""
        with self.capture.tool(ctx) if self.capture else nullcontext():
            self._record_call("read_image", {"name": name, "step": step}, ctx)
            # _read_image acquires toolkit.tool_operation(readonly=True), so
            # cancellation must stop admission and drain the shared scheduler.
            result = await run_blocking_with_cancel(
                lambda: self._read_image(name, step),
                cancel=self.cancel_active_and_wait,
            )
            self._record_result("read_image", ctx, json.dumps(result.return_value))
            if self.capture is not None:
                self.capture.feedback(ctx, "pydantic_ai.tool_return", result)
            return result

    def _read_image(self, name: str, step: int) -> ToolReturn:
        """Resolve an image in the step store, returning artifact errors to the model."""
        capture = current_tool_call.get()
        try:
            with self.toolkit.tool_operation(readonly=True):
                if capture is not None:
                    capture.start()
                state = self.toolkit.state
                record = state.get(step)
                path = state.artifact_path(name, step=record.step_idx)
                if name not in record.artifacts or not path.is_file():
                    raise FileNotFoundError(
                        f"image artifact {name!r} is not available at step {step}"
                    )
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    raise ValueError(f"artifact {name!r} is not an image")
                metadata = {"artifact": name, "step": record.step_idx}
                if self.no_images:
                    result = ToolReturn(
                        return_value={
                            **metadata,
                            "notice": "Image omitted: --no-images is enabled.",
                        }
                    )
                else:
                    image = BinaryContent(
                        data=state.load_bytes(name, step=record.step_idx),
                        media_type=(
                            "image/jpeg"
                            if path.suffix.lower() in {".jpg", ".jpeg"}
                            else "image/png"
                        ),
                    )
                    result = ToolReturn(return_value=metadata, content=[image])
        except Exception as exc:
            result = ToolReturn(return_value={"error": str(exc)})
        if capture is not None:
            capture.result(sdk_payload("pydantic_ai.tool_return", result))
            capture.finish("failed" if "error" in result.return_value else "completed")
        return result

    async def execute(
        self, name: str, arguments: dict[str, Any], ctx: RunContext
    ) -> ToolResult:
        """Validate and run one physical operation, retaining cancellation ownership."""
        error = next(self.validators[name].iter_errors(arguments), None)
        if error is not None:
            raise ModelRetry(f"Invalid arguments for {name}: {error.message}")
        self._record_call(name, arguments, ctx)
        try:
            result = await execute_tool(self.toolkit, name, arguments)
        except asyncio.CancelledError:
            self.stopping.set()
            raise
        self._record_result(name, ctx, self._text(result))
        if self.stopping.is_set():
            # End inside CallToolsNode so the SDK records an interrupted batch
            # before it can consume queued messages in the next request node.
            ctx.cancel()
            raise asyncio.CancelledError
        return result

    def _record_call(
        self, name: str, arguments: dict[str, Any], ctx: RunContext
    ) -> None:
        if self.stopping.is_set():
            # Toolkit draining can finish before Dashboard sends its token.
            # Mark this as application cancellation so the SDK raises RunCancelled.
            ctx.cancel()
            raise asyncio.CancelledError
        self.dashboard_events.emit(
            TranscriptEvent({"type": "tool_call", "tool": name, "args": arguments})
        )
        self.tool_calls += 1

    def _record_result(self, name: str, ctx: RunContext, text: str) -> None:
        self.messages.append(
            {
                "role": "tool",
                "name": name,
                "tool_call_id": ctx.tool_call_id,
                "content": text,
            }
        )
        self.dashboard_events.emit(
            TranscriptEvent({"type": "tool_result", "tool": name, "result": text})
        )

    async def call(self, name: str, ctx: RunContext, /, **arguments: Any) -> ToolReturn:
        """Return native multimodal content for an ordinary tool."""
        with self.capture.tool(ctx) if self.capture else nullcontext():
            result = await self.execute(name, arguments, ctx)
            if verdict := finish_payload(name, result.data):
                self.finish_result = self.finish_result or verdict
            content: list[str | BinaryContent] = [result.to_text()]
            for image, meta in result.iter_images():
                if self.no_images:
                    content.append("[Image omitted: --no-images is enabled.]")
                    continue
                if meta.has_label:
                    content.append(meta.label)
                content.append(_ToolReturnImage(data=image, media_type=meta.media_type))
            result = ToolReturn(return_value=content)
            if self.capture is not None:
                self.capture.feedback(ctx, "pydantic_ai.tool_return", result)
            return result

    def cancel_active_and_wait(self) -> None:
        """Stop admitting tools before requesting physical cancellation."""
        self.stopping.set()
        self.toolkit.cancel_active_and_wait()

    @staticmethod
    def _text(result: ToolResult) -> str:
        return result.to_text()


class _Session(AbstractCapability):
    """Track native runs and bridge Dashboard input and events.

    This capability observes public lifecycle boundaries; it never replaces a
    graph node or mutates message history. The conversation driver starts a new
    native run only for a follow-up after completion or interruption.
    """

    def __init__(
        self,
        toolkit: _HarnessToolkit,
        conversation_id: str,
        *,
        interactive: bool = False,
    ) -> None:
        self.toolkit = toolkit
        self.conversation_id = conversation_id
        self.limits = UsageLimits(request_limit=None)
        self.usage = RunUsage()
        self.interactive = interactive
        self.diagnostics: list[str] = []
        self.stop_info: dict[str, Any] | None = None
        self.stop_reason = "stopped"
        self._closing = False
        self.control: PlannerInteractionControl | None = None
        self.inbox: asyncio.Queue[DashboardMessage] = asyncio.Queue()
        self.enqueued: dict[str, DashboardMessage] = {}
        self.run_done = asyncio.Event()
        self.run_done.set()
        self.cancellation: CancellationToken | None = None
        self.completions = 0

    def record_failure(self, exc: Exception, *, cleanup: bool = False) -> None:
        """Keep independent diagnostics, including errors raised while stopping."""
        if (
            not cleanup
            and isinstance(exc, UnexpectedModelBehavior)
            and _is_response_truncation(exc)
        ):
            if self.stop_info is None:
                self.stop_reason = "response_truncated"
            diagnostic = f"planner response truncated (length): {exc}"
        else:
            self.stop_reason = "planner_error"
            diagnostic = f"{type(exc).__name__}: {exc}"
            self.stop_info = {
                **(self.stop_info or {}),
                "reason": "planner_error",
                "category": "error",
                "allow_new_session": False,
            }
            if cleanup:
                self.stop_info["cleanup_complete"] = False
        if diagnostic not in self.diagnostics:
            self.diagnostics.append(diagnostic)

    async def wrap_run(
        self, ctx: RunContext, *, handler: WrapRunHandler
    ) -> AgentRunResult:
        if self._closing:
            raise asyncio.CancelledError
        if self.toolkit.finish_result is not None:
            raise UserError("The task has finished. Use /exit to close the session.")
        self.toolkit.toolkit.resume_calls()
        self.toolkit.stopping.clear()
        self.stop_info = None
        self.diagnostics.clear()
        if self.interactive and ctx.prompt:
            self.emit_user(ctx.prompt)
        try:
            result = await handler()
            if not self._closing:
                self.stop_reason = (
                    "finish"
                    if self.toolkit.finish_result is not None
                    else "model_output"
                )
            return result
        except ToolLimitExceeded:
            # The native CLI catches run exceptions before _solve can see them.
            if not self._closing:
                self.stop_reason = "tool_limit"
            raise
        except RunCancelled:
            if not self._closing:
                self.stop_reason = "cancelled"
            raise
        except Exception as exc:
            self.record_failure(exc, cleanup=self._closing)
            raise
        finally:
            # clai also keeps its own per-run usage for /usage. Observe it without
            # replacing the SDK's counters, including failed/interrupted runs.
            self.usage.incr(ctx.usage)
            self.emit_usage()
            if self.toolkit.capture is not None:
                self.toolkit.capture.settle(
                    ctx.run_id, "SDK run ended before dispatch."
                )

    async def before_model_request(
        self, ctx: RunContext, request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.toolkit.toolkit.tool_limit_reached:
            message = "RPent tool-call budget exhausted."
            if self.interactive:
                message += " Use /exit to close the session."
            raise ToolLimitExceeded(message)
        if self.toolkit.capture is not None:
            self.toolkit.capture.before_request(ctx)
        return request_context

    async def before_node_run(self, ctx: RunContext, *, node: AgentNode) -> AgentNode:
        if self.toolkit.stopping.is_set():
            # Dashboard drains physical calls before awaiting the SDK interrupt.
            # Do not deliver queued input during that drain.
            ctx.cancel()
            return node
        if not isinstance(node, ModelRequestNode):
            return node
        if not ctx.messages and ctx.prompt:
            # The SDK puts the task last. Keep it with the context during compaction.
            parts = list(node.request.parts)
            parts.insert(-1, UserPromptPart(render_environment_context()))
            node.request.parts = parts
        while not self.inbox.empty():
            submission = self.inbox.get_nowait()
            enqueue_id = ctx.enqueue(submission.text)
            if enqueue_id is not None:
                self.enqueued[enqueue_id] = submission
                self.completions += 1
        return node

    async def after_node_run(
        self, ctx: RunContext, *, node: AgentNode, result: NodeResult
    ) -> NodeResult:
        if isinstance(node, ModelRequestNode) and isinstance(result, CallToolsNode):
            # Retain completed turns even when request history is later compacted.
            content: list[dict[str, Any]] = []
            for part in result.model_response.parts:
                if isinstance(part, TextPart) and part.content:
                    content.append({"type": "text", "text": part.content})
                elif isinstance(part, ThinkingPart) and part.content:
                    content.append({"type": "thinking", "thinking": part.content})
                elif isinstance(part, ToolCallPart):
                    content.append(
                        {
                            "type": "tool_use",
                            "id": part.tool_call_id,
                            "name": part.tool_name,
                            "input": part.args_as_dict(),
                        }
                    )
            self.toolkit.messages.append({"role": "assistant", "content": content})
        if isinstance(node, CallToolsNode) and self.toolkit.capture is not None:
            self.toolkit.capture.settle(
                ctx.run_id,
                "SDK rejected the call or skipped it after final output.",
                ctx.run_step,
            )
        if isinstance(node, (ModelRequestNode, CallToolsNode)):
            self.emit_usage(self.usage + ctx.usage)
        if (
            isinstance(result, ModelRequestNode)
            and self.toolkit.finish_result is not None
        ):
            return End(FinalResult(self.toolkit.finish_result))
        return result

    @on_event(EnqueuedMessagesEvent)
    async def acknowledge_enqueued(
        self, ctx: RunContext, event: EnqueuedMessagesEvent
    ) -> None:
        submission = self.enqueued.pop(event.enqueue_id, None)
        if submission is not None and self.control is not None:
            if self.toolkit.stopping.is_set():
                self.control.message_discarded(submission.message_id)
            else:
                self.control.message_started(submission.message_id, submission.text)

    @on_event(PartEndEvent)
    async def emit_part(self, ctx: RunContext, event: PartEndEvent) -> None:
        part = event.part
        if not isinstance(part, (TextPart, ThinkingPart)) or not part.content:
            return
        kind = "thinking" if isinstance(part, ThinkingPart) else "text"
        self.toolkit.dashboard_events.emit(
            TranscriptEvent({"type": kind, "text": part.content})
        )
        if not self.interactive:
            logger.info("[%s] %s", kind, part.content)

    @on_event(ContextUsageEvent)
    async def log_context_usage(
        self, ctx: RunContext, event: ContextUsageEvent
    ) -> None:
        logger.debug(
            "context usage: %d/%d (%.0f%%, resolved=%s)",
            event.used_tokens,
            event.window_tokens,
            event.fraction * 100,
            event.resolved,
        )

    def emit_user(self, text: str) -> None:
        self.toolkit.messages.append({"role": "user", "content": text})
        self.toolkit.dashboard_events.emit(
            TranscriptEvent({"type": "user", "text": text})
        )

    def emit_usage(self, usage: RunUsage | None = None) -> None:
        if usage is None:
            usage = self.usage
        self.toolkit.dashboard_events.emit(
            UsageEvent(
                inp=usage.input_tokens,
                out=usage.output_tokens,
                tool_calls=self.toolkit.tool_calls,
            )
        )

    async def submit(self, message: DashboardMessage) -> int:
        self.inbox.put_nowait(message)
        return 1

    async def interrupt(self) -> int:
        """Discard unstarted submissions, then cancel and drain the native run."""
        discarded = self.inbox.qsize()
        while not self.inbox.empty():
            submission = self.inbox.get_nowait()
            if self.control is not None:
                self.control.message_discarded(submission.message_id)
        if self.cancellation is not None:
            self.cancellation.cancel()
            await self.run_done.wait()
        # The run accounts for its own completion and SDK-enqueued messages.
        # Only submissions that never entered it need to be subtracted here.
        return discarded

    async def run_cli(self, agent: _ConversationAgent, prompt: str) -> None:
        """Run the preset task, then hand its history to the native CLI."""
        from rich.console import Console

        console = Console()
        console.print("Task context:\n" + prompt, markup=False, highlight=False)
        console.print(
            "Starting the task. You can enter follow-up instructions after it "
            "responds, or use /exit to close.",
            markup=False,
        )
        with console.status("Running task…"):
            result = await agent.run(
                prompt,
                conversation_id=self.conversation_id,
                usage_limits=self.limits,
            )
        console.print(result.output, markup=False, highlight=False)
        await agent.to_cli(
            prog_name="rpent",
            message_history=result.all_messages(),
            usage_limits=self.limits,
        )

    async def run(self, agent: _ConversationAgent, prompt: str) -> None:
        tasks: list[asyncio.Task] = []
        try:
            if self.interactive:
                await self.run_cli(agent, prompt)
                return
            if self.control is None:
                self.emit_user(prompt)
                await self._run_conversation(agent, prompt)
                return
            await self.control.start()
            tasks = [
                asyncio.create_task(self.control.run(self)),
                asyncio.create_task(self._run_conversation(agent, prompt)),
            ]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                tasks.remove(task)
                await task
        finally:
            self._closing = True
            self.toolkit.stopping.set()
            if self.cancellation is not None:
                self.cancellation.cancel()
            try:
                if self.control is not None:
                    self.control.end()
            except Exception as exc:
                self.record_failure(exc, cleanup=True)
            try:
                await cancel_and_wait(self.toolkit.cancel_active_and_wait)
            except Exception as exc:
                self.record_failure(exc, cleanup=True)
            finally:
                for task in tasks:
                    task.cancel()
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                for outcome in outcomes:
                    if isinstance(outcome, Exception):
                        self.record_failure(outcome, cleanup=True)

    async def _run_conversation(self, agent: _ConversationAgent, prompt: str) -> None:
        """Run the SDK, then wait for Dashboard follow-ups in the same conversation."""
        while True:
            self.cancellation = CancellationToken()
            self.run_done.clear()
            self.completions = 1
            code_toolkit = (
                self.toolkit.toolkit
                if isinstance(self.toolkit.toolkit, CodePolicyTools)
                else None
            )
            event_handler = (
                (lambda _ctx, events: stream_pydantic_ai_events(code_toolkit, events))
                if code_toolkit is not None
                else None
            )
            try:
                await agent.run(
                    prompt,
                    usage_limits=self.limits,
                    conversation_id=self.conversation_id,
                    cancellation_token=self.cancellation,
                    event_stream_handler=event_handler,
                )
            except RunCancelled:
                if not self._closing:
                    self.stop_reason = "cancelled"
            finally:
                if code_toolkit is not None:
                    await cancel_and_wait(code_toolkit.abort_code_stream)
                self.cancellation = None
                self.run_done.set()
                if self.control is not None:
                    for pending in self.enqueued.values():
                        self.control.message_discarded(pending.message_id)
                self.enqueued.clear()
            if (
                self._closing
                or self.toolkit.finish_result is not None
                or self.control is None
            ):
                return
            if self.toolkit.toolkit.tool_limit_reached:
                self.stop_reason = "tool_limit"
                return
            for _ in range(self.completions):
                # run_done already released interrupt(); wait for its input
                # cleanup before consuming the next conversation submission.
                await self.control.complete(self, wait_for_interrupt=True)
            submission = await self.inbox.get()
            self.control.message_started(submission.message_id, submission.text)
            prompt = submission.text
