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

"""R1 episode policy for the native Pydantic AI planner."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from openai import APIError, AsyncOpenAI
from pydantic_ai import (
    Agent,
    CallToolsNode,
    FunctionToolset,
    ModelRequestNode,
    RunContext,
    Tool,
    UsageLimits,
)
from pydantic_ai.capabilities import AbstractCapability, Thinking
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.result import FinalResult
from pydantic_graph import End

from rpent.planner.base import PlannerResult
from rpent.r1.compaction import context_overflow, next_prompt_tokens
from rpent.r1.episode import Episode, Turn
from rpent.r1.messages import function_call


class R1ModelError(RuntimeError):
    """A failed chat request, separate from a sampled protocol violation."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


async def run_r1_session(
    *,
    episode: Episode,
    model_client: AsyncOpenAI,
    max_turns: int,
    max_tokens: int,
    thinking_enabled: bool = True,
    model_name: str = "qwen",
    budget_exhausted: Callable[[], bool] | None = None,
) -> PlannerResult:
    """Let Pydantic AI call a session-scoped chat API for one open episode.

    The caller owns the model client, its request timeout and the simulator
    session. Automatic transport retries could repeat a sampled turn.
    """
    if max_turns < 1 or max_tokens < 1:
        raise ValueError("max_turns and max_tokens must be positive")
    if episode.reason is not None:
        return PlannerResult(
            finish_result=episode.outcome,
            stop_reason=episode.reason,
            stats={"turns_used": 0, "tool_calls": 0},
        )
    history = episode.conversation
    tools = _EpisodeTools(episode, max_turns, budget_exhausted)
    provider = OpenAIProvider(openai_client=model_client.with_options(max_retries=0))
    agent = Agent(
        OpenAIChatModel(model_name, provider=provider),
        system_prompt=history.system_prompt,
        toolsets=[tools.toolset],
        retries={"output": 0},
        model_settings=OpenAIChatModelSettings(
            max_tokens=max_tokens,
            openai_reasoning_effort="medium" if thinking_enabled else "none",
            parallel_tool_calls=history.max_parallel_read_calls > 1,
        ),
        capabilities=[tools, Thinking("medium" if thinking_enabled else False)],
    )
    try:
        # Count completed model turns. A rejected context can be retried once.
        async with agent.run_stream_events(
            history.user_message, usage_limits=UsageLimits(request_limit=None)
        ) as events:
            async for _ in events:
                pass
            usage = events.usage
    except (ModelAPIError, APIError) as exc:
        raise R1ModelError(str(exc), getattr(exc, "status_code", None)) from exc
    await episode.finish()
    return PlannerResult(
        finish_result=episode.outcome,
        stop_reason=episode.reason,
        stats={
            "total_input_tokens": usage.input_tokens,
            "total_output_tokens": usage.output_tokens,
            "total_cached_input_tokens": usage.cache_read_tokens,
            "turns_used": episode.turns,
            "tool_calls": tools.tool_calls,
            "response_lengths": tools.response_lengths,
            "protocol_error_tools": tools.invalid_tools,
            "parallel_read_turns": len(tools.parallel_reads),
            "parallel_read_calls_total": sum(tools.parallel_reads),
        },
    )


class _EpisodeTools(AbstractCapability):
    """Apply the session's history and validate whole turns before tool dispatch."""

    def __init__(
        self,
        episode: Episode,
        max_turns: int,
        budget_exhausted: Callable[[], bool] | None,
    ) -> None:
        self.episode = episode
        self.history = episode.conversation
        self.max_turns = max_turns
        self.budget_exhausted = budget_exhausted
        self.response_lengths: list[int] = []
        self.invalid_tools: list[str] = []
        self.parallel_reads: list[int] = []
        self.tool_calls = 0
        self._retry = False
        self._next_tokens: int | None = None
        self._turn = Turn()
        self._receipts: dict[str, str] = {}
        self.toolset = FunctionToolset(id="rpent_r1")
        for declaration in self.history.tools:
            spec = declaration["function"]
            self.toolset.add_tool(
                Tool.from_schema(
                    self._call,
                    name=spec["name"],
                    description=spec.get("description"),
                    json_schema=spec["parameters"],
                    takes_ctx=True,
                    # Only the first SDK callback sends the entire ordered batch.
                    sequential=True,
                )
            )

    async def _call(self, ctx: RunContext, /, **kwargs: Any) -> str:
        if not self._receipts:
            self._receipts = await self.episode.execute_turn(
                self._turn, include_terminal=False
            )
            self.tool_calls += len(self._receipts)
        return self._receipts[ctx.tool_call_id]

    async def before_model_request(
        self, ctx: RunContext, request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Send the active conversation with the original tool call JSON."""
        # Keep only the last response/request pair for SDK tool handling.
        # OpenAI extra_body supplies the entire prompt from EpisodeConversation
        # so the SDK cannot reorder images across parallel tool results.
        request_context.messages = request_context.messages[-2:]
        settings = dict(request_context.model_settings or {})
        settings["extra_body"] = {
            **(settings.get("extra_body") or {}),
            **self.history.chat_payload(current_tokens=self._next_tokens),
            "preserve_finish_reason": True,
        }
        request_context.model_settings = settings
        return request_context

    def _stop(self, reason: str) -> End:
        self.episode.reason = reason
        return End(FinalResult(self.episode.outcome or reason))

    def _before_tools(self, response: ModelResponse) -> End | ModelRequestNode | None:
        """Reject an incomplete or invalid response before any tool runs."""
        self._retry = False
        self.response_lengths.append(response.usage.output_tokens)
        wire = [
            function_call(
                call.tool_call_id,
                call.tool_name,
                call.args if isinstance(call.args, str) else call.args_as_json_str(),
            )
            for call in response.tool_calls
        ]
        turn = self.episode.prepare_turn(
            content=response.text,
            reasoning_content=response.thinking,
            tool_calls=wire,
            finish_reason=response.finish_reason,
        )
        if turn.error:
            self.invalid_tools.extend(
                [call["function"]["name"] for call in wire] or ["__empty__"]
            )
        if self.episode.reason:
            return self._stop(self.episode.reason)
        if turn.feedback:
            return self._after_tools(response) or ModelRequestNode(
                request=ModelRequest(parts=[RetryPromptPart(content=turn.feedback)])
            )
        self._receipts.clear()
        self._turn = turn
        if len(turn.batch) > 1:
            self.parallel_reads.append(len(turn.batch))
        return None

    def _after_tools(self, response: ModelResponse) -> End | None:
        """Honor the native terminal state before checking turn and time limits."""
        if self.episode.reason is not None:
            return self._stop(self.episode.reason)
        if self.episode.turns >= self.max_turns:
            return self._stop("request_limit")
        if self.budget_exhausted is not None and self.budget_exhausted():
            return self._stop("episode_timeout")
        usage = response.usage
        self._next_tokens = next_prompt_tokens(
            self.history.messages,
            self.history.tools,
            usage.total_tokens if usage.input_tokens else 0,
        )
        return None

    async def after_node_run(
        self, ctx: RunContext, *, node: AgentNode, result: NodeResult
    ) -> NodeResult:
        if isinstance(node, ModelRequestNode) and isinstance(result, CallToolsNode):
            return self._before_tools(result.model_response) or result
        if isinstance(node, CallToolsNode) and isinstance(result, ModelRequestNode):
            return self._after_tools(node.model_response) or result
        return result

    async def on_node_run_error(
        self, ctx: RunContext, *, node: AgentNode, error: Exception
    ) -> NodeResult:
        """Retry only the rejected request, never the preceding tools."""
        if not (
            isinstance(node, ModelRequestNode)
            and isinstance(error, ModelHTTPError)
            and error.status_code == 400
            and context_overflow(error.body)
        ):
            raise error
        if (
            self._retry
            or self.history.compaction is None
            or not self.history.maybe_compact(
                force=True, current_tokens=self.history.compaction.context_window
            )
        ):
            return self._stop("context_length_exceeded")
        self._retry = True
        self._next_tokens = None
        return ModelRequestNode(request=node.request)
