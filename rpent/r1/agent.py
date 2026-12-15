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

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import httpx
from openai import APIError, AsyncOpenAI
from pydantic_ai import (
    CallToolsNode,
    FunctionToolset,
    ModelRequestNode,
    RunContext,
    ThinkingPart,
    Tool,
    UsageLimits,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import (
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.result import FinalResult
from pydantic_graph import End

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from rpent.planner.base import PlannerResult
from rpent.r1.compaction import next_prompt_tokens
from rpent.r1.conversation import EpisodeConversation
from rpent.r1.validation import classify_empty_tool_calls

ExecuteBatch = Callable[
    [list[tuple[str, dict[str, Any]]]],
    Awaitable[list[tuple[dict[str, Any], list[bytes]]]],
]


class R1ModelError(RuntimeError):
    """A failed chat request, separate from a sampled protocol violation."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


async def run_r1_session(
    *,
    history: EpisodeConversation,
    execute_batch: ExecuteBatch,
    base_url: str,
    http_client: httpx.AsyncClient,
    max_turns: int,
    max_tokens: int,
    timeout_s: float,
    thinking_enabled: bool = True,
    budget_exhausted: Callable[[], bool] | None = None,
) -> PlannerResult:
    """Run one open simulator session against a trajectory-scoped chat API.

    The caller owns both the connection pool and the simulator lifetime.
    The timeout limits each model request. An optional external clock
    checks active time between turns. The batch callback receives ordered
    (name, arguments) pairs and returns one (receipt, PNGs) pair per call.
    Receipts carry text and a done flag plus the terminal state when done.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    api = AsyncOpenAI(
        api_key="local",
        base_url=base_url,
        max_retries=0,
        http_client=http_client,
        timeout=timeout_s,
    )
    planner = ApiAgentLoop(
        model=OpenAIChatModel("qwen", provider=OpenAIProvider(openai_client=api)),
        dashboard_events=NullDashboardEventSink(),
        reasoning_effort="medium" if thinking_enabled else "none",
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    episode = _R1Episode(history, execute_batch, max_turns, budget_exhausted)
    agent = planner.build_agent(
        system_prompt=history.system_prompt,
        toolset=episode.toolset,
        capabilities=[episode],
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
    return PlannerResult(
        finish_result=episode.outcome,
        stop_reason=episode.stop_reason,
        stats={
            "total_input_tokens": usage.input_tokens,
            "total_output_tokens": usage.output_tokens,
            "total_cached_input_tokens": usage.cache_read_tokens,
            "turns_used": episode.turns,
            "tool_calls": episode.tool_calls,
            "response_lengths": episode.response_lengths,
            "protocol_error_tools": episode.invalid_tools,
            "parallel_read_turns": len(episode.parallel_reads),
            "parallel_read_calls_total": sum(episode.parallel_reads),
        },
    )


class _R1Episode(AbstractCapability):
    """Apply the session's history and validate whole turns before tool dispatch."""

    def __init__(
        self,
        history: EpisodeConversation,
        execute_batch: ExecuteBatch,
        max_turns: int,
        budget_exhausted: Callable[[], bool] | None,
    ) -> None:
        self.history = history
        self.execute_batch = execute_batch
        self.max_turns = max_turns
        self.budget_exhausted = budget_exhausted
        self.response_lengths: list[int] = []
        self.invalid_tools: list[str] = []
        self.parallel_reads: list[int] = []
        self.tool_calls = 0
        self.stop_reason: str | None = None
        self.outcome: dict[str, Any] | None = None
        self._retry = False
        self._batch: dict[str, tuple[str, dict[str, Any]]] = {}
        self._dispatch: asyncio.Task[dict[str, str]] | None = None
        self.toolset = FunctionToolset(id="rpent_r1")
        for declaration in history.tools:
            spec = declaration["function"]
            self.toolset.add_tool(
                Tool.from_schema(
                    self._call,
                    name=spec["name"],
                    description=spec.get("description"),
                    json_schema=spec["parameters"],
                    takes_ctx=True,
                )
            )

    @property
    def turns(self) -> int:
        return len(self.response_lengths)

    async def _dispatch_batch(self) -> dict[str, str]:
        results = await self.execute_batch(list(self._batch.values()))
        self.tool_calls += len(self._batch)
        receipts = dict(zip(self._batch, results, strict=True))
        for receipt, _ in results:
            if receipt["done"]:
                self.outcome = receipt
        if self.outcome is None:
            for cid, (receipt, images) in receipts.items():
                self.history.append_tool_result(
                    tool_name=self._batch[cid][0],
                    tool_call_id=cid,
                    text=receipt["text"],
                    images=images,
                )
        # Images live only in the compactable history, never in two transcripts.
        return {cid: receipt["text"] for cid, (receipt, _) in receipts.items()}

    async def _call(self, ctx: RunContext, /, **kwargs: Any) -> str:
        # All parallel callbacks share one dispatch, including on failure.
        if self._dispatch is None:
            self._dispatch = asyncio.create_task(self._dispatch_batch())
        return (await self._dispatch)[ctx.tool_call_id]

    def _messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Pair retained turns with the suffix of SDK responses in order."""
        # A server may reuse a call ID in a later turn. Resolve IDs only
        # within the response that owns each group of receipts.
        responses = [
            msg for msg in messages if isinstance(msg, ModelResponse) and msg.tool_calls
        ]
        retained = sum(msg.kind == "assistant" for msg in self.history.messages)
        turns = iter(responses[len(responses) - retained :])
        names: dict[str, str] = {}
        result: list[ModelMessage] = []
        for item in self.history.wire_messages(inline_base64=True):
            if item["role"] == "assistant":
                response = next(turns)
                names = {
                    call.tool_call_id: call.tool_name for call in response.tool_calls
                }
                if list(names) != [call["id"] for call in item["tool_calls"]]:
                    raise ValueError("R1 tool calls do not match the active SDK turn")
                if not item.get("reasoning_content"):
                    response = replace(
                        response,
                        parts=[
                            p for p in response.parts if not isinstance(p, ThinkingPart)
                        ],
                    )
                result.append(response)
                continue
            if not result or not isinstance(result[-1], ModelRequest):
                result.append(ModelRequest(parts=[]))
            parts = result[-1].parts
            content = item["content"]
            if item["role"] == "system":
                parts.append(SystemPromptPart(content))
            elif item["role"] == "tool":
                cid = item["tool_call_id"]
                parts.append(ToolReturnPart(names[cid], content, cid))
            else:
                if isinstance(content, list):
                    content = [
                        p["text"]
                        if p["type"] == "text"
                        else ImageUrl(url=p["image_url"]["url"])
                        for p in content
                    ]
                parts.append(UserPromptPart(content))
        return result

    async def before_model_request(
        self, ctx: RunContext, request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Send the original tool declarations, including their exact JSON schemas."""
        request_context.messages = self._messages(request_context.messages)
        settings = dict(request_context.model_settings or {})
        settings["extra_body"] = {
            **(settings.get("extra_body") or {}),
            "tools": self.history.tools,
            "preserve_finish_reason": True,
        }
        request_context.model_settings = settings
        return request_context

    def _stop(self, reason: str) -> End:
        self.stop_reason = reason
        return End(FinalResult(self.outcome or reason))

    def _before_tools(self, response: ModelResponse) -> End | None:
        """Reject an incomplete or invalid response before any tool runs."""
        self._retry = False
        self.response_lengths.append(response.usage.output_tokens)
        if response.finish_reason == "length":
            return self._stop("response_truncated")
        calls = [
            {
                "id": c.tool_call_id,
                "name": c.tool_name,
                "arguments": c.args
                if isinstance(c.args, str)
                else c.args_as_json_str(),
            }
            for c in response.tool_calls
        ]
        if not calls:
            self.invalid_tools.append("__empty__")
            return self._stop(classify_empty_tool_calls(response.text or ""))
        error, args = self.history.validate_batch(calls)
        if error:
            self.invalid_tools.extend(c["name"] or "__empty__" for c in calls)
            return self._stop(error)
        self._dispatch = None
        self._batch = {
            c["id"]: (c["name"], a) for c, a in zip(calls, args, strict=True)
        }
        if len(self._batch) != len(calls):
            self.invalid_tools.extend(c["name"] for c in calls)
            return self._stop("tool_parallel_violation")
        if len(calls) > 1:
            self.parallel_reads.append(len(calls))
        self.history.append_assistant(
            content=response.text,
            reasoning_content=response.thinking,
            tool_calls=[
                {
                    "type": "function",
                    "id": c["id"],
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in calls
            ],
        )
        return None

    def _after_tools(self, response: ModelResponse) -> End | None:
        """Honor the native terminal state before checking turn and time limits."""
        if self.outcome is not None:
            if self.outcome.get("status") == "error":
                return self._stop("infrastructure_error")
            if self.outcome.get("success"):
                return self._stop("success")
            return self._stop(
                "environment_step_limit"
                if self.outcome.get("truncated")
                else "terminated"
            )
        if self.turns >= self.max_turns:
            return self._stop("request_limit")
        if self.budget_exhausted is not None and self.budget_exhausted():
            return self._stop("episode_timeout")
        usage = response.usage
        self.history.maybe_compact(
            next_prompt_tokens(
                self.history.messages,
                self.history.tools,
                usage.total_tokens if usage.input_tokens else 0,
            )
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
            and isinstance(error.body, dict)
            and error.body.get("code") == "context_length_exceeded"
        ):
            raise error
        if self._retry or not self.history.maybe_compact(
            force=True, current_tokens=self.history.compaction.context_window
        ):
            return self._stop("context_length_exceeded")
        self._retry = True
        return ModelRequestNode(request=node.request)
