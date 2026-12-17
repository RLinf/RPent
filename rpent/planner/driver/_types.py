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

"""Internal types and protocols for the stateless planner driver."""

from __future__ import annotations

import asyncio
import sys
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from rpent.planner.context.types import HistoryStore

if TYPE_CHECKING:
    from rpent.planner.context.strategy import Capability, Request
    from rpent.planner.driver.gate import _ToolGate
    from rpent.planner.driver.retry import _RetryBudget


class _NullEventSink:
    """Lightweight no-op event sink avoiding runtime dashboard imports."""

    @property
    def enabled(self) -> bool:
        return False

    def emit(self, event: Any) -> None:
        return None


def uncancel_current_task() -> None:
    """Clear pending cancellation counts on the current asyncio task, if any."""
    if sys.version_info < (3, 11):
        return
    task = asyncio.current_task()
    if task is not None:
        while task.cancelling() > 0:
            task.uncancel()


def external_cancel_requested(
    *,
    cancel_requested: bool,
    inner_cancelled: bool = False,
) -> bool:
    """Return True when cancellation came from outside rather than ``cancel_requested``."""
    if sys.version_info >= (3, 11):
        task = asyncio.current_task()
        return task is not None and task.cancelling() > 0 and not cancel_requested
    return not cancel_requested and not inner_cancelled


def _no_code_retry_instruction(submission_tool_name: str) -> str:
    return (
        f"Your previous response did not call the `{submission_tool_name}` tool. "
        f"You MUST call `{submission_tool_name}(code=...)` with one complete Python cell. "
        "If the task is already finished or cannot be completed, call "
        f"`robo.finish(...)` inside a `{submission_tool_name}(code=...)` cell."
    )


@dataclass(frozen=True)
class BackendTurnResult:
    """Structured transport outcome of a single model turn."""

    code: str | None = None
    status: str = "completed"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    error: str | None = None
    retryable: bool = False
    is_capacity: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    """Async protocol implemented by model transports driving ``ContextDriver``."""

    transport_name: str
    submission_tool_name: str
    model_name: str
    capability: Capability
    supports_operator_tools: bool

    @property
    def trace_stats(self) -> dict[str, Any] | None:
        """Return optional finalized trace statistics for this backend."""
        ...

    def validate_policy_tools(self, policy_tools: Any) -> None:
        """Validate backend compatibility with the configured policy tools."""
        ...

    def adapt_system_prompt(
        self, system_prompt: str, *, has_operator_tools: bool = False
    ) -> str:
        """Adapt the base system prompt for this backend's transport semantics."""
        ...

    def attach_capture(self, env_state: Any, conversation_id: str) -> None:
        """Attach optional trace capture for the active run."""
        ...

    async def submit_turn(
        self,
        *,
        request: Request,
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Run one model turn and return at most one validated Python cell."""
        ...

    def cancel(self) -> None:
        """Cancel an in-flight model submission turn, if any."""
        ...

    async def aclose(self) -> None:
        """Release any persistent client or transport resources."""
        ...


@dataclass
class _SolveState:
    started: float
    stop_event: threading.Event
    budget: _RetryBudget
    gate: _ToolGate
    effective_system_prompt: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    usage_observed: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    history: HistoryStore = field(default_factory=HistoryStore)
    retries_used: int = 0
    capacity_fast_retries: int = 0
    stop_reason: str = "completed"
    stop_detail: str | None = None
    error_msg: str | None = None
    execution_certain: bool = True
    cleanup_complete: bool = True
    allow_new_session: bool = True
    process_interrupted: bool = False
    interrupt_claimed: bool = False
    finish_result: dict[str, Any] | None = None
    no_code_retries: int = 0
    side_effect_turn_retries: int = 0
    side_effect_cap_retries: int = 0
    extra_instruction: str | None = None
    turn: int = 0
    done: bool = False

    def accumulate_usage(self, res: BackendTurnResult) -> None:
        self.input_tokens += int(res.input_tokens or 0)
        self.cached_input_tokens += int(res.cached_input_tokens or 0)
        self.output_tokens += int(res.output_tokens or 0)
        self.reasoning_output_tokens += int(res.reasoning_output_tokens or 0)
        self.requests += int(res.requests or 0)
        if (
            self.input_tokens
            or self.cached_input_tokens
            or self.output_tokens
            or self.reasoning_output_tokens
            or self.requests
            or res.metadata.get("usage_observed")
        ):
            self.usage_observed = True


def _effective_code(state: _SolveState, turn_result: BackendTurnResult) -> str | None:
    return (
        state.gate.accepted_code
        if state.gate.accepted_code is not None
        else turn_result.code
    )
