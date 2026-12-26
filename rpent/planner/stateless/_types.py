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

"""Internal types and protocols for the stateless code-policy planner driver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from rpent.planner.engine import (
    external_cancel_requested as external_cancel_requested,
)
from rpent.planner.engine import (
    uncancel_current_task as uncancel_current_task,
)


def _no_code_retry_instruction(submission_tool_name: str) -> str:
    return (
        f"Your previous response did not call the `{submission_tool_name}` tool. "
        f"You MUST call `{submission_tool_name}(code=...)` with one complete Python cell. "
        "If the task is already finished or cannot be completed, call "
        f"`robo.finish(...)` inside a `{submission_tool_name}(code=...)` cell."
    )


if TYPE_CHECKING:
    from rpent.planner.context.strategy import Request
    from rpent.planner.stateless.gate import _ToolGate


@dataclass(frozen=True)
class BackendTurnResult:
    """Structured transport outcome of a single code-policy model turn."""

    code: str | None = None
    status: str = "completed"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    last_request_tokens: int = 0
    requests: int = 0
    error: str | None = None
    retryable: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    """Async protocol implemented by code-submission backends driving ``StatelessPlanner``."""

    transport_name: str
    submission_tool_name: str
    model_name: str

    def extra_stats(self) -> Mapping[str, Any]:
        """Return optional backend-specific telemetry merged into ``PlannerResult.stats``."""
        ...

    def adapt_system_prompt(self, system_prompt: str) -> str:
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


__all__ = [
    "Backend",
    "BackendTurnResult",
    "_no_code_retry_instruction",
    "external_cancel_requested",
    "uncancel_current_task",
]
