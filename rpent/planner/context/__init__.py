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

"""Pluggable context strategies and neutral turn-request types."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rpent.planner.context.adapters import (
    request_to_openai_messages,
    request_to_pydantic_ai,
)
from rpent.planner.context.strategy import (
    BaseCompactionStrategy,
    BaseContextStrategy,
    ExecutionLimits,
    Request,
    StrategyDefaults,
    TokenBudget,
    TurnContext,
    estimate_request_tokens,
    load_strategy,
    validate_request,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    IMAGE_TOKEN_ESTIMATE,
    PYTHON_TOOL_NAME,
    CellRecord,
    ContextError,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    ObservationSnapshot,
    Part,
    Role,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
    format_tool_result_content,
    infer_image_media_type,
    sanitize_json_value,
)

if TYPE_CHECKING:
    from rpent.planner.context.adaptive_history import AdaptiveHistoryStrategy
    from rpent.planner.context.reconstructed_history import (
        BUDGET_SCOPE_NOTE,
        ReconstructedHistoryStrategy,
    )

__all__ = [
    "BUDGET_SCOPE_NOTE",
    "DEFAULT_MAX_CELLS",
    "DEFAULT_MAX_INPUT_TOKENS",
    "DEFAULT_STATELESS_CODE_MAX_CALLS",
    "DEFAULT_STATELESS_CODE_TIMEOUT_S",
    "IMAGE_TOKEN_ESTIMATE",
    "PYTHON_TOOL_NAME",
    "AdaptiveHistoryStrategy",
    "BaseCompactionStrategy",
    "BaseContextStrategy",
    "CellRecord",
    "ContextError",
    "ExecutionLimits",
    "HistoryStore",
    "ImagePart",
    "InputTokenBudgetExceeded",
    "InvalidRequestError",
    "Item",
    "ObservationSnapshot",
    "Part",
    "ReconstructedHistoryStrategy",
    "Request",
    "Role",
    "StrategyDefaults",
    "TextPart",
    "ThinkingPart",
    "TokenBudget",
    "ToolCallPart",
    "ToolResultPart",
    "TurnContext",
    "dump_json_strict",
    "estimate_request_tokens",
    "estimate_tokens",
    "format_tool_result_content",
    "infer_image_media_type",
    "load_strategy",
    "request_to_openai_messages",
    "request_to_pydantic_ai",
    "sanitize_json_value",
    "validate_request",
]


def __getattr__(name: str) -> Any:
    """Lazy-load history strategies so core context imports stay stdlib-only."""
    if name == "AdaptiveHistoryStrategy":
        from rpent.planner.context.adaptive_history import AdaptiveHistoryStrategy

        return AdaptiveHistoryStrategy
    if name in ("BUDGET_SCOPE_NOTE", "ReconstructedHistoryStrategy"):
        from rpent.planner.context import reconstructed_history

        return getattr(reconstructed_history, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
