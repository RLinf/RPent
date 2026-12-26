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
    ResponsesPayload,
    item_to_openai_messages,
    item_to_response_items,
    request_to_openai_messages,
    request_to_pydantic_ai,
    request_to_responses_payload,
)
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    ExecutionLimits,
    MessageContext,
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
    FrozenMapping,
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
    from rpent.planner.context.prefix_compaction import (
        DEFAULT_PREFIX_COMPACTION,
        DEFAULT_VISION_TOKENS,
        PrefixCompactionConfig,
        PrefixCompactionStrategy,
        VisionTokenConfig,
    )
    from rpent.planner.context.reconstructed_history import (
        BUDGET_SCOPE_NOTE,
        ReconstructedHistoryStrategy,
    )

__all__ = [
    "BUDGET_SCOPE_NOTE",
    "DEFAULT_MAX_CELLS",
    "DEFAULT_MAX_INPUT_TOKENS",
    "DEFAULT_PREFIX_COMPACTION",
    "DEFAULT_STATELESS_CODE_MAX_CALLS",
    "DEFAULT_STATELESS_CODE_TIMEOUT_S",
    "DEFAULT_VISION_TOKENS",
    "IMAGE_TOKEN_ESTIMATE",
    "PYTHON_TOOL_NAME",
    "BaseContextStrategy",
    "CellRecord",
    "ContextError",
    "ExecutionLimits",
    "FrozenMapping",
    "HistoryStore",
    "ImagePart",
    "InputTokenBudgetExceeded",
    "InvalidRequestError",
    "Item",
    "MessageContext",
    "ObservationSnapshot",
    "Part",
    "PrefixCompactionConfig",
    "PrefixCompactionStrategy",
    "ReconstructedHistoryStrategy",
    "Request",
    "ResponsesPayload",
    "Role",
    "StrategyDefaults",
    "TextPart",
    "ThinkingPart",
    "TokenBudget",
    "ToolCallPart",
    "ToolResultPart",
    "TurnContext",
    "VisionTokenConfig",
    "dump_json_strict",
    "estimate_request_tokens",
    "estimate_tokens",
    "format_tool_result_content",
    "infer_image_media_type",
    "item_to_openai_messages",
    "item_to_response_items",
    "load_strategy",
    "request_to_openai_messages",
    "request_to_pydantic_ai",
    "request_to_responses_payload",
    "sanitize_json_value",
    "validate_request",
]


_LAZY_EXPORTS: dict[str, str] = {
    "BUDGET_SCOPE_NOTE": "rpent.planner.context.reconstructed_history",
    "ReconstructedHistoryStrategy": "rpent.planner.context.reconstructed_history",
    "DEFAULT_PREFIX_COMPACTION": "rpent.planner.context.prefix_compaction",
    "DEFAULT_VISION_TOKENS": "rpent.planner.context.prefix_compaction",
    "PrefixCompactionConfig": "rpent.planner.context.prefix_compaction",
    "PrefixCompactionStrategy": "rpent.planner.context.prefix_compaction",
    "VisionTokenConfig": "rpent.planner.context.prefix_compaction",
}


def __getattr__(name: str) -> Any:
    """Lazy-load optional strategy modules so core context imports stay stdlib-only."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        from importlib import import_module

        return getattr(import_module(module_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
