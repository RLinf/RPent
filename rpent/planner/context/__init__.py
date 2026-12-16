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

"""Context contract, validation, and strategy loading for planner backends."""

from __future__ import annotations

from rpent.planner.context.history_first import HistoryFirstStrategy
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    Capability,
    ContextStrategy,
    Decision,
    ExecutionLimits,
    Request,
    StrategyDefaults,
    TokenBudget,
    TurnContext,
    estimate_request_tokens,
    load_strategy,
    validate_capability,
    validate_request,
)
from rpent.planner.context.types import (
    CellRecord,
    ContextCapabilityError,
    ContextError,
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    ObservationSnapshot,
    TextPart,
    ToolCallPart,
    ToolCallRecord,
    ToolResultPart,
)

__all__ = [
    "BaseContextStrategy",
    "Capability",
    "CellRecord",
    "ContextCapabilityError",
    "ContextError",
    "ContextStrategy",
    "Decision",
    "ExecutionLimits",
    "HistoryFirstStrategy",
    "HistoryStore",
    "ImagePart",
    "InputTokenBudgetExceeded",
    "InvalidRequestError",
    "Item",
    "ObservationSnapshot",
    "Request",
    "StrategyDefaults",
    "TextPart",
    "TokenBudget",
    "ToolCallPart",
    "ToolCallRecord",
    "ToolResultPart",
    "TurnContext",
    "estimate_request_tokens",
    "load_strategy",
    "validate_capability",
    "validate_request",
]
