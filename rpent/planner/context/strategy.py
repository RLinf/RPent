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

"""Context strategy base class, turn state, requests, validation, and built-in loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rpent.planner.context.types import (
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    ObservationSnapshot,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
)

BUILTIN_CONTEXT_STRATEGIES: tuple[str, ...] = ("default", "reconstructed_history")


@dataclass(frozen=True)
class StrategyDefaults:
    """Optional planner execution defaults recommended by a context strategy."""

    max_turns: int | None = None
    code_timeout_s: float | None = None
    code_max_calls: int | None = None
    reasoning_effort: str | None = None
    codex_sandbox: str | None = None


@dataclass(frozen=True)
class ExecutionLimits:
    """Resolved execution limits for the current planner run."""

    max_turns: int
    code_timeout_s: float
    code_max_calls: int
    wall_timeout_s: float | None = None


@dataclass(frozen=True)
class TokenBudget:
    """Input token window budget for the current turn."""

    window: int


@dataclass(frozen=True)
class TurnContext:
    """Immutable snapshot of planner state passed to ``BaseContextStrategy.build_request``."""

    turn: int
    task_prompt: str
    system_prompt: str
    events: HistoryStore
    observation: ObservationSnapshot | None
    namespace_epoch: int
    limits: ExecutionLimits
    budget: TokenBudget
    extra_instruction: str | None
    output_dir: Path | None = None


@dataclass(frozen=True)
class Request:
    """Immutable model request constructed by a context strategy."""

    system: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))


class BaseContextStrategy:
    """Base class for planner context-construction strategies."""

    name: str = "base"
    defaults: StrategyDefaults = StrategyDefaults()

    def build_request(self, ctx: TurnContext) -> Request:
        """Build the model Request for the current turn."""
        raise NotImplementedError

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt unchanged by default."""
        return system_prompt


def load_strategy(spec: str) -> BaseContextStrategy | None:
    """Load a built-in context strategy (``'default'`` or ``'reconstructed_history'``)."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Strategy spec must be a non-empty string")
    cleaned = spec.strip()
    if cleaned == "default":
        return None
    if cleaned == "reconstructed_history":
        from rpent.planner.context.reconstructed_history import (
            ReconstructedHistoryStrategy,
        )

        return ReconstructedHistoryStrategy()
    raise ValueError(
        f"Unsupported context strategy {spec!r}; expected one of: "
        f"{', '.join(BUILTIN_CONTEXT_STRATEGIES)}"
    )


def estimate_request_tokens(request: Request) -> int:
    """Estimate input tokens for a Request using UTF-8 bytes // 3 plus images."""
    text_parts: list[str] = [request.system] if request.system else []
    image_count = 0
    for item in request.items:
        for part in item.parts:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, ToolCallPart):
                text_parts.extend((part.name, dump_json_strict(dict(part.arguments))))
            elif isinstance(part, ToolResultPart):
                text_parts.extend((part.name, dump_json_strict(part.content)))
            elif isinstance(part, ImagePart):
                image_count += 1
    return estimate_tokens(*text_parts, image_count=image_count)


def validate_request(
    request: Request,
    *,
    max_input_tokens: int | None = None,
) -> int:
    """Validate basic request invariants, tool call/result pairing, and token budget."""
    if not request.items:
        raise InvalidRequestError("Request.items must not be empty")

    pending_calls: dict[str, str] = {}
    seen_call_ids: set[str] = set()

    for idx, item in enumerate(request.items):
        if item.role not in ("user", "assistant", "tool"):
            raise InvalidRequestError(f"Item {idx}: invalid role {item.role!r}")
        if not item.parts:
            raise InvalidRequestError(f"Item {idx}: Item.parts must not be empty")
        if pending_calls and item.role != "tool":
            raise InvalidRequestError(
                f"Item {idx}: expected role='tool' for pending call(s) "
                f"{sorted(pending_calls)}, got role={item.role!r}"
            )
        if item.role == "tool" and not pending_calls:
            raise InvalidRequestError(
                f"Item {idx}: unexpected role='tool' without pending tool calls"
            )
        has_tool_result = False
        for part in item.parts:
            if isinstance(part, TextPart) and not part.text:
                raise InvalidRequestError(
                    f"Item {idx}: TextPart.text must not be empty"
                )
            elif isinstance(part, ImagePart):
                if not part.data or not part.media_type:
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart requires non-empty data and media_type"
                    )
                if item.role not in ("user", "tool"):
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart is only allowed in 'user' or 'tool' items"
                    )
            elif isinstance(part, ToolCallPart):
                if item.role != "assistant" or not part.call_id or not part.name:
                    raise InvalidRequestError(
                        f"Item {idx}: invalid ToolCallPart in role={item.role!r}"
                    )
                if part.call_id in seen_call_ids:
                    raise InvalidRequestError(
                        f"Item {idx}: duplicate ToolCallPart.call_id {part.call_id!r}"
                    )
                seen_call_ids.add(part.call_id)
                pending_calls[part.call_id] = part.name
            elif isinstance(part, ToolResultPart):
                expected = pending_calls.pop(part.call_id, None)
                if item.role != "tool" or expected is None or part.name != expected:
                    raise InvalidRequestError(
                        f"Item {idx}: invalid or unmatched ToolResultPart {part.call_id!r}"
                    )
                has_tool_result = True
            elif not isinstance(part, TextPart):
                raise InvalidRequestError(
                    f"Item {idx}: unsupported part type {type(part).__name__}"
                )
        if item.role == "tool" and not has_tool_result:
            raise InvalidRequestError(
                f"Item {idx}: role='tool' item must contain at least one ToolResultPart"
            )

    if pending_calls:
        raise InvalidRequestError(
            f"Unclosed pending tool call(s): {sorted(pending_calls)}"
        )
    if request.items[-1].role not in ("user", "tool"):
        raise InvalidRequestError(
            f"Request.items must end with 'user' or 'tool', got {request.items[-1].role!r}"
        )

    estimated = estimate_request_tokens(request)
    if max_input_tokens is not None and estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated
