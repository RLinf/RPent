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

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Generic, TypeVar, get_args, get_origin

from rpent.planner.context.types import (
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    ObservationSnapshot,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
    format_tool_result_content,
    sanitize_json_value,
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

    def __post_init__(self) -> None:
        if (
            isinstance(self.window, bool)
            or not isinstance(self.window, int)
            or self.window < 1
        ):
            raise ValueError("TokenBudget.window must be a positive integer")


@dataclass(frozen=True)
class TurnContext:
    """Immutable snapshot of planner state passed to ``BaseContextStrategy[TurnContext].build_request``."""

    turn: int
    task_prompt: str
    system_prompt: str
    events: HistoryStore
    observation: ObservationSnapshot | None
    limits: ExecutionLimits
    budget: TokenBudget
    extra_instruction: str | None
    output_dir: Path | None = None
    memo: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "memo", MappingProxyType(deepcopy(dict(self.memo))))


@dataclass(frozen=True)
class Request:
    """Immutable model request constructed by a context strategy."""

    system: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))


@dataclass(frozen=True)
class MessageContext:
    """Immutable message-history snapshot passed to ``BaseContextStrategy[MessageContext].build_request``."""

    request: Request
    turn: int = 0
    tools: tuple[Mapping[str, Any], ...] = ()
    budget: TokenBudget | None = None
    current_tokens: int | None = None
    force_compact: bool = False
    count_text: Callable[[str], int] | None = None
    count_image_tokens: Callable[[bytes], int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tools, tuple):
            object.__setattr__(self, "tools", tuple(self.tools))


CtxT = TypeVar("CtxT", TurnContext, MessageContext)


class BaseContextStrategy(Generic[CtxT]):
    """Base class for planner context-construction and compaction strategies."""

    name: str = "base"
    context_type: ClassVar[type[TurnContext | MessageContext]] = TurnContext
    _resolved_context_type: ClassVar[type[TurnContext | MessageContext] | None] = None
    defaults: StrategyDefaults = StrategyDefaults()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        candidates: set[Any] = set()
        if "context_type" in cls.__dict__:
            candidates.add(cls.__dict__["context_type"])
        for orig_base in cls.__dict__.get("__orig_bases__", ()):
            origin = get_origin(orig_base)
            if origin is BaseContextStrategy or (
                isinstance(origin, type) and issubclass(origin, BaseContextStrategy)
            ):
                args = get_args(orig_base)
                if len(args) == 1 and not isinstance(args[0], TypeVar):
                    candidates.add(args[0])
        for base in cls.__bases__:
            if (
                issubclass(base, BaseContextStrategy)
                and base._resolved_context_type is not None
            ):
                candidates.add(base._resolved_context_type)
        for candidate in candidates:
            if not (
                isinstance(candidate, type)
                and issubclass(candidate, (TurnContext, MessageContext))
            ):
                raise TypeError(
                    f"{cls.__name__} context_type must be TurnContext or MessageContext, "
                    f"got {candidate!r}"
                )
        if len(candidates) > 1:
            names = ", ".join(sorted(c.__name__ for c in candidates))
            raise TypeError(
                f"{cls.__name__} declares conflicting context types: {names}"
            )
        if len(candidates) == 1:
            resolved = next(iter(candidates))
            cls.context_type = resolved
            cls._resolved_context_type = resolved
        else:
            cls._resolved_context_type = None

    def build_request(self, ctx: CtxT) -> Request:
        """Build the model Request for the current turn."""
        raise NotImplementedError

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt unchanged by default."""
        return system_prompt


def require_strategy_context(
    strategy: Any,
    expected: type[CtxT],
    *,
    caller: str,
) -> BaseContextStrategy[CtxT]:
    """Validate that ``strategy`` is a ``BaseContextStrategy`` bound to ``expected``."""
    if not isinstance(strategy, BaseContextStrategy):
        raise TypeError(
            f"{caller} requires a BaseContextStrategy, got {type(strategy).__name__}"
        )
    if not issubclass(strategy.context_type, expected):
        raise ValueError(
            f"{caller} requires a {expected.__name__} context strategy; "
            f"got {type(strategy).__name__} with context_type={strategy.context_type.__name__}"
        )
    return strategy


def load_strategy(spec: str) -> BaseContextStrategy[TurnContext] | None:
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

        return require_strategy_context(
            ReconstructedHistoryStrategy(), TurnContext, caller="load_strategy"
        )
    raise ValueError(
        f"Unsupported context strategy {spec!r}; expected one of: "
        f"{', '.join(BUILTIN_CONTEXT_STRATEGIES)}"
    )


def estimate_request_tokens(request: Request) -> int:
    """Estimate input tokens for a Request using UTF-8 bytes // 3 plus images."""
    text_parts: list[str] = [request.system] if request.system else []
    image_count = 0
    extra_tokens = 0
    for item in request.items:
        for part in item.parts:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, ThinkingPart):
                if part.text:
                    text_parts.append(part.text)
                if part.signature:
                    extra_tokens += max(1, len(part.signature.encode("utf-8")) // 4)
                if part.provider_details:
                    remaining = sanitize_json_value(
                        part.provider_details,
                        strip_keys=(
                            frozenset({"summary", "raw_content"})
                            if part.text
                            else frozenset()
                        ),
                    )
                    if remaining:
                        text_parts.append(dump_json_strict(remaining))
                    elif not part.text and not part.signature:
                        extra_tokens += 1
            elif isinstance(part, ImagePart):
                image_count += 1
            elif isinstance(part, ToolCallPart):
                text_parts.append(part.name)
                if part.raw_arguments is not None and part.raw_arguments.strip():
                    text_parts.append(part.raw_arguments)
                elif part.arguments:
                    text_parts.append(dump_json_strict(dict(part.arguments)))
            elif isinstance(part, ToolResultPart):
                text_parts.append(part.name)
                if part.content is not None:
                    text_parts.append(format_tool_result_content(part.content))
    return estimate_tokens(*text_parts, image_count=image_count) + extra_tokens


def validate_request(
    request: Request,
    *,
    max_input_tokens: int | None = None,
) -> int:
    """Validate structural, tool-call pairing, and optional input-token budget invariants."""
    if not request.items:
        raise InvalidRequestError("Request.items must not be empty")

    pending_calls: dict[str, str] = {}
    for idx, item in enumerate(request.items):
        if item.role not in ("user", "assistant", "tool"):
            raise InvalidRequestError(f"Item {idx}: invalid role {item.role!r}")
        if not item.parts:
            raise InvalidRequestError(f"Item {idx}: Item.parts must not be empty")
        if item.role != "tool" and pending_calls:
            raise InvalidRequestError(
                f"Item {idx}: unmatched ToolCallPart call_ids before {item.role!r} item: "
                f"{sorted(pending_calls)}"
            )

        saw_tool_result = False
        seen_assistant_calls: dict[str, str] = {}
        for part in item.parts:
            if isinstance(part, TextPart):
                if not part.text:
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
            elif isinstance(part, ThinkingPart):
                if item.role != "assistant":
                    raise InvalidRequestError(
                        f"Item {idx}: ThinkingPart is only allowed in 'assistant' items"
                    )
                if not part.text and not part.signature and not part.provider_details:
                    raise InvalidRequestError(
                        f"Item {idx}: ThinkingPart must include text, signature, or provider_details"
                    )
            elif isinstance(part, ToolCallPart):
                if item.role != "assistant":
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart is only allowed in 'assistant' items"
                    )
                if not part.call_id or not part.name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart requires non-empty call_id and name"
                    )
                if part.raw_arguments is not None and (
                    not isinstance(part.raw_arguments, str)
                    or not part.raw_arguments.strip()
                ):
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart.raw_arguments must be a non-empty JSON string or None"
                    )
                if part.call_id in seen_assistant_calls:
                    raise InvalidRequestError(
                        f"Item {idx}: duplicate ToolCallPart call_id {part.call_id!r}"
                    )
                seen_assistant_calls[part.call_id] = part.name
            elif isinstance(part, ToolResultPart):
                if item.role != "tool":
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart is only allowed in 'tool' items"
                    )
                if not part.call_id or not part.name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart requires non-empty call_id and name"
                    )
                expected_name = pending_calls.get(part.call_id)
                if expected_name is None:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart call_id {part.call_id!r} has no matching pending ToolCallPart"
                    )
                if part.name != expected_name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart name {part.name!r} does not match "
                        f"ToolCallPart name {expected_name!r} for call_id {part.call_id!r}"
                    )
                del pending_calls[part.call_id]
                saw_tool_result = True
            else:
                raise InvalidRequestError(
                    f"Item {idx}: unsupported part type {type(part).__name__}"
                )

        if item.role == "tool" and not saw_tool_result:
            raise InvalidRequestError(
                f"Item {idx}: 'tool' item must include at least one ToolResultPart"
            )
        if item.role == "assistant":
            pending_calls = seen_assistant_calls

    if pending_calls:
        raise InvalidRequestError(
            f"Request has unmatched ToolCallPart call_ids: {sorted(pending_calls)}"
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
