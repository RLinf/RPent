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

"""Context strategy protocols, turn state, requests, validation, and dynamic loader."""

from __future__ import annotations

import importlib
import inspect
import math
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Protocol

from rpent.planner.context.types import (
    ContextCapabilityError,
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


class Capability(IntEnum):
    """Backend context-shaping capability levels in ascending order."""

    PROMPT_ONLY = 0
    FULL = 1


class Decision(Enum):
    """Control-flow decision returned after a tool result is observed."""

    CONTINUE = "continue"
    END_TURN = "end_turn"


@dataclass(frozen=True)
class StrategyDefaults:
    """Optional planner execution defaults recommended by a context strategy."""

    max_turns: int | None = None
    code_timeout_s: float | None = None
    code_max_calls: int | None = None
    reasoning_effort: str | None = None
    codex_sandbox: str | None = None

    def __post_init__(self) -> None:
        if self.max_turns is not None and (
            isinstance(self.max_turns, bool)
            or not isinstance(self.max_turns, int)
            or self.max_turns <= 0
        ):
            raise ValueError(
                f"StrategyDefaults.max_turns must be a positive integer, got {self.max_turns!r}"
            )
        if self.code_timeout_s is not None and (
            isinstance(self.code_timeout_s, bool)
            or not isinstance(self.code_timeout_s, (int, float))
            or not math.isfinite(self.code_timeout_s)
            or self.code_timeout_s <= 0
        ):
            raise ValueError(
                "StrategyDefaults.code_timeout_s must be finite and greater than 0, "
                f"got {self.code_timeout_s!r}"
            )
        if self.code_max_calls is not None and (
            isinstance(self.code_max_calls, bool)
            or not isinstance(self.code_max_calls, int)
            or self.code_max_calls <= 0
        ):
            raise ValueError(
                "StrategyDefaults.code_max_calls must be a positive integer, "
                f"got {self.code_max_calls!r}"
            )
        if self.reasoning_effort is not None or self.codex_sandbox is not None:
            from rpent.planner.base import CODEX_SANDBOX_CHOICES, REASONING_EFFORTS

            if self.reasoning_effort is not None and (
                not isinstance(self.reasoning_effort, str)
                or not self.reasoning_effort.strip()
                or self.reasoning_effort not in REASONING_EFFORTS
            ):
                raise ValueError(
                    "StrategyDefaults.reasoning_effort must be one of "
                    f"{', '.join(REASONING_EFFORTS)}, got {self.reasoning_effort!r}"
                )
            if self.codex_sandbox is not None and (
                not isinstance(self.codex_sandbox, str)
                or self.codex_sandbox not in CODEX_SANDBOX_CHOICES
            ):
                raise ValueError(
                    "StrategyDefaults.codex_sandbox must be one of "
                    f"{', '.join(CODEX_SANDBOX_CHOICES)}, got {self.codex_sandbox!r}"
                )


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
    """Immutable snapshot of planner state passed to ContextStrategy.build_request."""

    turn: int
    task_prompt: str
    system_prompt: str
    events: HistoryStore
    observation: ObservationSnapshot | None
    namespace_epoch: int
    namespace_vars: tuple[str, ...] | None
    limits: ExecutionLimits
    budget: TokenBudget
    extra_instruction: str | None
    output_dir: Path | None = None


@dataclass(frozen=True)
class Request:
    """Immutable model request constructed by a ContextStrategy."""

    system: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))


class ContextStrategy(Protocol):
    """Protocol implemented by planner context-construction strategies."""

    name: str
    required_capability: Capability
    defaults: StrategyDefaults

    def build_request(self, ctx: TurnContext) -> Request:
        """Build the model Request for the current turn."""
        ...

    def on_tool_result(
        self,
        ctx: TurnContext,
        call: ToolCallPart,
        result: ToolResultPart,
    ) -> Decision:
        """Decide whether to continue or end the model turn after a tool result."""
        ...

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Optionally adapt the rendered system prompt for this strategy."""
        ...

    def next_overflow_window(
        self,
        current_window: int,
        *,
        estimated_tokens: int | None = None,
    ) -> int | None:
        """Optionally return a smaller positive target window (0 < next_window < current_window) to retry after an overflow error."""
        ...


class BaseContextStrategy:
    """Convenience base class with sensible defaults for ContextStrategy."""

    name: str = "base"
    required_capability: Capability = Capability.FULL
    defaults: StrategyDefaults = StrategyDefaults()

    def build_request(self, ctx: TurnContext) -> Request:
        """Build the model Request for the current turn."""
        raise NotImplementedError

    def on_tool_result(
        self,
        ctx: TurnContext,
        call: ToolCallPart,
        result: ToolResultPart,
    ) -> Decision:
        """Continue the model turn by default after observing a tool result."""
        return Decision.CONTINUE

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt unchanged by default."""
        return system_prompt

    def next_overflow_window(
        self,
        current_window: int,
        *,
        estimated_tokens: int | None = None,
    ) -> int | None:
        """Return None by default (no overflow window retry)."""
        return None


def _validate_strategy_instance(strategy: Any, spec: str) -> ContextStrategy:
    name = getattr(strategy, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise TypeError(
            f"Strategy {spec!r} must define a non-empty string 'name' attribute"
        )
    capability = getattr(strategy, "required_capability", None)
    if not isinstance(capability, Capability):
        raise TypeError(
            f"Strategy {spec!r} must define 'required_capability' as a Capability"
        )
    defaults = getattr(strategy, "defaults", None)
    if not isinstance(defaults, StrategyDefaults):
        raise TypeError(
            f"Strategy {spec!r} must define 'defaults' as a StrategyDefaults"
        )
    for method_name in ("build_request", "on_tool_result"):
        if not callable(getattr(strategy, method_name, None)):
            raise TypeError(
                f"Strategy {spec!r} is missing callable method {method_name!r}"
            )
    for method_name in ("adapt_system_prompt", "next_overflow_window"):
        hook = getattr(strategy, method_name, None)
        if hook is not None and not callable(hook):
            raise TypeError(
                f"Strategy {spec!r} optional hook {method_name!r} must be callable or None"
            )
    return strategy


def load_strategy(spec: str) -> ContextStrategy | None:
    """Load a built-in or ``module:Class`` ContextStrategy from a spec string."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Strategy spec must be a non-empty string")
    cleaned = spec.strip()

    if cleaned == "native":
        return None

    if cleaned == "history_first":
        module = importlib.import_module("rpent.planner.context.history_first")
        cls = module.HistoryFirstStrategy
        return _validate_strategy_instance(cls(), cleaned)

    if ":" not in cleaned:
        raise ValueError(
            f"Invalid strategy spec {spec!r}; expected 'native', "
            "'history_first', or 'module:Class'"
        )
    module_name, attr_name = cleaned.split(":", 1)
    if not module_name or not attr_name or ":" in attr_name:
        raise ValueError(f"Invalid strategy spec {spec!r}; expected 'module:Class'")
    if module_name.startswith("."):
        raise ValueError(
            f"Invalid strategy spec {spec!r}; relative module imports are not allowed"
        )

    module = importlib.import_module(module_name)
    target = getattr(module, attr_name)
    if inspect.isclass(target):
        instance = target()
    elif callable(getattr(target, "build_request", None)):
        instance = target
    else:
        raise TypeError(
            f"Strategy target {cleaned!r} must be a class or ContextStrategy instance"
        )
    return _validate_strategy_instance(instance, cleaned)


def estimate_request_tokens(request: Request) -> int:
    """Estimate input tokens for a Request using UTF-8 bytes // 3 plus images."""
    text_parts: list[str] = []
    if request.system:
        text_parts.append(request.system)
    image_count = 0

    for item in request.items:
        for part in item.parts:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, ToolCallPart):
                text_parts.append(part.name)
                text_parts.append(dump_json_strict(dict(part.arguments)))
            elif isinstance(part, ToolResultPart):
                text_parts.append(part.name)
                text_parts.append(dump_json_strict(part.content))
            elif isinstance(part, ImagePart):
                image_count += 1

    return estimate_tokens(*text_parts, image_count=image_count)


def validate_capability(
    strategy: ContextStrategy,
    backend_capability: Capability,
) -> None:
    """Ensure the backend satisfies the strategy's required capability."""
    if strategy.required_capability > backend_capability:
        raise ContextCapabilityError(
            f"Strategy {strategy.name!r} requires capability "
            f"{strategy.required_capability.name}, but backend only supports "
            f"{backend_capability.name}"
        )


def validate_request(
    request: Request,
    *,
    max_input_tokens: int | None = None,
) -> int:
    """Validate structural invariants, tool call/result pairing, and token budget."""
    if not request.items:
        raise InvalidRequestError("Request.items must not be empty")

    pending_calls: dict[str, str] = {}
    seen_call_ids: set[str] = set()

    for idx, item in enumerate(request.items):
        if item.role == "system":
            raise InvalidRequestError(
                f"Item {idx}: role='system' is not allowed in Request.items; "
                "use Request.system"
            )
        if item.role not in ("user", "assistant", "tool"):
            raise InvalidRequestError(f"Item {idx}: invalid role {item.role!r}")
        if not item.parts:
            raise InvalidRequestError(f"Item {idx}: Item.parts must not be empty")
        if pending_calls and item.role != "tool":
            raise InvalidRequestError(
                f"Item {idx}: expected role='tool' to resolve pending tool "
                f"call(s) {sorted(pending_calls)}, got role={item.role!r}"
            )

        has_tool_result = False
        for part in item.parts:
            if isinstance(part, TextPart):
                if part.text == "":
                    raise InvalidRequestError(
                        f"Item {idx}: TextPart.text must not be empty"
                    )
            elif isinstance(part, ImagePart):
                if len(part.data) == 0:
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart.data must not be empty"
                    )
                if not part.media_type:
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart.media_type must not be empty"
                    )
                if item.role not in ("user", "tool"):
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart is only allowed in 'user' or "
                        f"'tool' items, got role={item.role!r}"
                    )
            elif isinstance(part, ToolCallPart):
                if item.role != "assistant":
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart is only allowed in "
                        f"'assistant' items, got role={item.role!r}"
                    )
                if not part.call_id:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart.call_id must not be empty"
                    )
                if not part.name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolCallPart.name must not be empty"
                    )
                if part.call_id in seen_call_ids:
                    raise InvalidRequestError(
                        f"Item {idx}: duplicate ToolCallPart.call_id {part.call_id!r}"
                    )
                seen_call_ids.add(part.call_id)
                pending_calls[part.call_id] = part.name
            elif isinstance(part, ToolResultPart):
                if item.role != "tool":
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart is only allowed in 'tool' "
                        f"items, got role={item.role!r}"
                    )
                if not part.call_id:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart.call_id must not be empty"
                    )
                if part.call_id not in pending_calls:
                    raise InvalidRequestError(
                        f"Item {idx}: orphan ToolResultPart.call_id "
                        f"{part.call_id!r} with no matching pending ToolCallPart"
                    )
                expected_name = pending_calls[part.call_id]
                if not part.name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart.name must not be empty"
                    )
                if part.name != expected_name:
                    raise InvalidRequestError(
                        f"Item {idx}: ToolResultPart.name {part.name!r} does not "
                        f"match ToolCallPart.name {expected_name!r} for call_id "
                        f"{part.call_id!r}"
                    )
                has_tool_result = True
                pending_calls.pop(part.call_id)
            else:
                raise InvalidRequestError(
                    f"Item {idx}: unsupported part type {type(part).__name__}"
                )

        if item.role == "tool" and not has_tool_result:
            raise InvalidRequestError(
                f"Item {idx}: role='tool' item must contain at least one ToolResultPart"
            )

    if pending_calls:
        raise InvalidRequestError(
            "Unclosed pending tool call(s) at end of Request.items: "
            f"{sorted(pending_calls)}"
        )
    if request.items[-1].role not in ("user", "tool"):
        raise InvalidRequestError(
            "Request.items must end with role='user' or role='tool', "
            f"got role={request.items[-1].role!r}"
        )

    estimated = estimate_request_tokens(request)
    if max_input_tokens is not None and estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated
