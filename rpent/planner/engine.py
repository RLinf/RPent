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

"""Unified context-strategy execution engine and turn protocol."""

from __future__ import annotations

import asyncio
import contextlib
import math
import queue
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from rpent.planner.base import (
    Planner,
    PlannerCancellation,
    PlannerResult,
    _wait_for_cleanup,
    run_planner_loop,
)
from rpent.planner.context.history import ConversationHistory
from rpent.planner.context.strategy import BaseContextStrategy, Request
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    InputTokenBudgetExceeded,
    InvalidRequestError,
)
from rpent.planner.stop import (
    CLEAR_ERROR_REASONS,
    ERROR_DETAIL_REASONS,
    build_stop_info,
)
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.components.env.scene import SceneCache
    from rpent.dashboard.interaction import DashboardInteractionPort
    from rpent.planner.context.prefix_compaction import PrefixCompactionConfig
    from rpent.planner.rollout.validation import ToolGuard
    from rpent.tools.toolkit import Toolkit

logger = get_logger("planner.engine")


def uncancel_current_task() -> None:
    """Clear pending cancellation counts on the current asyncio task, if any."""
    if sys.version_info < (3, 11):
        return
    task = asyncio.current_task()
    if task is not None:
        while task.cancelling() > 0:
            task.uncancel()


def external_cancel_requested(*, cancel_requested: bool) -> bool:
    """Return True when cancellation came from outside rather than ``cancel_requested``."""
    if sys.version_info >= (3, 11):
        task = asyncio.current_task()
        return task is not None and task.cancelling() > 0 and not cancel_requested
    return not cancel_requested


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_positive_finite(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _resolve_strategy_and_counters(
    strategy: BaseContextStrategy | PrefixCompactionConfig | None,
    *,
    count_text: Callable[[str], int] | None,
    count_image_tokens: Callable[[bytes], int] | None,
) -> tuple[
    BaseContextStrategy | None,
    Callable[[str], int] | None,
    Callable[[bytes], int] | None,
]:
    if strategy is None:
        return None, count_text, count_image_tokens

    if isinstance(strategy, BaseContextStrategy):
        strat_text, strat_img = strategy.token_counters()
        eff_text = count_text if count_text is not None else strat_text
        eff_img = count_image_tokens if count_image_tokens is not None else strat_img
        return strategy, eff_text, eff_img

    from rpent.planner.context.prefix_compaction import (
        PrefixCompactionConfig,
        PrefixCompactionStrategy,
    )

    if isinstance(strategy, PrefixCompactionConfig):
        return (
            PrefixCompactionStrategy(
                strategy,
                count_text=count_text,
                count_image_tokens_fn=count_image_tokens,
            ),
            count_text,
            count_image_tokens,
        )

    raise TypeError(
        "strategy must be a BaseContextStrategy, PrefixCompactionConfig, or None; "
        f"got {type(strategy).__name__}"
    )


async def _close_backend(backend: Any, state: _EngineState) -> tuple[bool, str | None]:
    """Close ``backend`` with consistent warning logging and ``cleanup_complete`` tracking."""
    close_task = asyncio.create_task(backend.aclose())
    try:
        await _wait_for_cleanup(close_task)
    except asyncio.CancelledError:
        if state.stop_event.is_set():
            uncancel_current_task()
            return False, None
        return True, None
    except Exception as exc:
        logger.warning("Backend %s aclose() failed: %s", type(backend).__name__, exc)
        state.cleanup_complete = False
        return False, f"{type(exc).__name__}: {exc}"
    return False, None


def _cancelled_result() -> PlannerResult:
    return PlannerResult(
        stop_reason="cancelled",
        stop_info=build_stop_info(
            reason="cancelled",
            detail="cancelled",
            execution_certain=False,
            process_interrupted=True,
            discard_scene=True,
        ),
    )


@dataclass(frozen=True)
class TurnOutcome:
    """Normalized outcome of one model turn inside ``ContextPlanner``."""

    status: str = "completed"
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    last_request_tokens: int = 0
    requests: int = 0
    error: str | None = None
    retryable: bool = False
    raw_result: Any = None
    usage_observed: bool = False


@dataclass
class _EngineState:
    """Unified mutable execution state shared across a single planner run."""

    started: float
    stop_event: threading.Event
    cancellation: PlannerCancellation
    history: ConversationHistory
    toolkit: Any
    max_turns: int
    turn: int = 0
    done: bool = False
    stop_reason: str = "completed"
    stop_detail: str | None = None
    error_msg: str | None = None
    finish_result: dict[str, Any] | None = None
    execution_certain: bool = True
    cleanup_complete: bool = True
    process_interrupted: bool = False
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    usage_observed: bool = False
    protocol_state: Any = None
    wall_timeout_s: float | None = None
    budget_exhausted: Callable[[], bool] | None = None
    scene_cache: Any = None

    def remaining_wall_s(self) -> float | None:
        if self.wall_timeout_s is None:
            return None
        return self.wall_timeout_s - (time.monotonic() - self.started)

    def halt(
        self,
        reason: str,
        *,
        detail: str | None = None,
        finish_result: Mapping[str, Any] | None = None,
        execution_certain: bool | None = None,
        discard_scene: bool = False,
    ) -> None:
        """Single exit transition updating stop state and safety flags."""
        if finish_result is not None:
            self.finish_result = dict(finish_result)
            custom = self.finish_result.get("stop_reason")
            self.stop_reason = (
                custom
                if reason == "finish" and isinstance(custom, str) and custom
                else reason
            )
            self.stop_detail = str(self.finish_result.get("summary") or "") or None
        else:
            self.stop_reason = reason
            self.stop_detail = detail
            if reason == "cancelled":
                self.process_interrupted = True
            if reason == "execution_state_unknown":
                self.execution_certain = False
            if reason in ERROR_DETAIL_REASONS:
                self.error_msg = detail
            elif reason in CLEAR_ERROR_REASONS:
                self.error_msg = None

        if execution_certain is not None:
            self.execution_certain = execution_certain
        if (discard_scene or reason == "cancelled") and self.scene_cache is not None:
            self.scene_cache.discard()
        self.done = True

    def accumulate_usage(self, outcome: TurnOutcome) -> None:
        """Accumulate per-turn token totals and update ``history.last_usage`` on success."""
        self.input_tokens += int(outcome.input_tokens or 0)
        self.cached_input_tokens += int(outcome.cached_input_tokens or 0)
        self.output_tokens += int(outcome.output_tokens or 0)
        self.reasoning_output_tokens += int(outcome.reasoning_output_tokens or 0)
        self.requests += int(outcome.requests or 0)
        if outcome.status == "completed" and outcome.last_request_tokens > 0:
            self.history.record_usage(int(outcome.last_request_tokens))
        if (
            self.input_tokens
            or self.cached_input_tokens
            or self.output_tokens
            or self.reasoning_output_tokens
            or self.requests
            or outcome.usage_observed
        ):
            self.usage_observed = True


class TurnProtocol(Protocol):
    """Protocol specializing ``ContextPlanner``'s single loop per execution mode."""

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Adapt ``system_prompt`` for this protocol's backend transport."""
        ...

    def cancel(self) -> None:
        """Request cancellation of any in-flight backend work."""
        ...

    def new_history(
        self, *, system_prompt: str, task_prompt: str
    ) -> ConversationHistory:
        """Construct the initial ``ConversationHistory`` for a single planner run."""
        ...

    async def on_start(
        self,
        state: _EngineState,
        *,
        input_queue: Any,
        dashboard_interaction: Any,
        tool_guard: Any,
    ) -> ConversationHistory:
        """Validate toolkit, initialize ``protocol_state``, and populate history."""
        ...

    async def before_turn(self, state: _EngineState) -> Request | None:
        """Prepare the current turn's ``Request``, or return ``None`` if halted."""
        ...

    def rebuild_forced_request(self, state: _EngineState) -> tuple[Request, bool]:
        """Rebuild the current turn's ``Request`` with ``force=True`` after overflow."""
        ...

    async def submit_turn(
        self,
        state: _EngineState,
        request: Request,
        *,
        overflow_retried: bool,
    ) -> TurnOutcome:
        """Submit ``request`` to the protocol's backend and return a ``TurnOutcome``."""
        ...

    async def execute_turn(self, state: _EngineState, outcome: TurnOutcome) -> None:
        """Record model output, execute tools/cells, and update stop state."""
        ...

    async def on_cleanup(
        self,
        state: _EngineState,
        *,
        dashboard_interaction: Any,
    ) -> bool:
        """Drain active work, close backend if owned, and return external-cancel flag."""
        ...

    def finalize_result(self, state: _EngineState) -> PlannerResult:
        """Build the terminal ``PlannerResult`` from ``state``."""
        ...


class ContextPlanner(Planner):
    """Unified single-loop planner driving any ``TurnProtocol`` and ``BaseContextStrategy``."""

    def __init__(
        self,
        *,
        protocol: TurnProtocol,
        strategy: BaseContextStrategy | PrefixCompactionConfig | None = None,
        context_window: int | None = None,
        planner_timeout_s: float | None = None,
        count_text: Callable[[str], int] | None = None,
        count_image_tokens: Callable[[bytes], int] | None = None,
        max_turns_default: int = DEFAULT_MAX_CELLS,
    ) -> None:
        if context_window is not None:
            context_window = _require_positive_int("context_window", context_window)
        if planner_timeout_s is not None:
            planner_timeout_s = _require_positive_finite(
                "planner_timeout_s", planner_timeout_s
            )

        resolved_strategy, _, _ = _resolve_strategy_and_counters(
            strategy,
            count_text=count_text,
            count_image_tokens=count_image_tokens,
        )

        self.protocol = protocol
        self.strategy = resolved_strategy
        self.context_window = context_window
        self.planner_timeout_s = planner_timeout_s
        self._max_turns_default = _require_positive_int(
            "max_turns_default", max_turns_default
        )

    def effective_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt actually sent to the model backend."""
        strategy_sys = (
            self.strategy.adapt_system_prompt(system_prompt)
            if self.strategy is not None
            else system_prompt
        )
        return self.protocol.adapt_system_prompt(strategy_sys)

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int | None = None,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
        budget_exhausted: Callable[[], bool] | None = None,
        scene_cache: SceneCache | None = None,
        tool_guard: ToolGuard | None = None,
    ) -> PlannerResult:
        """Run the unified planner loop synchronously."""
        eff_max_turns = self._max_turns_default if max_turns is None else max_turns
        eff_cancel = cancellation if cancellation is not None else PlannerCancellation()
        try:
            return run_planner_loop(
                self._run_loop(
                    system_prompt=system_prompt,
                    user_message=user_message,
                    toolkit=toolkit,
                    max_turns=eff_max_turns,
                    input_queue=input_queue,
                    dashboard_interaction=dashboard_interaction,
                    cancellation=eff_cancel,
                    budget_exhausted=budget_exhausted,
                    scene_cache=scene_cache,
                    tool_guard=tool_guard,
                ),
                cancellation=eff_cancel,
            )
        except asyncio.CancelledError:
            if cancellation is not None and cancellation.requested:
                if scene_cache is not None:
                    scene_cache.discard()
                return _cancelled_result()
            raise

    async def asolve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int | None = None,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
        budget_exhausted: Callable[[], bool] | None = None,
        scene_cache: SceneCache | None = None,
        tool_guard: ToolGuard | None = None,
    ) -> PlannerResult:
        """Run the unified planner loop asynchronously."""
        eff_max_turns = self._max_turns_default if max_turns is None else max_turns
        eff_cancel = cancellation if cancellation is not None else PlannerCancellation()
        coro = self._run_loop(
            system_prompt=system_prompt,
            user_message=user_message,
            toolkit=toolkit,
            max_turns=eff_max_turns,
            input_queue=input_queue,
            dashboard_interaction=dashboard_interaction,
            cancellation=eff_cancel,
            budget_exhausted=budget_exhausted,
            scene_cache=scene_cache,
            tool_guard=tool_guard,
        )
        try:
            with contextlib.closing(coro):
                return await eff_cancel._run(coro)
        except asyncio.CancelledError:
            if cancellation is not None and cancellation.requested:
                if scene_cache is not None:
                    scene_cache.discard()
                return _cancelled_result()
            raise

    def _new_state(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Any,
        max_turns: int,
        cancellation: PlannerCancellation,
        budget_exhausted: Callable[[], bool] | None,
        scene_cache: SceneCache | None,
    ) -> _EngineState:
        effective_sys = self.effective_system_prompt(system_prompt)
        history = self.protocol.new_history(
            system_prompt=effective_sys,
            task_prompt=user_message,
        )
        return _EngineState(
            started=time.monotonic(),
            stop_event=threading.Event(),
            cancellation=cancellation,
            history=history,
            toolkit=toolkit,
            max_turns=max_turns,
            wall_timeout_s=self.planner_timeout_s,
            budget_exhausted=budget_exhausted,
            scene_cache=scene_cache,
        )

    async def _run_loop(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Any,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
        cancellation: PlannerCancellation,
        budget_exhausted: Callable[[], bool] | None,
        scene_cache: SceneCache | None,
        tool_guard: ToolGuard | None,
    ) -> PlannerResult:
        """Single unified loop driving any ``TurnProtocol`` and context strategy."""
        state = self._new_state(
            system_prompt=system_prompt,
            user_message=user_message,
            toolkit=toolkit,
            max_turns=max_turns,
            cancellation=cancellation,
            budget_exhausted=budget_exhausted,
            scene_cache=scene_cache,
        )
        external_cancel = False

        def _trigger_cancel() -> None:
            state.stop_event.set()
            self.protocol.cancel()

        try:
            with cancellation.bind(_trigger_cancel):
                if state.stop_event.is_set() or cancellation.requested:
                    state.halt("cancelled", detail="cancelled", discard_scene=True)
                else:
                    state.history = await self.protocol.on_start(
                        state,
                        input_queue=input_queue,
                        dashboard_interaction=dashboard_interaction,
                        tool_guard=tool_guard,
                    )
                while not state.done:
                    if state.stop_event.is_set() or cancellation.requested:
                        state.halt("cancelled", detail="cancelled")
                        break
                    if state.budget_exhausted is not None and state.budget_exhausted():
                        state.halt("episode_timeout")
                        break
                    state.turn += 1
                    request = await self.protocol.before_turn(state)
                    if request is None or state.done:
                        state.turn -= 1
                        break

                    overflow_retried = False
                    outcome: TurnOutcome | None = None
                    while True:
                        outcome = await self.protocol.submit_turn(
                            state,
                            request,
                            overflow_retried=overflow_retried,
                        )
                        state.accumulate_usage(outcome)
                        if state.done:
                            break
                        if outcome.status in (
                            "context_length_exceeded",
                            "token_window_exceeded",
                        ):
                            if (
                                not overflow_retried
                                and state.history.strategy is not None
                                and state.history.strategy.persist_history
                            ):
                                try:
                                    forced_req, shrank = (
                                        self.protocol.rebuild_forced_request(state)
                                    )
                                except InputTokenBudgetExceeded as exc:
                                    state.halt("token_window_exceeded", detail=str(exc))
                                    break
                                except InvalidRequestError as exc:
                                    state.halt(
                                        "planner_error",
                                        detail=f"{type(exc).__name__}: {exc}",
                                    )
                                    break
                                if state.done:
                                    break
                                if shrank:
                                    request = forced_req
                                    overflow_retried = True
                                    continue
                            state.halt(
                                outcome.status,
                                detail=outcome.error or outcome.status,
                            )
                            break
                        break

                    if state.done or outcome is None:
                        break
                    await self.protocol.execute_turn(state, outcome)
        except asyncio.CancelledError:
            if not state.stop_event.is_set():
                external_cancel = True
                if state.scene_cache is not None:
                    state.scene_cache.discard()
            else:
                uncancel_current_task()
            if not state.done:
                state.halt("cancelled", detail="cancelled")
        finally:
            if await self.protocol.on_cleanup(
                state, dashboard_interaction=dashboard_interaction
            ):
                external_cancel = True

        if external_cancel:
            raise asyncio.CancelledError
        return self.protocol.finalize_result(state)


__all__ = [
    "ContextPlanner",
    "TurnOutcome",
    "TurnProtocol",
    "_close_backend",
    "_require_positive_finite",
    "_require_positive_int",
    "_resolve_strategy_and_counters",
    "external_cancel_requested",
    "uncancel_current_task",
]
