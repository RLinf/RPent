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

"""Context-strategy-driven planner driver for stateless code-policy backends."""

from __future__ import annotations

import asyncio
import contextlib
import math
import queue
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.planner.base import (
    Planner,
    PlannerCancellation,
    PlannerResult,
    _wait_for_cleanup,
    run_planner_loop,
)
from rpent.planner.context.history_first import HistoryFirstStrategy
from rpent.planner.context.strategy import (
    Capability,
    ContextStrategy,
    ExecutionLimits,
    Request,
    TokenBudget,
    TurnContext,
    validate_capability,
    validate_request,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_NAME,
    ContextCapabilityError,
    HistoryStore,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    ObservationSnapshot,
)
from rpent.planner.driver.gate import _ToolGate
from rpent.planner.driver.observation import collect_observation
from rpent.planner.driver.policy_tools import (
    StatelessCodePolicyTools,
    _drain_policy_tools_bounded,
    _execute_python_cell_safely,
    summarize_cell_tool_result,
)
from rpent.planner.driver.retry import (
    DEFAULT_TURN_RETRIES,
    DEFAULT_TURN_TIMEOUT_S,
    _RetryBudget,
    run_turn_with_retries,
    wait_with_stop,
)
from rpent.planner.stop import STOP_REASON_CATEGORIES
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.dashboard.interaction import DashboardInteractionPort

logger = get_logger("stateless.driver")
DEFAULT_MAX_NO_CODE_RETRIES = 3
DEFAULT_CODEX_TURN_TIMEOUT_S = 1800.0
_NO_CODE_RETRY_INSTRUCTION = (
    "Your previous response did not call the `python` tool. "
    "You MUST call `python(code=...)` with one complete Python cell. "
    "If the task is already finished or cannot be completed, call "
    "`robo.finish(status=..., summary=...)` inside a `python(code=...)` cell."
)

_ERROR_DETAIL_REASONS = frozenset(
    {
        "host_error",
        "planner_error",
        "execution_state_unknown",
        "model_returned_without_code",
    }
)
_NO_NEW_SESSION_REASONS = _ERROR_DETAIL_REASONS | {
    "cancelled",
    "retry_wall_budget_exhausted",
}
_CLEAR_ERROR_REASONS = frozenset(
    {
        "token_window_exceeded",
        "no_code_budget",
    }
)
_INCOMPLETE_DELIVERY_REASONS = frozenset(
    {
        "retry_wall_budget_exhausted",
        "host_error",
        "planner_error",
        "execution_state_unknown",
    }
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
    model_name: str
    capability: Capability

    def validate_policy_tools(self, policy_tools: Any) -> None:
        """Validate backend compatibility with the configured policy tools."""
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


def build_stop_info(
    *,
    reason: str,
    category: str | None = None,
    detail: str | None = None,
    execution_certain: bool = True,
    cleanup_complete: bool = True,
    allow_new_session: bool = False,
    process_interrupted: bool = False,
) -> dict[str, Any]:
    """Build a uniform ``stop_info`` dictionary shared by API and Codex stateless runs."""
    cat = STOP_REASON_CATEGORIES.get(reason, "error") if category is None else category
    interrupted = bool(process_interrupted)
    delivery = (
        not interrupted
        and cat != "error"
        and reason not in _INCOMPLETE_DELIVERY_REASONS
    )
    return {
        "reason": reason,
        "category": cat,
        "detail": detail,
        "execution_certain": False
        if reason == "execution_state_unknown"
        else bool(execution_certain),
        "result_delivery_complete": delivery,
        "cleanup_complete": bool(cleanup_complete),
        "allow_new_session": bool(allow_new_session),
        "process_interrupted": interrupted,
    }


def _start_input_queue_watcher(
    input_queue: queue.Queue[str | None],
    *,
    stop_event: threading.Event,
    on_cancel: Callable[[], None],
) -> tuple[threading.Event, threading.Thread]:
    """Watch stdin/TUI queue for EOF (``None``) or ``/interrupt`` emergency stop."""
    watcher_stop = threading.Event()

    def _watch() -> None:
        while not watcher_stop.is_set() and not stop_event.is_set():
            try:
                item = input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None or item.strip().lower() in {
                "/interrupt",
                "/stop",
                "/cancel",
            }:
                on_cancel()
                return
            logger.info(
                "Stateless mode ignores interactive follow-up input %r; "
                "use /interrupt or EOF to cancel.",
                item[:64],
            )

    thread = threading.Thread(
        target=_watch,
        name="stateless-input-watcher",
        daemon=True,
    )
    thread.start()
    return watcher_stop, thread


def _start_dashboard_interaction_watcher(
    dashboard_interaction: DashboardInteractionPort,
    *,
    stop_event: threading.Event,
    on_cancel: Callable[[], None],
    on_interrupt_claimed: Callable[[], None] | None = None,
) -> tuple[threading.Event, threading.Thread | None]:
    """Watch Dashboard interaction port for stop, replacement, or interrupt signals."""
    watcher_stop = threading.Event()

    def _should_cancel() -> bool:
        if getattr(dashboard_interaction, "task_replacement_requested", False):
            return True
        if getattr(dashboard_interaction, "task_finalization_cancelled", False):
            return True
        if getattr(dashboard_interaction, "planner_activity", None) == "ended":
            return True
        claim_interrupt = getattr(
            dashboard_interaction, "claim_interrupt_request", None
        )
        if callable(claim_interrupt) and claim_interrupt():
            if on_interrupt_claimed is not None:
                on_interrupt_claimed()
            return True
        return False

    def _watch() -> None:
        version = getattr(dashboard_interaction, "interaction_version", 0)
        while not watcher_stop.is_set() and not stop_event.is_set():
            if _should_cancel():
                on_cancel()
                return
            try:
                version = dashboard_interaction.wait_for_interaction_change(
                    version, timeout=0.1
                )
            except Exception:
                watcher_stop.wait(0.1)

    if _should_cancel():
        on_cancel()
        return watcher_stop, None

    thread = threading.Thread(
        target=_watch,
        name="stateless-dashboard-watcher",
        daemon=True,
    )
    thread.start()
    return watcher_stop, thread


def _stop_watcher(
    watcher_stop: threading.Event | None,
    watcher_thread: threading.Thread | None,
    *,
    join_timeout_s: float = 0.2,
) -> None:
    """Signal a watcher to stop and join its thread with a bounded timeout."""
    if watcher_stop is not None:
        watcher_stop.set()
    if watcher_thread is not None:
        watcher_thread.join(timeout=join_timeout_s)


@dataclass
class _SolveState:
    started: float
    stop_event: threading.Event
    budget: _RetryBudget
    gate: _ToolGate
    backend_capability: Capability
    effective_system_prompt: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    turns: int = 0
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
    side_effect_retries: int = 0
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


class ContextDriver(Planner):
    """Unified outer state machine driving any async ``Backend`` with a ``ContextStrategy``."""

    def __init__(
        self,
        backend: Backend,
        *,
        strategy: ContextStrategy | None = None,
        context_window: int | None = None,
        planner_timeout_s: float | None = None,
        turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
        max_turn_retries: int = DEFAULT_TURN_RETRIES,
        max_no_code_retries: int = DEFAULT_MAX_NO_CODE_RETRIES,
        no_images: bool = False,
        output_dir: str | Path | None = None,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        if context_window is not None and context_window < 1:
            raise ValueError("context_window must be positive")
        if planner_timeout_s is not None and (
            not math.isfinite(planner_timeout_s) or planner_timeout_s <= 0
        ):
            raise ValueError("planner_timeout_s must be finite and positive")
        self.backend = backend
        self.strategy = strategy if strategy is not None else HistoryFirstStrategy()
        self.context_window = (
            DEFAULT_MAX_INPUT_TOKENS if context_window is None else int(context_window)
        )
        self.planner_timeout_s = planner_timeout_s
        self.turn_timeout_s = float(turn_timeout_s)
        self.max_turn_retries = max(0, int(max_turn_retries))
        self.max_no_code_retries = max(0, int(max_no_code_retries))
        self.no_images = bool(no_images)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.dashboard_events: DashboardEventSink = (
            dashboard_events or NullDashboardEventSink()
        )

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int = DEFAULT_MAX_CELLS,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
    ) -> PlannerResult:
        if not isinstance(toolkit, StatelessCodePolicyTools):
            raise TypeError(
                f"ContextDriver requires a StatelessCodePolicyTools toolkit, got {type(toolkit).__name__}"
            )
        eff_cancel = cancellation if cancellation is not None else PlannerCancellation()
        return run_planner_loop(
            self._solve(
                prompt=user_message,
                policy_tools=toolkit,
                max_turns=max_turns,
                system_prompt=system_prompt,
                input_queue=input_queue,
                dashboard_interaction=dashboard_interaction,
                cancellation=eff_cancel,
            ),
            cancellation=eff_cancel,
        )

    @staticmethod
    def _halt(
        state: _SolveState,
        reason: str,
        *,
        detail: str | None = None,
        finish_result: Mapping[str, Any] | None = None,
        execution_certain: bool | None = None,
    ) -> None:
        """Single exit path updating stop state and safety flags."""
        if finish_result is not None:
            state.finish_result = dict(finish_result)
            custom = state.finish_result.get("stop_reason")
            eff_reason = (
                custom
                if reason == "finish" and isinstance(custom, str) and custom
                else reason
            )
            state.stop_reason = eff_reason
            state.stop_detail = str(state.finish_result.get("summary") or "") or None
        else:
            state.stop_reason = reason
            state.stop_detail = detail
            if reason == "cancelled":
                state.process_interrupted = True
            if reason == "execution_state_unknown":
                state.execution_certain = False
            if reason in _ERROR_DETAIL_REASONS:
                state.error_msg = detail
            elif reason in _CLEAR_ERROR_REASONS:
                state.error_msg = None
            if reason in _NO_NEW_SESSION_REASONS:
                state.allow_new_session = False

        if execution_certain is not None:
            state.execution_certain = execution_certain

        state.done = True

    def _emit_usage(self, state: _SolveState) -> None:
        self.dashboard_events.emit(
            UsageEvent(
                inp=state.input_tokens,
                out=state.output_tokens,
                tool_calls=state.history.cell_count,
            )
        )

    def _prepare_solve(
        self, *, policy_tools: CodePolicyTools, system_prompt: str
    ) -> _SolveState:
        self.backend.validate_policy_tools(policy_tools)
        backend_cap = getattr(self.backend, "capability", Capability.PROMPT_ONLY)
        validate_capability(self.strategy, backend_cap)
        effective_sys = self.backend.adapt_system_prompt(system_prompt)
        self.backend.attach_capture(
            getattr(policy_tools, "state", None), f"stateless-{uuid.uuid4().hex[:12]}"
        )
        stop_event = threading.Event()
        return _SolveState(
            started=time.monotonic(),
            stop_event=stop_event,
            budget=_RetryBudget(
                wall_timeout_s=self.planner_timeout_s,
                turn_timeout_s=self.turn_timeout_s,
                max_retries=self.max_turn_retries,
                stop_event=stop_event,
            ),
            gate=_ToolGate(policy_tools, strategy=self.strategy),
            backend_capability=backend_cap,
            effective_system_prompt=effective_sys,
        )

    async def _collect_observation(
        self, state: _SolveState, policy_tools: CodePolicyTools
    ) -> ObservationSnapshot | None:
        remaining = state.budget.remaining_wall_s()
        if remaining is not None and remaining <= 0:
            self._halt(
                state,
                "wall_budget_exhausted",
                detail="wall timeout exhausted before observation",
            )
            return None
        try:
            coro = asyncio.to_thread(
                collect_observation, policy_tools, no_images=self.no_images
            )
            snapshot: ObservationSnapshot = await (
                asyncio.wait_for(coro, timeout=remaining)
                if remaining is not None
                else coro
            )
        except (asyncio.TimeoutError, TimeoutError):
            self._halt(
                state,
                "wall_budget_exhausted",
                detail="wall timeout exhausted during observation",
            )
            return None

        if snapshot.cancelled or state.stop_event.is_set():
            self._halt(
                state,
                "cancelled",
                detail="cancelled during observation",
                execution_certain=False if snapshot.execution_uncertain else None,
            )
            return None
        if snapshot.native_finish is not None:
            default_stop = (
                "native_task_success"
                if snapshot.native_finish.get("status") == "success"
                else "finish"
            )
            self._halt(
                state,
                snapshot.native_stop_reason or default_stop,
                finish_result=snapshot.native_finish,
            )
            return None
        if snapshot.is_error:
            reason = (
                "execution_state_unknown"
                if snapshot.execution_uncertain
                else "host_error"
            )
            self._halt(state, reason, detail=snapshot.error or "observation failed")
            return None
        return snapshot

    async def _run_submission_turn(
        self,
        state: _SolveState,
        policy_tools: CodePolicyTools,
        prompt: str,
        snapshot: ObservationSnapshot,
        max_turns: int,
    ) -> BackendTurnResult | None:
        limits = policy_tools.execution_limits
        ctx = TurnContext(
            turn=state.turn,
            task_prompt=prompt,
            system_prompt=state.effective_system_prompt,
            events=state.history,
            observation=snapshot,
            namespace_epoch=policy_tools.namespace_epoch,
            namespace_vars=policy_tools.namespace_vars,
            limits=ExecutionLimits(
                max_turns=max_turns,
                code_timeout_s=float(limits["timeout_s"]),
                code_max_calls=int(limits["max_act_calls"]),
                wall_timeout_s=self.planner_timeout_s,
            ),
            budget=TokenBudget(window=self.context_window),
            extra_instruction=state.extra_instruction,
            output_dir=self.output_dir,
        )
        try:
            request = self.strategy.build_request(ctx)
            validate_request(request, max_input_tokens=self.context_window)
        except InputTokenBudgetExceeded as exc:
            self._halt(state, "token_window_exceeded", detail=str(exc))
            return None
        except (ContextCapabilityError, InvalidRequestError) as exc:
            self._halt(state, "planner_error", detail=f"{type(exc).__name__}: {exc}")
            return None

        next_cell_index = state.history.cell_count + 1

        async def _call_backend(attempt_timeout_s: float | None) -> BackendTurnResult:
            state.gate.begin_turn(
                turn=state.turn, next_cell_index=next_cell_index, ctx=ctx
            )
            res = await self.backend.submit_turn(
                request=request, tools=state.gate, timeout_s=attempt_timeout_s
            )
            state.accumulate_usage(res)
            self._emit_usage(state)
            return res

        def _record_operator_calls() -> None:
            for op_call in state.gate.operator_tool_calls:
                state.history.append_operator_tool_call(op_call)

        def _can_retry_in_place() -> bool:
            return (
                not state.gate.operator_tool_started
                and not state.gate.operator_tool_calls
                and policy_tools.finish_result is None
                and not policy_tools.execution_uncertain
                and state.gate.accepted_code is None
            )

        try:
            (
                turn_result,
                stop_reason,
                stop_detail,
                retries_used,
                cap_retries,
            ) = await run_turn_with_retries(
                _call_backend,
                budget=state.budget,
                turn=state.turn,
                has_executed_cells=state.history.cell_count > 0,
                can_retry=_can_retry_in_place,
            )
        except InputTokenBudgetExceeded as exc:
            if exc.partial_result is not None:
                state.accumulate_usage(exc.partial_result)
                self._emit_usage(state)
            _record_operator_calls()
            self._halt(state, "token_window_exceeded", detail=str(exc))
            return None
        except asyncio.CancelledError:
            _record_operator_calls()
            self._halt(state, "cancelled", detail="cancelled")
            return None
        except Exception as exc:
            _record_operator_calls()
            self._halt(state, "planner_error", detail=f"{type(exc).__name__}: {exc}")
            return None

        state.retries_used += retries_used
        state.capacity_fast_retries += cap_retries
        if stop_reason is not None:
            _record_operator_calls()
            self._halt(state, stop_reason, detail=stop_detail)
            return None
        assert turn_result is not None
        _record_operator_calls()
        if state.stop_event.is_set() and turn_result.status == "error":
            self._halt(state, "cancelled", detail="cancelled")
            return None

        if turn_result.assistant_text:
            self.dashboard_events.emit(
                TranscriptEvent({"type": "text", "text": turn_result.assistant_text})
            )
        if turn_result.metadata.get("cleanup_incomplete"):
            state.cleanup_complete = False

        if turn_result.status == "cancelled":
            self._halt(state, "cancelled", detail=turn_result.error or "cancelled")
            return None
        if turn_result.status == "token_window_exceeded":
            self._halt(
                state,
                "token_window_exceeded",
                detail=turn_result.error or "token_window_exceeded",
            )
            return None
        if policy_tools.finish_result is not None:
            self._halt(state, "finish", finish_result=policy_tools.finish_result)
            return None
        if policy_tools.execution_uncertain:
            self._halt(
                state,
                "execution_state_unknown",
                detail="robot execution state became uncertain during operator tool",
            )
            return None
        if (
            turn_result.status == "error"
            and turn_result.retryable
            and state.gate.operator_tool_calls
            and state.gate.accepted_code is None
        ):
            limit = (
                state.budget.effective_max_capacity_retries()
                if turn_result.is_capacity
                else self.max_turn_retries
            )
            if limit is None or state.side_effect_retries < limit:
                backoff_s = state.budget.compute_backoff_s(state.side_effect_retries)
                wall_retry_detail = state.budget.check_retry_wall_budget(
                    backoff_s, turn=state.turn
                )
                if wall_retry_detail is not None:
                    self._halt(
                        state, "retry_wall_budget_exhausted", detail=wall_retry_detail
                    )
                    return None
                state.side_effect_retries += 1
                state.retries_used += 1
                if turn_result.is_capacity:
                    state.capacity_fast_retries += 1
                if await wait_with_stop(backoff_s, state.stop_event):
                    self._halt(state, "cancelled", detail="cancelled")
                    return None
                return None
        if turn_result.status == "no_code":
            return self._handle_no_code(state, turn_result)
        effective_code = _effective_code(state, turn_result)
        if (
            turn_result.status == "completed"
            and not effective_code
            and state.gate.end_turn_requested
        ):
            return self._handle_end_turn(state, turn_result)
        if turn_result.status != "completed" or not effective_code:
            reason = (
                "model_returned_without_code"
                if turn_result.status == "invalid_submission"
                else "planner_error"
            )
            self._halt(
                state,
                reason,
                detail=turn_result.error
                or f"backend returned status={turn_result.status!r}",
            )
            return None
        state.side_effect_retries = 0
        return turn_result

    def _record_assistant_note(
        self, state: _SolveState, turn_result: BackendTurnResult
    ) -> None:
        if turn_result.assistant_text:
            state.history.append_note(state.turn, turn_result.assistant_text)
            state.messages.append(
                {
                    "role": "assistant",
                    "turn": state.turn,
                    "text": turn_result.assistant_text,
                }
            )

    def _handle_end_turn(
        self, state: _SolveState, turn_result: BackendTurnResult
    ) -> None:
        state.side_effect_retries = 0
        self._record_assistant_note(state, turn_result)
        if state.gate.operator_tool_calls:
            state.extra_instruction = None
            state.no_code_retries = 0
            return None
        state.no_code_retries += 1
        if state.no_code_retries > self.max_no_code_retries:
            self._halt(
                state,
                "no_code_budget",
                detail=f"model produced no python cell after {self.max_no_code_retries} retries",
            )
            return None
        return None

    def _handle_no_code(
        self, state: _SolveState, turn_result: BackendTurnResult
    ) -> None:
        state.side_effect_retries = 0
        self._record_assistant_note(state, turn_result)
        state.no_code_retries += 1
        if state.no_code_retries > self.max_no_code_retries:
            self._halt(
                state,
                "no_code_budget",
                detail=f"model produced no python cell after {self.max_no_code_retries} retries",
            )
            return None
        state.extra_instruction = _NO_CODE_RETRY_INSTRUCTION
        return None

    async def _execute_accepted_cell(
        self,
        state: _SolveState,
        policy_tools: CodePolicyTools,
        turn_result: BackendTurnResult,
    ) -> None:
        code = _effective_code(state, turn_result)
        assert code is not None
        state.no_code_retries = 0
        state.extra_instruction = None
        self.dashboard_events.emit(
            TranscriptEvent(
                {"type": "tool_call", "tool": PYTHON_TOOL_NAME, "args": {"code": code}}
            )
        )

        policy_tools.begin_turn(state.turn)
        tool_result: Any = None
        cell_error: str | None = None
        try:
            tool_result = await _execute_python_cell_safely(
                policy_tools,
                code,
                tool_capture=state.gate.accepted_tool_capture,
            )
        except asyncio.CancelledError:
            self._halt(
                state,
                "cancelled",
                detail="cancelled during cell execution",
                execution_certain=False
                if (policy_tools.execution_uncertain or policy_tools.worker_unreaped)
                else None,
            )
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
            return
        except Exception as exc:
            logger.warning("Python cell execution raised: %s", exc)
            cell_error = f"{type(exc).__name__}: {exc}"

        record = getattr(policy_tools, "last_cell_record", None)
        if record is not None:
            if turn_result.assistant_text and not record.assistant_note:
                record.assistant_note = turn_result.assistant_text
            state.history.append_cell(record)
            state.messages.append(
                {
                    "role": "cell",
                    "turn": state.turn,
                    "cell_id": f"cell_{record.cell_id:06d}",
                    "code": record.code,
                    "stop_reason": record.stop_reason,
                    "error": record.error,
                    "finished": record.finished,
                }
            )

        tool_error_code: str | None = None
        tool_error_detail: str | None = None
        if (
            record is None
            and cell_error is None
            and isinstance(tool_result, ToolResult)
            and (
                tool_result.is_error
                or (
                    isinstance(tool_result.data, dict)
                    and ("error" in tool_result.data or "code" in tool_result.data)
                )
            )
        ):
            data = tool_result.data if isinstance(tool_result.data, dict) else {}
            raw_error = data.get("error")
            raw_code = data.get("code")
            if raw_code is None and isinstance(raw_error, dict):
                raw_code = raw_error.get("code")
            tool_error_code = str(raw_code) if raw_code is not None else None
            tool_error_detail = str(
                raw_error
                if raw_error is not None
                else f"python tool returned error (code={tool_error_code!r})"
            )
            if tool_error_code not in {"tool_limit", "tool_cancelled"}:
                cell_error = tool_error_detail

        self.dashboard_events.emit(
            TranscriptEvent(
                {
                    "type": "tool_result",
                    "tool": PYTHON_TOOL_NAME,
                    "result": summarize_cell_tool_result(
                        record, fallback_error=cell_error or tool_error_detail
                    ),
                }
            )
        )
        self._emit_usage(state)

        if tool_error_code == "tool_limit":
            self._halt(state, "tool_limit", detail=tool_error_detail)
            return
        if tool_error_code == "tool_cancelled":
            self._halt(
                state,
                "cancelled",
                detail=tool_error_detail or "cancelled during cell execution",
                execution_certain=False if policy_tools.execution_uncertain else None,
            )
            return
        if cell_error is not None:
            reason = (
                "execution_state_unknown"
                if policy_tools.execution_uncertain
                else "planner_error"
            )
            self._halt(state, reason, detail=cell_error)
            return

        if policy_tools.finish_result is not None:
            self._halt(state, "finish", finish_result=policy_tools.finish_result)
        elif policy_tools.execution_uncertain:
            detail = (
                record.error if record is not None and record.error else None
            ) or "robot execution state became uncertain"
            self._halt(state, "execution_state_unknown", detail=detail)

    def _finalize_result(
        self, state: _SolveState, policy_tools: CodePolicyTools
    ) -> PlannerResult:
        if policy_tools.execution_uncertain or policy_tools.worker_unreaped:
            state.execution_certain = False
        if not state.cleanup_complete:
            state.allow_new_session = False

        default_cat = (
            "finish"
            if state.finish_result is not None and state.error_msg is None
            else "error"
        )
        stop_info = build_stop_info(
            reason=state.stop_reason,
            category=STOP_REASON_CATEGORIES.get(state.stop_reason, default_cat),
            detail=state.stop_detail,
            execution_certain=state.execution_certain,
            cleanup_complete=state.cleanup_complete,
            allow_new_session=state.allow_new_session,
            process_interrupted=state.process_interrupted,
        )
        stats: dict[str, Any] = {
            "backend": self.backend.transport_name,
            "model": self.backend.model_name,
            "turns": state.turns,
            "turns_used": state.history.cell_count,
            "cells_executed": state.history.cell_count,
            "tool_calls": state.history.cell_count,
            "act_calls": state.history.total_act_calls,
            "requests": state.requests,
            "input_tokens": state.input_tokens,
            "total_input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "output_tokens": state.output_tokens,
            "total_output_tokens": state.output_tokens,
            "reasoning_output_tokens": state.reasoning_output_tokens,
            "usage_observed": state.usage_observed,
            "retries_used": state.retries_used,
            "capacity_fast_retries": state.capacity_fast_retries,
            "elapsed_s": round(time.monotonic() - state.started, 4),
            "namespace_epoch": policy_tools.namespace_epoch,
        }
        return PlannerResult(
            finish_result=state.finish_result,
            messages=state.messages,
            stats=stats,
            error=state.error_msg,
            stop_reason=state.stop_reason,
            stop_info=stop_info,
        )

    async def _cleanup_solve(
        self,
        state: _SolveState,
        policy_tools: CodePolicyTools,
        dashboard_interaction: DashboardInteractionPort | None,
    ) -> None:
        # 1. Finish any unexecuted tool capture before draining/closing.
        capture = state.gate.accepted_tool_capture
        if capture is not None and not capture.finished:
            with contextlib.suppress(Exception):
                capture.finish("cancelled")

        # 2. Always drain active python cell BEFORE closing backend/MCP.
        if policy_tools.worker_unreaped:
            state.cleanup_complete = False
        else:
            drained = await _drain_policy_tools_bounded(policy_tools, 5.0)
            if not drained:
                state.cleanup_complete = False
                policy_tools.mark_worker_unreaped()

        with contextlib.suppress(Exception):
            policy_tools.set_tool_budget(None)

        # 3. Close backend (SDK / HttpMcpServer / temp dirs).
        cleanup_error: str | None = None
        close_task = asyncio.create_task(self.backend.aclose())
        try:
            await _wait_for_cleanup(close_task)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            logger.warning("Stateless backend aclose() failed: %s", exc)
            state.cleanup_complete = False
            cleanup_error = f"{type(exc).__name__}: {exc}"

        if dashboard_interaction is not None:
            completion_err = (
                None
                if state.cleanup_complete
                else (cleanup_error or state.error_msg or "cleanup incomplete")
            )
            if state.interrupt_claimed:
                complete_interrupt = getattr(
                    dashboard_interaction, "complete_interrupt", None
                )
                if callable(complete_interrupt):
                    with contextlib.suppress(Exception):
                        complete_interrupt(error=completion_err)
            with contextlib.suppress(Exception):
                if getattr(dashboard_interaction, "task_replacement_requested", False):
                    dashboard_interaction.complete_task_replacement(
                        error=completion_err
                    )
                else:
                    dashboard_interaction.seal_interaction()

    async def _solve(
        self,
        *,
        prompt: str,
        policy_tools: CodePolicyTools,
        max_turns: int,
        system_prompt: str,
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
        cancellation: PlannerCancellation,
    ) -> PlannerResult:
        state = self._prepare_solve(
            policy_tools=policy_tools, system_prompt=system_prompt
        )

        def _cancel_active_cell_async() -> None:
            with contextlib.suppress(BaseException):
                policy_tools.cancel_active_and_wait(5.0)

        def _trigger_cancel() -> None:
            state.stop_event.set()
            self.backend.cancel()

        def _trigger_cancel_all() -> None:
            _trigger_cancel()
            cancellation.cancel()
            threading.Thread(
                target=_cancel_active_cell_async,
                name="stateless-cancel-cell",
                daemon=True,
            ).start()

        def _on_interrupt_claimed() -> None:
            state.interrupt_claimed = True

        q_stop = q_thread = d_stop = d_thread = None
        if input_queue is not None:
            q_stop, q_thread = _start_input_queue_watcher(
                input_queue, stop_event=state.stop_event, on_cancel=_trigger_cancel_all
            )
        if dashboard_interaction is not None:
            if getattr(dashboard_interaction, "planner_activity", None) != "ended":
                with contextlib.suppress(Exception):
                    dashboard_interaction.set_planner_activity(
                        "busy", accepting_input=False
                    )
            d_stop, d_thread = _start_dashboard_interaction_watcher(
                dashboard_interaction,
                stop_event=state.stop_event,
                on_cancel=_trigger_cancel_all,
                on_interrupt_claimed=_on_interrupt_claimed,
            )

        cancel_cm = cancellation.bind(_trigger_cancel)
        try:
            cancel_cm.__enter__()
            policy_tools.set_tool_budget(max_turns)
            while not state.done:
                if state.stop_event.is_set():
                    self._halt(state, "cancelled", detail="cancelled")
                    break
                if state.history.cell_count >= max_turns:
                    self._halt(
                        state,
                        "tool_limit",
                        detail=f"reached max_turns={max_turns} Python cells",
                    )
                    break
                max_total_turns = max(max_turns * 4, max_turns + 20)
                if state.turn >= max_total_turns:
                    self._halt(
                        state,
                        "tool_limit",
                        detail=f"reached max total planner turns ({max_total_turns})",
                    )
                    break

                state.turn += 1
                state.turns = state.turn

                _, wall_detail = state.budget.compute_attempt_timeout_s(
                    turn=state.turn, attempt_index=1
                )
                if wall_detail is not None:
                    self._halt(state, "wall_budget_exhausted", detail=wall_detail)
                    break

                if (
                    not state.stop_event.is_set()
                    and not cancellation.requested
                    and hasattr(policy_tools, "resume_calls")
                ):
                    remaining = state.budget.remaining_wall_s()
                    if remaining is not None and remaining <= 0:
                        self._halt(
                            state,
                            "wall_budget_exhausted",
                            detail="wall timeout exhausted before resuming calls",
                        )
                        break
                    res = await asyncio.to_thread(
                        policy_tools.resume_calls,
                        5.0 if remaining is None else min(5.0, remaining),
                    )
                    if res is False:
                        state.cleanup_complete = False
                        self._halt(
                            state,
                            "wall_budget_exhausted",
                            detail="timed out waiting to resume toolkit calls",
                        )
                        break

                snapshot = await self._collect_observation(state, policy_tools)
                if snapshot is None:
                    break
                turn_result = await self._run_submission_turn(
                    state, policy_tools, prompt, snapshot, max_turns
                )
                if turn_result is None:
                    if state.done:
                        break
                    continue
                await self._execute_accepted_cell(state, policy_tools, turn_result)
        except asyncio.CancelledError:
            self._halt(state, "cancelled", detail="cancelled")
        finally:
            cancel_cm.__exit__(None, None, None)
            _stop_watcher(q_stop, q_thread)
            _stop_watcher(d_stop, d_thread)
            await self._cleanup_solve(state, policy_tools, dashboard_interaction)

        return self._finalize_result(state, policy_tools)
