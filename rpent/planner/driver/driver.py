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
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.base import (
    Planner,
    PlannerCancellation,
    PlannerResult,
    _wait_for_cleanup,
    run_planner_loop,
)
from rpent.planner.context.history_first import HistoryFirstStrategy
from rpent.planner.context.strategy import (
    ContextStrategy,
    ExecutionLimits,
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
    InputTokenBudgetExceeded,
    InvalidRequestError,
    ObservationSnapshot,
)
from rpent.planner.driver._types import (
    Backend as Backend,
)
from rpent.planner.driver._types import (
    BackendTurnResult as BackendTurnResult,
)
from rpent.planner.driver._types import (
    _effective_code,
    _no_code_retry_instruction,
    _NullEventSink,
    _SolveState,
    uncancel_current_task,
)
from rpent.planner.driver._watchers import (
    _start_dashboard_interaction_watcher,
    _start_input_queue_watcher,
    _stop_watcher,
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
    maybe_retry_after_side_effect,
    run_turn_with_retries,
)
from rpent.planner.stop import (
    _CLEAR_ERROR_REASONS,
    _ERROR_DETAIL_REASONS,
    _NO_NEW_SESSION_REASONS,
    STOP_REASON_CATEGORIES,
    build_stop_info,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.dashboard.events import DashboardEventSink
    from rpent.dashboard.interaction import DashboardInteractionPort

logger = get_logger("stateless.driver")
DEFAULT_MAX_NO_CODE_RETRIES = 3


@dataclass(frozen=True, slots=True)
class _TranscriptEventFallback:
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _UsageEventFallback:
    inp: int
    out: int
    tool_calls: int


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
        if context_window is not None and (
            isinstance(context_window, bool) or context_window < 1
        ):
            raise ValueError("context_window must be positive")
        if planner_timeout_s is not None and (
            isinstance(planner_timeout_s, bool)
            or not math.isfinite(planner_timeout_s)
            or planner_timeout_s <= 0
        ):
            raise ValueError("planner_timeout_s must be finite and positive")
        if (
            isinstance(turn_timeout_s, bool)
            or not math.isfinite(turn_timeout_s)
            or turn_timeout_s <= 0
        ):
            raise ValueError("turn_timeout_s must be finite and positive")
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
        self.dashboard_events: DashboardEventSink | _NullEventSink = (
            dashboard_events if dashboard_events is not None else _NullEventSink()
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
        if isinstance(self.dashboard_events, _NullEventSink):
            return
        events_mod = sys.modules.get("rpent.dashboard.events")
        usage_cls = getattr(events_mod, "UsageEvent", _UsageEventFallback)
        self.dashboard_events.emit(
            usage_cls(
                inp=state.input_tokens,
                out=state.output_tokens,
                tool_calls=state.history.cell_count,
            )
        )

    def _emit_transcript(self, payload: dict[str, Any]) -> None:
        if isinstance(self.dashboard_events, _NullEventSink):
            return
        events_mod = sys.modules.get("rpent.dashboard.events")
        transcript_cls = getattr(
            events_mod, "TranscriptEvent", _TranscriptEventFallback
        )
        self.dashboard_events.emit(transcript_cls(payload))

    def effective_system_prompt(self, system_prompt: str, toolkit: Toolkit) -> str:
        """Return the system prompt actually sent to the model backend."""
        adapt_fn = getattr(self.strategy, "adapt_system_prompt", None)
        strategy_sys = adapt_fn(system_prompt) if callable(adapt_fn) else system_prompt
        has_operator_tools = (
            bool(toolkit.operator_tool_names())
            if isinstance(toolkit, CodePolicyTools)
            else False
        )
        effective_operator_tools = has_operator_tools and bool(
            self.backend.supports_operator_tools
        )
        return self.backend.adapt_system_prompt(
            strategy_sys,
            has_operator_tools=effective_operator_tools,
        )

    def _prepare_solve(
        self, *, policy_tools: CodePolicyTools, system_prompt: str
    ) -> _SolveState:
        self.backend.validate_policy_tools(policy_tools)
        backend_cap = self.backend.capability
        validate_capability(self.strategy, backend_cap)
        effective_sys = self.effective_system_prompt(system_prompt, policy_tools)
        self.backend.attach_capture(
            policy_tools.optional_state, f"stateless-{uuid.uuid4().hex[:12]}"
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
            self._halt(
                state,
                snapshot.native_stop_reason or "finish",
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
        active_window = self.context_window
        overflow_attempts = 0
        max_overflow_attempts = 3

        def _try_tighten_window(estimated_tokens: int | None) -> bool:
            nonlocal active_window, overflow_attempts
            if overflow_attempts >= max_overflow_attempts:
                return False
            overflow_fn = getattr(self.strategy, "next_overflow_window", None)
            next_win = (
                overflow_fn(active_window, estimated_tokens=estimated_tokens)
                if callable(overflow_fn)
                else None
            )
            if (
                isinstance(next_win, int)
                and not isinstance(next_win, bool)
                and 0 < next_win < active_window
            ):
                active_window = next_win
                overflow_attempts += 1
                logger.warning(
                    "Retrying turn %d with tightened context window %d (attempt %d/%d)",
                    state.turn,
                    active_window,
                    overflow_attempts,
                    max_overflow_attempts,
                )
                return True
            return False

        def _record_operator_calls() -> None:
            for op_call in state.gate.operator_tool_calls:
                state.history.append_operator_tool_call(op_call)

        def _no_operator_side_effects() -> bool:
            return (
                not state.gate.operator_tool_started
                and not state.gate.operator_tool_calls
                and policy_tools.finish_result is None
                and not policy_tools.execution_uncertain
                and not policy_tools.worker_unreaped
                and state.gate.accepted_code is None
            )

        while True:
            if state.stop_event.is_set():
                if policy_tools.worker_unreaped:
                    state.cleanup_complete = False
                self._halt(state, "cancelled", detail="cancelled")
                return None
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
                self._halt(
                    state,
                    "execution_state_unknown",
                    detail="cell worker did not exit cleanly",
                )
                return None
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
                budget=TokenBudget(window=active_window),
                extra_instruction=state.extra_instruction,
                output_dir=self.output_dir,
            )
            try:
                request = self.strategy.build_request(ctx)
                validate_request(request, max_input_tokens=active_window)
            except InputTokenBudgetExceeded as exc:
                if _try_tighten_window(exc.estimated_tokens):
                    continue
                self._halt(state, "token_window_exceeded", detail=str(exc))
                return None
            except (ContextCapabilityError, InvalidRequestError) as exc:
                self._halt(
                    state, "planner_error", detail=f"{type(exc).__name__}: {exc}"
                )
                return None

            next_cell_index = state.history.cell_count + 1

            async def _call_backend(
                attempt_timeout_s: float | None,
            ) -> BackendTurnResult:
                state.gate.begin_turn(
                    turn=state.turn, next_cell_index=next_cell_index, ctx=ctx
                )
                res = await self.backend.submit_turn(
                    request=request, tools=state.gate, timeout_s=attempt_timeout_s
                )
                if res.metadata.get("cleanup_incomplete"):
                    state.cleanup_complete = False
                state.accumulate_usage(res)
                self._emit_usage(state)
                return res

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
                    can_retry=_no_operator_side_effects,
                )
            except InputTokenBudgetExceeded as exc:
                if exc.partial_result is not None:
                    if exc.partial_result.metadata.get("cleanup_incomplete"):
                        state.cleanup_complete = False
                    state.accumulate_usage(exc.partial_result)
                    self._emit_usage(state)
                if _no_operator_side_effects() and _try_tighten_window(
                    exc.estimated_tokens
                ):
                    continue
                _record_operator_calls()
                self._halt(state, "token_window_exceeded", detail=str(exc))
                return None
            except asyncio.CancelledError:
                uncancel_current_task()
                _record_operator_calls()
                if policy_tools.worker_unreaped:
                    state.cleanup_complete = False
                self._halt(state, "cancelled", detail="cancelled")
                return None
            except Exception as exc:
                _record_operator_calls()
                self._halt(
                    state, "planner_error", detail=f"{type(exc).__name__}: {exc}"
                )
                return None

            state.retries_used += retries_used
            state.capacity_fast_retries += cap_retries
            if stop_reason is not None:
                _record_operator_calls()
                if policy_tools.worker_unreaped:
                    state.cleanup_complete = False
                if policy_tools.finish_result is not None:
                    self._halt(
                        state, "finish", finish_result=policy_tools.finish_result
                    )
                elif policy_tools.execution_uncertain or policy_tools.worker_unreaped:
                    self._halt(
                        state,
                        "execution_state_unknown",
                        detail="robot execution state became uncertain during operator tool",
                    )
                else:
                    self._halt(state, stop_reason, detail=stop_detail)
                return None
            assert turn_result is not None

            if (
                turn_result.status == "token_window_exceeded"
                and _no_operator_side_effects()
            ):
                raw_est = turn_result.metadata.get("estimated_tokens")
                est_tokens = (
                    raw_est
                    if isinstance(raw_est, int) and not isinstance(raw_est, bool)
                    else None
                )
                if _try_tighten_window(est_tokens):
                    continue

            _record_operator_calls()
            break

        if turn_result.assistant_text:
            self._emit_transcript({"type": "text", "text": turn_result.assistant_text})
        if turn_result.metadata.get("cleanup_incomplete"):
            state.cleanup_complete = False
        if policy_tools.worker_unreaped:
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
        if policy_tools.execution_uncertain or policy_tools.worker_unreaped:
            self._halt(
                state,
                "execution_state_unknown",
                detail="robot execution state became uncertain during operator tool",
            )
            return None
        if state.stop_event.is_set():
            self._halt(state, "cancelled", detail="cancelled")
            return None
        if (
            turn_result.status == "error"
            and turn_result.retryable
            and state.gate.operator_tool_calls
            and state.gate.accepted_code is None
        ):
            (
                should_retry,
                se_reason,
                se_detail,
                next_turn_r,
                next_cap_r,
            ) = await maybe_retry_after_side_effect(
                turn_result,
                budget=state.budget,
                turn=state.turn,
                turn_retries=state.side_effect_turn_retries,
                cap_retries=state.side_effect_cap_retries,
            )
            if next_turn_r > state.side_effect_turn_retries:
                state.retries_used += 1
            if next_cap_r > state.side_effect_cap_retries:
                state.retries_used += 1
                state.capacity_fast_retries += 1
            state.side_effect_turn_retries = next_turn_r
            state.side_effect_cap_retries = next_cap_r
            if se_reason is not None:
                self._halt(state, se_reason, detail=se_detail)
                return None
            if should_retry:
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
        state.side_effect_turn_retries = 0
        state.side_effect_cap_retries = 0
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
        state.side_effect_turn_retries = 0
        state.side_effect_cap_retries = 0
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
        state.side_effect_turn_retries = 0
        state.side_effect_cap_retries = 0
        self._record_assistant_note(state, turn_result)
        state.no_code_retries += 1
        if state.no_code_retries > self.max_no_code_retries:
            self._halt(
                state,
                "no_code_budget",
                detail=f"model produced no python cell after {self.max_no_code_retries} retries",
            )
            return None
        state.extra_instruction = _no_code_retry_instruction(
            self.backend.submission_tool_name
        )
        return None

    async def _execute_accepted_cell(
        self,
        state: _SolveState,
        policy_tools: CodePolicyTools,
        turn_result: BackendTurnResult,
    ) -> None:
        remaining = state.budget.remaining_wall_s()
        if remaining is not None and remaining <= 0:
            self._halt(
                state,
                "wall_budget_exhausted",
                detail="wall timeout exhausted before cell execution",
            )
            return
        code = _effective_code(state, turn_result)
        assert code is not None
        state.no_code_retries = 0
        state.extra_instruction = None
        self._emit_transcript(
            {"type": "tool_call", "tool": PYTHON_TOOL_NAME, "args": {"code": code}}
        )

        policy_tools.begin_turn(state.turn)
        tool_result: Any = None
        cell_error: str | None = None
        halt_reason: str | None = None
        halt_detail: str | None = None
        halt_exec_certain: bool | None = None
        try:
            coro = _execute_python_cell_safely(
                policy_tools,
                code,
                tool_capture=state.gate.accepted_tool_capture,
            )
            tool_result = await (
                asyncio.wait_for(coro, timeout=remaining)
                if remaining is not None
                else coro
            )
        except (TimeoutError, asyncio.TimeoutError):
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
            halt_reason = "wall_budget_exhausted"
            halt_detail = "wall timeout exhausted during cell execution"
            halt_exec_certain = (
                False
                if (policy_tools.execution_uncertain or policy_tools.worker_unreaped)
                else None
            )
        except asyncio.CancelledError:
            uncancel_current_task()
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
            halt_reason = "cancelled"
            halt_detail = "cancelled during cell execution"
            halt_exec_certain = (
                False
                if (policy_tools.execution_uncertain or policy_tools.worker_unreaped)
                else None
            )
        except Exception as exc:
            logger.warning("Python cell execution raised: %s", exc)
            cell_error = f"{type(exc).__name__}: {exc}"

        record = self._record_cell_if_new(
            state, policy_tools, assistant_text=turn_result.assistant_text
        )
        if record is not None and record.stop_reason == "error" and cell_error is None:
            cell_error = record.error or "cell execution error"

        tool_error_code: str | None = None
        tool_error_detail: str | None = None
        if (
            halt_reason is None
            and record is None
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
            if tool_error_code not in {
                "tool_limit",
                "tool_cancelled",
                "already_finished",
            }:
                cell_error = tool_error_detail

        self._emit_transcript(
            {
                "type": "tool_result",
                "tool": PYTHON_TOOL_NAME,
                "result": summarize_cell_tool_result(
                    record,
                    fallback_error=halt_detail or cell_error or tool_error_detail,
                ),
            }
        )
        self._emit_usage(state)

        if halt_reason is not None:
            if policy_tools.finish_result is not None and state.finish_result is None:
                state.finish_result = dict(policy_tools.finish_result)
            self._halt(
                state,
                halt_reason,
                detail=halt_detail,
                execution_certain=halt_exec_certain,
            )
            return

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
        if tool_error_code == "already_finished":
            if policy_tools.finish_result is not None:
                self._halt(state, "finish", finish_result=policy_tools.finish_result)
            else:
                self._halt(state, "already_finished", detail=tool_error_detail)
            return
        if cell_error is not None:
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
            reason = (
                "execution_state_unknown"
                if (policy_tools.execution_uncertain or policy_tools.worker_unreaped)
                else "planner_error"
            )
            self._halt(state, reason, detail=cell_error)
            return

        if policy_tools.finish_result is not None:
            self._halt(state, "finish", finish_result=policy_tools.finish_result)
        elif policy_tools.execution_uncertain or policy_tools.worker_unreaped:
            if policy_tools.worker_unreaped:
                state.cleanup_complete = False
            detail = (
                record.error if record is not None and record.error else None
            ) or "robot execution state became uncertain"
            self._halt(state, "execution_state_unknown", detail=detail)

    @staticmethod
    def _record_cell_if_new(
        state: _SolveState,
        policy_tools: CodePolicyTools,
        *,
        assistant_text: str | None = None,
    ) -> Any:
        record = policy_tools.last_cell_record
        if record is None:
            return None
        if any(existing is record for existing in state.history.cells):
            return record
        if assistant_text and not record.assistant_note:
            record.assistant_note = assistant_text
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
        return record

    def _finalize_result(
        self, state: _SolveState, policy_tools: CodePolicyTools
    ) -> PlannerResult:
        if state.finish_result is None and policy_tools.finish_result is not None:
            state.finish_result = dict(policy_tools.finish_result)
        if policy_tools.execution_uncertain or policy_tools.worker_unreaped:
            state.execution_certain = False
        if not state.execution_certain or not state.cleanup_complete:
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
            "turns": state.turn,
            "turns_used": state.history.cell_count,
            "cells_executed": state.history.cell_count,
            "tool_calls": state.history.cell_count,
            "act_calls": state.history.total_act_calls,
            "requests": state.requests,
            "input_tokens": state.input_tokens,
            "total_input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "total_cached_input_tokens": state.cached_input_tokens,
            "output_tokens": state.output_tokens,
            "total_output_tokens": state.output_tokens,
            "reasoning_output_tokens": state.reasoning_output_tokens,
            "usage_observed": state.usage_observed,
            "retries_used": state.retries_used,
            "capacity_fast_retries": state.capacity_fast_retries,
            "elapsed_s": round(time.monotonic() - state.started, 4),
            "namespace_epoch": policy_tools.namespace_epoch,
        }
        if (trace_stats := self.backend.trace_stats) is not None:
            stats["codex_trace"] = trace_stats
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
            try:
                drained = await _drain_policy_tools_bounded(policy_tools, 5.0)
            except BaseException as exc:
                logger.warning("Stateless policy tools drain failed: %s", exc)
                drained = False
            if not drained:
                state.cleanup_complete = False
                policy_tools.mark_worker_unreaped()
        if policy_tools.last_cell_record is not None and not any(
            existing is policy_tools.last_cell_record
            for existing in state.history.cells
        ):
            rec = self._record_cell_if_new(state, policy_tools)
            if rec is not None:
                self._emit_transcript(
                    {
                        "type": "tool_result",
                        "tool": PYTHON_TOOL_NAME,
                        "result": summarize_cell_tool_result(rec),
                    }
                )
                self._emit_usage(state)

        with contextlib.suppress(Exception):
            policy_tools.set_tool_budget(None)

        # 3. Close backend (SDK / HttpMcpServer / temp dirs).
        cleanup_error: str | None = None
        close_task = asyncio.create_task(self.backend.aclose())
        try:
            await _wait_for_cleanup(close_task)
        except asyncio.CancelledError:
            uncancel_current_task()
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
                with contextlib.suppress(Exception):
                    dashboard_interaction.complete_interrupt(error=completion_err)
            with contextlib.suppress(Exception):
                if dashboard_interaction.task_replacement_requested:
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

        def _trigger_cancel() -> None:
            state.stop_event.set()
            self.backend.cancel()

        def _trigger_cancel_all() -> None:
            _trigger_cancel()
            cancellation.cancel()

        def _on_interrupt_claimed() -> None:
            state.interrupt_claimed = True

        q_stop = q_thread = d_stop = d_thread = None
        if input_queue is not None:
            q_stop, q_thread = _start_input_queue_watcher(
                input_queue, stop_event=state.stop_event, on_cancel=_trigger_cancel_all
            )
        if dashboard_interaction is not None:
            if dashboard_interaction.planner_activity != "ended":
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

        try:
            with cancellation.bind(_trigger_cancel):
                policy_tools.set_tool_budget(max_turns)
                while not state.done:
                    if state.stop_event.is_set():
                        if policy_tools.worker_unreaped:
                            state.cleanup_complete = False
                        self._halt(state, "cancelled", detail="cancelled")
                        break
                    if policy_tools.worker_unreaped:
                        state.cleanup_complete = False
                        self._halt(
                            state,
                            "execution_state_unknown",
                            detail="cell worker did not exit cleanly",
                        )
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

                    _, wall_detail = state.budget.compute_attempt_timeout_s(
                        turn=state.turn, attempt_index=1
                    )
                    if wall_detail is not None:
                        self._halt(state, "wall_budget_exhausted", detail=wall_detail)
                        break

                    if not state.stop_event.is_set() and not cancellation.requested:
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
                            if policy_tools.worker_unreaped:
                                state.cleanup_complete = False
                            if state.stop_event.is_set() or cancellation.requested:
                                self._halt(state, "cancelled", detail="cancelled")
                            else:
                                rem_after = state.budget.remaining_wall_s()
                                if rem_after is not None and rem_after <= 0:
                                    self._halt(
                                        state,
                                        "wall_budget_exhausted",
                                        detail="timed out waiting to resume toolkit calls",
                                    )
                                else:
                                    state.cleanup_complete = False
                                    self._halt(
                                        state,
                                        "execution_state_unknown",
                                        detail="timed out waiting to resume toolkit calls",
                                    )
                            break
                        if state.stop_event.is_set() or cancellation.requested:
                            self._halt(state, "cancelled", detail="cancelled")
                            break
                    else:
                        self._halt(state, "cancelled", detail="cancelled")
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
            uncancel_current_task()
            if not state.done:
                self._halt(state, "cancelled", detail="cancelled")
        finally:
            _stop_watcher(q_stop, q_thread)
            _stop_watcher(d_stop, d_thread)
            await self._cleanup_solve(state, policy_tools, dashboard_interaction)

        return self._finalize_result(state, policy_tools)
