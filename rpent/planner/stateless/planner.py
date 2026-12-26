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

"""Stateless code-policy turn protocol and planner preset over ``ContextPlanner``."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.planner.base import PlannerResult, _wait_for_cleanup, cancel_and_wait
from rpent.planner.context.history import ConversationHistory
from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    ExecutionLimits,
    Request,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_NAME,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    ObservationSnapshot,
)
from rpent.planner.engine import (
    ContextPlanner,
    TurnOutcome,
    _close_backend,
    _EngineState,
    _require_positive_finite,
    uncancel_current_task,
)
from rpent.planner.stateless._types import (
    Backend as Backend,
)
from rpent.planner.stateless._types import (
    BackendTurnResult as BackendTurnResult,
)
from rpent.planner.stateless._types import _no_code_retry_instruction
from rpent.planner.stateless.retry import (
    DEFAULT_TURN_RETRIES,
    DEFAULT_TURN_TIMEOUT_S,
)
from rpent.planner.stop import (
    NO_NEW_SESSION_REASONS,
    STOP_REASON_CATEGORIES,
    build_stop_info,
)
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.stateless.gate import _ToolGate
    from rpent.planner.stateless.policy_tools import (
        CellRecord,
        StatelessCodePolicyTools,
    )
    from rpent.planner.stateless.retry import _RetryBudget

logger = get_logger("stateless.planner")

DEFAULT_MAX_NO_CODE_RETRIES = 3


def _effective_code(gate: _ToolGate, turn_result: BackendTurnResult) -> str | None:
    return gate.accepted_code if gate.accepted_code is not None else turn_result.code


def _python_tool_schema_dict() -> dict[str, Any]:
    from rpent.planner.stateless.gate import (
        PYTHON_TOOL_DESCRIPTION,
        PYTHON_TOOL_SCHEMA,
    )

    return {
        "type": "function",
        "function": {
            "name": PYTHON_TOOL_NAME,
            "description": PYTHON_TOOL_DESCRIPTION,
            "parameters": PYTHON_TOOL_SCHEMA,
        },
    }


@dataclass
class _CodePolicyState:
    policy_tools: StatelessCodePolicyTools
    budget: _RetryBudget
    gate: _ToolGate
    last_recorded_record: CellRecord | None = None
    no_code_retries: int = 0
    extra_instruction: str | None = None
    current_snapshot: ObservationSnapshot | None = None
    current_exec_limits: ExecutionLimits | None = None
    retries_used: int = 0
    interrupt_claimed: bool = False
    q_stop: threading.Event | None = None
    q_thread: threading.Thread | None = None
    d_stop: threading.Event | None = None
    d_thread: threading.Thread | None = None


class CodePolicyTurnProtocol:
    """``TurnProtocol`` implementing stateless single-cell Python code-policy runs."""

    def __init__(
        self,
        backend: Backend,
        *,
        strategy: BaseContextStrategy,
        context_window: int | None,
        planner_timeout_s: float | None,
        turn_timeout_s: float | None,
        max_turn_retries: int,
        max_no_code_retries: int,
        no_images: bool,
        output_dir: Path | None,
        dashboard_events: DashboardEventSink,
        count_text: Callable[[str], int] | None = None,
        count_image_tokens: Callable[[bytes], int] | None = None,
        close_backend_on_exit: bool = True,
    ) -> None:
        if turn_timeout_s is not None:
            turn_timeout_s = _require_positive_finite("turn_timeout_s", turn_timeout_s)
        self.backend = backend
        self.strategy = strategy
        self.context_window = context_window
        self.planner_timeout_s = planner_timeout_s
        self.turn_timeout_s = turn_timeout_s
        self.max_turn_retries = max(0, int(max_turn_retries))
        self.max_no_code_retries = max(0, int(max_no_code_retries))
        self.no_images = bool(no_images)
        self.output_dir = output_dir
        self.dashboard_events = dashboard_events
        self._count_text = count_text
        self._count_image_tokens = count_image_tokens
        self.close_backend_on_exit = bool(close_backend_on_exit)

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Adapt ``system_prompt`` for the code-policy backend."""
        return self.backend.adapt_system_prompt(system_prompt)

    def cancel(self) -> None:
        """Cancel any in-flight code-policy backend request."""
        self.backend.cancel()

    def new_history(
        self, *, system_prompt: str, task_prompt: str
    ) -> ConversationHistory:
        """Construct the single ``ConversationHistory`` for a code-policy run."""
        tools = (_python_tool_schema_dict(),) if self.strategy.persist_history else None
        return ConversationHistory(
            system_prompt=system_prompt,
            task_prompt=task_prompt,
            tools=tools,
            strategy=self.strategy,
            context_window=self.context_window,
            count_text=self._count_text,
            count_image_tokens=self._count_image_tokens,
        )

    def _emit_usage(self, state: _EngineState) -> None:
        if self.dashboard_events.enabled:
            self.dashboard_events.emit(
                UsageEvent(
                    inp=state.input_tokens,
                    out=state.output_tokens,
                    tool_calls=state.history.cell_count,
                )
            )

    def _emit_transcript(self, payload: dict[str, Any]) -> None:
        if self.dashboard_events.enabled:
            self.dashboard_events.emit(TranscriptEvent(payload))

    @staticmethod
    def _record_cell_if_new(
        state: _EngineState,
        ps: _CodePolicyState,
        *,
        assistant_text: str | None = None,
    ) -> CellRecord | None:
        record = ps.policy_tools.last_cell_record
        if record is None or record is ps.last_recorded_record:
            return record
        if assistant_text and not record.assistant_note:
            record.assistant_note = assistant_text
        state.history.append_cell(
            cell_id=record.cell_id,
            turn=state.turn,
            code=record.code,
            calls=record.calls,
            elapsed_s=record.elapsed_s,
            stop_reason=record.stop_reason,
            error=record.error,
            finished=record.finished,
            assistant_note=record.assistant_note,
        )
        ps.last_recorded_record = record
        return record

    async def on_start(
        self,
        state: _EngineState,
        *,
        input_queue: Any,
        dashboard_interaction: Any,
        tool_guard: Any,
    ) -> ConversationHistory:
        """Validate ``StatelessCodePolicyTools``, initialize state, and start watchers."""
        del tool_guard
        from rpent.planner.stateless.gate import _ToolGate
        from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
        from rpent.planner.stateless.retry import _RetryBudget

        if not isinstance(state.toolkit, StatelessCodePolicyTools):
            raise TypeError(
                "StatelessPlanner requires a StatelessCodePolicyTools toolkit, "
                f"got {type(state.toolkit).__name__}"
            )
        policy_tools = state.toolkit
        self.backend.attach_capture(
            policy_tools.optional_state, f"stateless-{uuid.uuid4().hex[:12]}"
        )
        ps = _CodePolicyState(
            policy_tools=policy_tools,
            budget=_RetryBudget(
                wall_timeout_s=self.planner_timeout_s,
                turn_timeout_s=self.turn_timeout_s,
                started=state.started,
                max_retries=self.max_turn_retries,
                stop_event=state.stop_event,
            ),
            gate=_ToolGate(policy_tools),
            last_recorded_record=policy_tools.last_cell_record,
        )
        state.protocol_state = ps
        if input_queue is not None or dashboard_interaction is not None:
            from rpent.planner.stateless._watchers import (
                _start_dashboard_interaction_watcher,
                _start_input_queue_watcher,
            )

            def _trigger_cancel_all() -> None:
                state.stop_event.set()
                state.cancellation.cancel()

            if input_queue is not None:
                ps.q_stop, ps.q_thread = _start_input_queue_watcher(
                    input_queue,
                    stop_event=state.stop_event,
                    on_cancel=_trigger_cancel_all,
                )
            if dashboard_interaction is not None:
                if dashboard_interaction.planner_activity != "ended":
                    with contextlib.suppress(Exception):
                        dashboard_interaction.set_planner_activity(
                            "busy", accepting_input=False
                        )
                ps.d_stop, ps.d_thread = _start_dashboard_interaction_watcher(
                    dashboard_interaction,
                    stop_event=state.stop_event,
                    on_cancel=_trigger_cancel_all,
                    on_interrupt_claimed=lambda: setattr(ps, "interrupt_claimed", True),
                )
        policy_tools.set_tool_budget(state.max_turns)
        return state.history

    async def _collect_observation(
        self, state: _EngineState, ps: _CodePolicyState
    ) -> ObservationSnapshot | None:
        from rpent.planner.stateless.observation import collect_observation

        policy_tools = ps.policy_tools
        remaining = ps.budget.remaining_wall_s()
        if remaining is not None and remaining <= 0:
            state.halt(
                "wall_budget_exhausted",
                detail="wall timeout exhausted before observation",
            )
            return None
        worker = asyncio.create_task(
            asyncio.to_thread(
                collect_observation, policy_tools, no_images=self.no_images
            )
        )
        try:
            snapshot: ObservationSnapshot = await (
                asyncio.wait_for(asyncio.shield(worker), timeout=remaining)
                if remaining is not None
                else asyncio.shield(worker)
            )
        except (asyncio.TimeoutError, TimeoutError):
            drain_cancelled = False
            try:
                await cancel_and_wait(policy_tools.cancel_active_and_wait)
            except asyncio.CancelledError:
                drain_cancelled = True
                state.cleanup_complete = False
                if state.stop_event.is_set():
                    uncancel_current_task()
            except Exception as exc:
                logger.warning("Observation timeout drain failed: %s", exc)
                state.cleanup_complete = False
            finally:
                try:
                    await _wait_for_cleanup(worker)
                except asyncio.CancelledError:
                    drain_cancelled = True
                    if state.stop_event.is_set():
                        uncancel_current_task()
                except Exception:
                    pass
            if drain_cancelled:
                if not state.stop_event.is_set():
                    raise asyncio.CancelledError
                state.halt("cancelled", detail="cancelled during observation")
            else:
                state.halt(
                    "wall_budget_exhausted",
                    detail="wall timeout exhausted during observation",
                )
            return None
        except asyncio.CancelledError:
            try:
                await cancel_and_wait(policy_tools.cancel_active_and_wait)
            except asyncio.CancelledError:
                state.cleanup_complete = False
                raise
            except Exception as exc:
                logger.warning("Observation cancellation drain failed: %s", exc)
                state.cleanup_complete = False
            finally:
                with contextlib.suppress(BaseException):
                    await _wait_for_cleanup(worker)
            raise

        if snapshot.cancelled or state.stop_event.is_set():
            state.halt(
                "cancelled",
                detail="cancelled during observation",
                execution_certain=False if snapshot.execution_uncertain else None,
            )
            return None
        if snapshot.native_finish is not None:
            state.halt(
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
            state.halt(reason, detail=snapshot.error or "observation failed")
            return None
        return snapshot

    async def before_turn(self, state: _EngineState) -> Request | None:
        """Check cell/wall limits, collect observation, and build the turn ``Request``."""
        ps: _CodePolicyState = state.protocol_state
        policy_tools = ps.policy_tools

        if state.history.cell_count >= state.max_turns:
            state.halt(
                "tool_limit",
                detail=f"reached max_turns={state.max_turns} Python cells",
            )
            return None
        max_total_turns = max(state.max_turns * 4, state.max_turns + 20)
        if state.turn > max_total_turns:
            state.halt(
                "tool_limit",
                detail=f"reached max total planner turns ({max_total_turns})",
            )
            return None
        _, wall_detail = ps.budget.compute_attempt_timeout_s(
            turn=state.turn, attempt_index=1
        )
        if wall_detail is not None:
            state.halt("wall_budget_exhausted", detail=wall_detail)
            return None
        if policy_tools.execution_uncertain:
            state.halt(
                "execution_state_unknown",
                detail="robot execution state became uncertain",
            )
            return None
        if state.stop_event.is_set() or state.cancellation.requested:
            state.halt("cancelled", detail="cancelled")
            return None

        snapshot = await self._collect_observation(state, ps)
        if snapshot is None:
            return None

        limits = policy_tools.execution_limits
        exec_limits = ExecutionLimits(
            max_turns=state.max_turns,
            code_timeout_s=float(limits["timeout_s"]),
            code_max_calls=int(limits["max_act_calls"]),
            wall_timeout_s=self.planner_timeout_s,
        )
        ps.current_snapshot = snapshot
        ps.current_exec_limits = exec_limits

        if self.strategy.persist_history:
            state.history.append_turn_observation(
                snapshot,
                turn=state.turn,
                memo=policy_tools.memo,
                limits=exec_limits,
                cells_executed=state.history.cell_count,
                task_prompt=(state.history.task_prompt if state.turn == 1 else None),
                extra_instruction=ps.extra_instruction,
            )

        try:
            request, _ = state.history.build_turn_request(
                turn=state.turn,
                observation=snapshot,
                memo=policy_tools.memo,
                limits=exec_limits,
                extra_instruction=ps.extra_instruction,
                output_dir=self.output_dir,
                enforce_window=True,
            )
        except InputTokenBudgetExceeded as exc:
            state.halt("token_window_exceeded", detail=str(exc))
            return None
        except InvalidRequestError as exc:
            state.halt("planner_error", detail=f"{type(exc).__name__}: {exc}")
            return None
        return request

    def rebuild_forced_request(self, state: _EngineState) -> tuple[Request, bool]:
        """Force-compact persisted history for the current observation turn."""
        ps: _CodePolicyState = state.protocol_state
        return state.history.build_turn_request(
            turn=state.turn,
            observation=ps.current_snapshot,
            memo=ps.policy_tools.memo,
            limits=ps.current_exec_limits,
            extra_instruction=ps.extra_instruction,
            output_dir=self.output_dir,
            force=True,
            enforce_window=True,
        )

    async def submit_turn(
        self,
        state: _EngineState,
        request: Request,
        *,
        overflow_retried: bool,
    ) -> TurnOutcome:
        """Submit ``request`` with bounded retries and wall-timeout enforcement."""
        del overflow_retried
        from rpent.planner.stateless.retry import run_turn_with_retries

        ps: _CodePolicyState = state.protocol_state
        if state.stop_event.is_set():
            state.halt("cancelled", detail="cancelled")
            return TurnOutcome(status="cancelled", error="cancelled")

        next_cell_index = state.history.cell_count + 1

        async def _call_backend(
            attempt_timeout_s: float | None,
        ) -> BackendTurnResult:
            ps.gate.begin_turn(turn=state.turn, next_cell_index=next_cell_index)
            res = await self.backend.submit_turn(
                request=request, tools=ps.gate, timeout_s=attempt_timeout_s
            )
            if res.metadata.get("cleanup_incomplete"):
                state.cleanup_complete = False
            last_req_tokens = (
                res.last_request_tokens
                if res.last_request_tokens > 0
                else (
                    res.input_tokens
                    if res.requests == 1 and res.input_tokens > 0
                    else 0
                )
            )
            attempt_outcome = TurnOutcome(
                status=res.status,
                input_tokens=res.input_tokens,
                cached_input_tokens=res.cached_input_tokens,
                output_tokens=res.output_tokens,
                reasoning_output_tokens=res.reasoning_output_tokens,
                last_request_tokens=last_req_tokens,
                requests=res.requests,
                error=res.error,
                retryable=res.retryable,
                usage_observed=bool(res.metadata.get("usage_observed")),
            )
            state.accumulate_usage(attempt_outcome)
            self._emit_usage(state)
            return res

        try:
            if self.turn_timeout_s is not None or self.max_turn_retries > 0:
                (
                    turn_result,
                    stop_reason,
                    stop_detail,
                    retries_used,
                ) = await run_turn_with_retries(
                    _call_backend,
                    budget=ps.budget,
                    turn=state.turn,
                    has_executed_cells=state.history.cell_count > 0,
                )
            else:
                remaining = state.remaining_wall_s()
                if remaining is not None and remaining <= 0:
                    state.halt(
                        "wall_budget_exhausted",
                        detail="wall timeout exhausted before turn",
                    )
                    return TurnOutcome(
                        status="error", error="wall timeout exhausted before turn"
                    )
                coro = _call_backend(remaining)
                try:
                    turn_result = await (
                        asyncio.wait_for(coro, timeout=remaining)
                        if remaining is not None
                        else coro
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    if remaining is not None:
                        state.halt(
                            "wall_budget_exhausted",
                            detail="wall timeout exhausted during turn",
                        )
                        return TurnOutcome(
                            status="error",
                            error="wall timeout exhausted during turn",
                        )
                    raise
                post_remaining = state.remaining_wall_s()
                if (
                    turn_result.status == "error"
                    and post_remaining is not None
                    and post_remaining <= 0
                ):
                    stop_reason = "wall_budget_exhausted"
                    stop_detail = (
                        turn_result.error or "wall timeout exhausted during turn"
                    )
                else:
                    stop_reason = None
                    stop_detail = None
                retries_used = 0
        except asyncio.CancelledError:
            if not state.stop_event.is_set():
                raise
            uncancel_current_task()
            state.halt("cancelled", detail="cancelled")
            return TurnOutcome(status="cancelled", error="cancelled")
        except Exception as exc:
            state.halt("planner_error", detail=f"{type(exc).__name__}: {exc}")
            return TurnOutcome(status="error", error=f"{type(exc).__name__}: {exc}")

        ps.retries_used += retries_used
        if stop_reason is not None:
            state.halt(stop_reason, detail=stop_detail)
            return TurnOutcome(status="error", error=stop_detail)
        assert turn_result is not None

        if turn_result.assistant_text:
            self._emit_transcript({"type": "text", "text": turn_result.assistant_text})
        if turn_result.status == "cancelled" or state.stop_event.is_set():
            state.halt("cancelled", detail=turn_result.error or "cancelled")
            return TurnOutcome(
                status="cancelled",
                error=turn_result.error or "cancelled",
                raw_result=turn_result,
            )
        if turn_result.status in ("token_window_exceeded", "context_length_exceeded"):
            return TurnOutcome(
                status="token_window_exceeded",
                error=turn_result.error or "token_window_exceeded",
                raw_result=turn_result,
            )
        return TurnOutcome(
            status=turn_result.status,
            error=turn_result.error,
            retryable=turn_result.retryable,
            raw_result=turn_result,
        )

    def _handle_no_code(
        self,
        state: _EngineState,
        ps: _CodePolicyState,
        turn_result: BackendTurnResult,
    ) -> None:
        if turn_result.assistant_text:
            state.history.append_note(state.turn, turn_result.assistant_text)
        ps.no_code_retries += 1
        if ps.no_code_retries > self.max_no_code_retries:
            is_truncated = (
                turn_result.metadata.get("no_code_reason") == "response_truncated"
            )
            state.halt(
                "response_truncated" if is_truncated else "no_code_budget",
                detail=(
                    turn_result.error or "model response truncated"
                    if is_truncated
                    else f"model produced no python cell after {self.max_no_code_retries} retries"
                ),
            )
            return
        ps.extra_instruction = _no_code_retry_instruction(
            self.backend.submission_tool_name
        )

    async def execute_turn(self, state: _EngineState, outcome: TurnOutcome) -> None:
        """Handle no-code retries, invalid submissions, or execute the accepted cell."""
        ps: _CodePolicyState = state.protocol_state
        policy_tools = ps.policy_tools
        turn_result: BackendTurnResult = outcome.raw_result

        if turn_result.status == "no_code":
            self._handle_no_code(state, ps, turn_result)
            return

        code = _effective_code(ps.gate, turn_result)
        if turn_result.status != "completed" or not code:
            if policy_tools.finish_result is not None:
                state.halt("finish", finish_result=policy_tools.finish_result)
                return
            reason = (
                "model_returned_without_code"
                if turn_result.status == "invalid_submission"
                else "planner_error"
            )
            state.halt(
                reason,
                detail=turn_result.error
                or f"backend returned status={turn_result.status!r}",
            )
            return

        from rpent.planner.stateless.policy_tools import (
            _execute_python_cell_safely,
            summarize_cell_tool_result,
        )
        from rpent.tools.base import ToolResult

        remaining = ps.budget.remaining_wall_s()
        if remaining is not None and remaining <= 0:
            state.halt(
                "wall_budget_exhausted",
                detail="wall timeout exhausted before cell execution",
            )
            return
        ps.no_code_retries = 0
        ps.extra_instruction = None
        self._emit_transcript(
            {"type": "tool_call", "tool": PYTHON_TOOL_NAME, "args": {"code": code}}
        )

        policy_tools.begin_turn(state.turn)
        tool_result: Any = None
        cell_error: str | None = None
        halt_reason: str | None = None
        halt_detail: str | None = None
        try:
            coro = _execute_python_cell_safely(
                policy_tools,
                code,
                tool_capture=ps.gate.accepted_tool_capture,
                on_cleanup_error=lambda: setattr(state, "cleanup_complete", False),
            )
            tool_result = await (
                asyncio.wait_for(coro, timeout=remaining)
                if remaining is not None
                else coro
            )
        except (TimeoutError, asyncio.TimeoutError):
            halt_reason = "wall_budget_exhausted"
            halt_detail = "wall timeout exhausted during cell execution"
        except asyncio.CancelledError:
            if not state.stop_event.is_set():
                raise
            uncancel_current_task()
            halt_reason = "cancelled"
            halt_detail = "cancelled during cell execution"
        except Exception as exc:
            logger.warning("Python cell execution raised: %s", exc)
            cell_error = f"{type(exc).__name__}: {exc}"

        record = self._record_cell_if_new(
            state, ps, assistant_text=turn_result.assistant_text
        )
        if record is not None and record.stop_reason == "error" and cell_error is None:
            cell_error = record.error or "cell execution error"

        tool_error_code: str | None = None
        tool_error_detail: str | None = None
        if (
            halt_reason is None
            and cell_error is None
            and isinstance(tool_result, ToolResult)
            and isinstance(tool_result.data, dict)
            and (
                tool_result.is_error
                or "error" in tool_result.data
                or "code" in tool_result.data
            )
        ):
            raw_code = tool_result.data.get("code")
            raw_error = tool_result.data.get("error")
            tool_error_code = str(raw_code) if raw_code is not None else None
            tool_error_detail = str(
                raw_error or f"python tool returned error (code={tool_error_code!r})"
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
            state.halt(
                halt_reason,
                detail=halt_detail,
                execution_certain=False if policy_tools.execution_uncertain else None,
            )
            return
        if tool_error_code == "tool_limit":
            state.halt("tool_limit", detail=tool_error_detail)
            return
        if tool_error_code == "tool_cancelled":
            state.halt(
                "cancelled",
                detail=tool_error_detail or "cancelled during cell execution",
                execution_certain=False if policy_tools.execution_uncertain else None,
            )
            return
        if tool_error_code == "already_finished":
            if policy_tools.finish_result is not None:
                state.halt("finish", finish_result=policy_tools.finish_result)
            else:
                state.halt("already_finished", detail=tool_error_detail)
            return
        if cell_error is not None:
            reason = (
                "execution_state_unknown"
                if policy_tools.execution_uncertain
                else "planner_error"
            )
            state.halt(reason, detail=cell_error)
            return
        if policy_tools.finish_result is not None:
            state.halt("finish", finish_result=policy_tools.finish_result)
        elif record is not None and record.stop_reason == "interrupted":
            state.halt(
                "cancelled",
                detail=record.error or "interrupted during cell execution",
                execution_certain=False if policy_tools.execution_uncertain else None,
            )
        elif policy_tools.execution_uncertain:
            detail = (
                record.error if record is not None and record.error else None
            ) or "robot execution state became uncertain"
            state.halt("execution_state_unknown", detail=detail)

    async def on_cleanup(
        self,
        state: _EngineState,
        *,
        dashboard_interaction: Any,
    ) -> bool:
        """Drain policy tools, record late cells, close backend, and seal dashboard."""
        from rpent.planner.stateless.policy_tools import summarize_cell_tool_result

        ps: _CodePolicyState | None = state.protocol_state
        if ps is not None and (
            ps.q_stop is not None
            or ps.q_thread is not None
            or ps.d_stop is not None
            or ps.d_thread is not None
        ):
            from rpent.planner.stateless._watchers import _stop_watcher

            _stop_watcher(ps.q_stop, ps.q_thread)
            _stop_watcher(ps.d_stop, ps.d_thread)
        cleanup_error: str | None = None
        cleanup_external_cancel = False

        if ps is not None:
            policy_tools = ps.policy_tools
            ps.gate.abort_accepted_capture()
            try:
                await cancel_and_wait(policy_tools.cancel_active_and_wait)
            except asyncio.CancelledError:
                state.cleanup_complete = False
                cleanup_error = "policy tools drain cancelled"
                if state.stop_event.is_set():
                    uncancel_current_task()
                else:
                    cleanup_external_cancel = True
            except Exception as exc:
                logger.warning("Stateless policy tools drain failed: %s", exc)
                state.cleanup_complete = False
                cleanup_error = f"{type(exc).__name__}: {exc}"

            if (
                policy_tools.last_cell_record is not None
                and policy_tools.last_cell_record is not ps.last_recorded_record
            ):
                rec = self._record_cell_if_new(state, ps)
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

        if self.close_backend_on_exit:
            ext_cancel, close_err = await _close_backend(self.backend, state)
            if ext_cancel:
                cleanup_external_cancel = True
            if close_err is not None and cleanup_error is None:
                cleanup_error = close_err

        if dashboard_interaction is not None:
            completion_err = (
                None
                if state.cleanup_complete
                else (cleanup_error or state.error_msg or "cleanup incomplete")
            )
            if ps is not None and ps.interrupt_claimed:
                with contextlib.suppress(Exception):
                    dashboard_interaction.complete_interrupt(error=completion_err)
            with contextlib.suppress(Exception):
                if dashboard_interaction.task_replacement_requested:
                    dashboard_interaction.complete_task_replacement(
                        error=completion_err
                    )
                else:
                    dashboard_interaction.seal_interaction()
        return cleanup_external_cancel

    def finalize_result(self, state: _EngineState) -> PlannerResult:
        """Build the terminal stateless ``PlannerResult`` with full telemetry parity."""
        ps: _CodePolicyState | None = state.protocol_state
        if ps is not None:
            policy_tools = ps.policy_tools
            if state.finish_result is None and policy_tools.finish_result is not None:
                state.finish_result = dict(policy_tools.finish_result)
            if policy_tools.execution_uncertain:
                state.execution_certain = False
        allow_new_session = (
            state.execution_certain
            and state.cleanup_complete
            and state.stop_reason not in NO_NEW_SESSION_REASONS
        )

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
            allow_new_session=allow_new_session,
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
            "compactions": state.history.compaction_count,
            "total_input_tokens": state.input_tokens,
            "total_cached_input_tokens": state.cached_input_tokens,
            "total_output_tokens": state.output_tokens,
            "input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "output_tokens": state.output_tokens,
            "reasoning_output_tokens": state.reasoning_output_tokens,
            "usage_observed": state.usage_observed,
            "retries_used": ps.retries_used if ps is not None else 0,
            "elapsed_s": round(time.monotonic() - state.started, 4),
            **self.backend.extra_stats(),
        }
        return PlannerResult(
            finish_result=state.finish_result,
            messages=state.history.cell_summary_messages(),
            stats=stats,
            error=state.error_msg,
            stop_reason=state.stop_reason,
            stop_info=stop_info,
        )


class StatelessPlanner(ContextPlanner):
    """Preset ``ContextPlanner`` driving stateless single-cell code-policy runs."""

    def __init__(
        self,
        backend: Backend,
        *,
        strategy: BaseContextStrategy | None = None,
        context_window: int | None = None,
        planner_timeout_s: float | None = None,
        turn_timeout_s: float | None = DEFAULT_TURN_TIMEOUT_S,
        max_turn_retries: int = DEFAULT_TURN_RETRIES,
        max_no_code_retries: int = DEFAULT_MAX_NO_CODE_RETRIES,
        no_images: bool = False,
        output_dir: str | Path | None = None,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        if strategy is not None and not isinstance(strategy, BaseContextStrategy):
            raise TypeError(
                f"strategy must be a BaseContextStrategy or None, got {type(strategy).__name__}"
            )
        resolved_strategy = (
            strategy if strategy is not None else ReconstructedHistoryStrategy()
        )
        resolved_window = (
            DEFAULT_MAX_INPUT_TOKENS if context_window is None else context_window
        )
        resolved_events: DashboardEventSink = (
            dashboard_events
            if dashboard_events is not None
            else NullDashboardEventSink()
        )
        resolved_out = Path(output_dir) if output_dir is not None else None
        protocol = CodePolicyTurnProtocol(
            backend,
            strategy=resolved_strategy,
            context_window=resolved_window,
            planner_timeout_s=planner_timeout_s,
            turn_timeout_s=turn_timeout_s,
            max_turn_retries=max_turn_retries,
            max_no_code_retries=max_no_code_retries,
            no_images=no_images,
            output_dir=resolved_out,
            dashboard_events=resolved_events,
            close_backend_on_exit=True,
        )
        self.backend = backend
        self.turn_timeout_s = protocol.turn_timeout_s
        self.max_turn_retries = protocol.max_turn_retries
        self.max_no_code_retries = protocol.max_no_code_retries
        self.no_images = protocol.no_images
        self.output_dir = protocol.output_dir
        self.dashboard_events = protocol.dashboard_events
        super().__init__(
            protocol=protocol,
            strategy=resolved_strategy,
            context_window=resolved_window,
            planner_timeout_s=planner_timeout_s,
            max_turns_default=DEFAULT_MAX_CELLS,
        )


__all__ = [
    "Backend",
    "BackendTurnResult",
    "CodePolicyTurnProtocol",
    "DEFAULT_MAX_NO_CODE_RETRIES",
    "StatelessPlanner",
]
