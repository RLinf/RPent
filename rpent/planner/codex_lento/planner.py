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

"""Standalone Codex Lento planner executing one reconstructed-history cell per turn."""

from __future__ import annotations

import asyncio
import contextlib
import math
import queue
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    cancel_and_wait,
    run_planner_loop,
)
from rpent.planner.cancel import InternalCancelError, PlannerCancelController
from rpent.planner.codex_lento._watchers import (
    _start_dashboard_interaction_watcher,
    _start_input_queue_watcher,
    _stop_watcher,
)
from rpent.planner.codex_lento.codex_runtime import (
    DEFAULT_CODEX_LENTO_EFFORT,
    DEFAULT_CODEX_TURN_TIMEOUT_S,
    SUBMISSION_TOOL_NAME,
    CodexLentoRuntime,
)
from rpent.planner.codex_lento.gate import _ToolGate
from rpent.planner.codex_lento.history import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    PYTHON_TOOL_NAME,
    ExecutionLimits,
    HistoryStore,
    InputTokenBudgetExceeded,
    ObservationSnapshot,
    adapt_system_prompt,
    render_codex_turn_input,
)
from rpent.planner.codex_lento.observation import collect_observation
from rpent.planner.codex_lento.policy_tools import (
    CodexLentoCodePolicyTools,
    _execute_python_cell_safely,
    summarize_cell_tool_result,
)
from rpent.planner.codex_lento.retry import (
    DEFAULT_TURN_RETRIES,
    CodexTurnResult,
    _RetryBudget,
    run_turn_with_retries,
)
from rpent.planner.stop import (
    CLEAR_ERROR_REASONS,
    ERROR_DETAIL_REASONS,
    NO_NEW_SESSION_REASONS,
    STOP_REASON_CATEGORIES,
    build_stop_info,
)
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.dashboard.interaction import DashboardInteractionPort

logger = get_logger("codex_lento.planner")
DEFAULT_MAX_NO_CODE_RETRIES = 3


def _no_code_retry_instruction(submission_tool_name: str = SUBMISSION_TOOL_NAME) -> str:
    return (
        f"Your previous response did not call the `{submission_tool_name}` tool. "
        f"You MUST call `{submission_tool_name}(code=...)` with one complete Python cell. "
        "If the task is already finished or cannot be completed, call "
        f"`robo.finish(...)` inside a `{submission_tool_name}(code=...)` cell."
    )


@dataclass
class _SolveState:
    started: float
    stop_event: threading.Event
    budget: _RetryBudget
    gate: _ToolGate
    effective_system_prompt: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    usage_observed: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    history: HistoryStore = field(default_factory=HistoryStore)
    retries_used: int = 0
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
    extra_instruction: str | None = None
    turn: int = 0
    done: bool = False

    def accumulate_usage(self, res: CodexTurnResult) -> None:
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


def _effective_code(state: _SolveState, turn_result: CodexTurnResult) -> str | None:
    return (
        state.gate.accepted_code
        if state.gate.accepted_code is not None
        else turn_result.code
    )


class CodexLentoPlanner(Planner):
    """Standalone Codex planner rebuilding reconstructed history every turn."""

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_CODEX_LENTO_EFFORT,
        base_url: str | None = None,
        api_key: str | None = None,
        sandbox: str = "read-only",
        context_window: int | None = None,
        planner_timeout_s: float | None = None,
        timeout_s: float | None = None,
        turn_timeout_s: float = DEFAULT_CODEX_TURN_TIMEOUT_S,
        max_turn_retries: int = DEFAULT_TURN_RETRIES,
        max_no_code_retries: int = DEFAULT_MAX_NO_CODE_RETRIES,
        no_images: bool = False,
        cwd: str | Path | None = None,
        dashboard_events: DashboardEventSink | None = None,
        runtime: Any = None,
    ) -> None:
        if planner_timeout_s is not None and timeout_s is not None:
            raise ValueError("Pass either planner_timeout_s or timeout_s, not both")
        effective_planner_timeout = (
            planner_timeout_s if planner_timeout_s is not None else timeout_s
        )
        if context_window is not None and (
            isinstance(context_window, bool) or context_window < 1
        ):
            raise ValueError("context_window must be positive")
        if effective_planner_timeout is not None and (
            isinstance(effective_planner_timeout, bool)
            or not math.isfinite(effective_planner_timeout)
            or effective_planner_timeout <= 0
        ):
            raise ValueError("planner_timeout_s must be finite and positive")
        if (
            isinstance(turn_timeout_s, bool)
            or not math.isfinite(turn_timeout_s)
            or turn_timeout_s <= 0
        ):
            raise ValueError("turn_timeout_s must be finite and positive")

        self.runtime: Any = (
            runtime
            if runtime is not None
            else CodexLentoRuntime(
                model=model,
                reasoning_effort=reasoning_effort,
                base_url=base_url,
                api_key=api_key,
                timeout_s=float(turn_timeout_s),
                sandbox=sandbox,
                no_images=bool(no_images),
                cwd=cwd,
            )
        )
        self.model = self.runtime.model
        self.reasoning_effort = self.runtime.reasoning_effort
        self.sandbox = self.runtime.sandbox
        self.context_window = (
            DEFAULT_MAX_INPUT_TOKENS if context_window is None else int(context_window)
        )
        self.planner_timeout_s = (
            float(effective_planner_timeout)
            if effective_planner_timeout is not None
            else None
        )
        self.turn_timeout_s = float(turn_timeout_s)
        self.max_turn_retries = max(0, int(max_turn_retries))
        self.max_no_code_retries = max(0, int(max_no_code_retries))
        self.no_images = bool(no_images)
        self.dashboard_events: DashboardEventSink = (
            dashboard_events
            if dashboard_events is not None
            else NullDashboardEventSink()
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
        if not isinstance(toolkit, CodexLentoCodePolicyTools):
            raise TypeError(
                "CodexLentoPlanner requires a CodexLentoCodePolicyTools toolkit, "
                f"got {type(toolkit).__name__}"
            )
        eff_cancel = cancellation if cancellation is not None else PlannerCancellation()
        cancel_controller = PlannerCancelController()
        return run_planner_loop(
            self._solve(
                prompt=user_message,
                policy_tools=toolkit,
                max_turns=max_turns,
                system_prompt=system_prompt,
                input_queue=input_queue,
                dashboard_interaction=dashboard_interaction,
                cancellation=eff_cancel,
                cancel_controller=cancel_controller,
            ),
            cancellation=eff_cancel,
            cancel_controller=cancel_controller,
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
            state.stop_reason = (
                custom
                if reason == "finish" and isinstance(custom, str) and custom
                else reason
            )
            state.stop_detail = str(state.finish_result.get("summary") or "") or None
        else:
            state.stop_reason = reason
            state.stop_detail = detail
            if reason == "cancelled":
                state.process_interrupted = True
            if reason == "execution_state_unknown":
                state.execution_certain = False
            if reason in ERROR_DETAIL_REASONS:
                state.error_msg = detail
            elif reason in CLEAR_ERROR_REASONS:
                state.error_msg = None
            if reason in NO_NEW_SESSION_REASONS:
                state.allow_new_session = False

        if execution_certain is not None:
            state.execution_certain = execution_certain
        state.done = True

    def _emit_usage(self, state: _SolveState) -> None:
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

    def effective_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt actually sent to Codex Lento turns."""
        if not system_prompt:
            return ""
        formatted = adapt_system_prompt(system_prompt)
        return adapt_stateless_system_prompt(formatted, python_tool_format=False)

    def _prepare_solve(
        self, *, policy_tools: CodePolicyTools, system_prompt: str
    ) -> _SolveState:
        effective_sys = self.effective_system_prompt(system_prompt)
        self.runtime.attach_capture(
            policy_tools.optional_state, f"codex-lento-{uuid.uuid4().hex[:12]}"
        )
        stop_event = threading.Event()
        started = time.monotonic()
        return _SolveState(
            started=started,
            stop_event=stop_event,
            budget=_RetryBudget(
                wall_timeout_s=self.planner_timeout_s,
                turn_timeout_s=self.turn_timeout_s,
                started=started,
                max_retries=self.max_turn_retries,
                stop_event=stop_event,
            ),
            gate=_ToolGate(policy_tools),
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
            drain_cancelled: asyncio.CancelledError | None = None
            try:
                await cancel_and_wait(policy_tools.cancel_active_and_wait)
            except asyncio.CancelledError as exc:
                drain_cancelled = exc
                state.cleanup_complete = False
            except Exception as exc:
                logger.warning("Observation timeout drain failed: %s", exc)
                state.cleanup_complete = False
            finally:
                try:
                    await _wait_for_cleanup(worker)
                except asyncio.CancelledError as exc:
                    if drain_cancelled is None:
                        drain_cancelled = exc
                except Exception:
                    pass
            if drain_cancelled is not None:
                if state.stop_event.is_set():
                    self._halt(
                        state, "cancelled", detail="cancelled during observation"
                    )
                raise drain_cancelled from None
            else:
                self._halt(
                    state,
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
        cancel_controller: PlannerCancelController,
    ) -> CodexTurnResult | None:
        if state.stop_event.is_set():
            self._halt(state, "cancelled", detail="cancelled")
            return None

        limits = policy_tools.execution_limits
        try:
            turn_input = render_codex_turn_input(
                turn=state.turn,
                task_prompt=prompt,
                history=state.history,
                observation=snapshot,
                limits=ExecutionLimits(
                    max_turns=max_turns,
                    code_timeout_s=float(limits["timeout_s"]),
                    code_max_calls=int(limits["max_act_calls"]),
                    wall_timeout_s=self.planner_timeout_s,
                ),
                memo=policy_tools.memo,
                extra_instruction=state.extra_instruction,
                no_images=self.no_images,
                system_prompt=state.effective_system_prompt,
                max_input_tokens=self.context_window,
            )
        except InputTokenBudgetExceeded as exc:
            self._halt(state, "token_window_exceeded", detail=str(exc))
            return None

        next_cell_index = state.history.cell_count + 1

        async def _call_runtime(attempt_timeout_s: float | None) -> CodexTurnResult:
            state.gate.begin_turn(turn=state.turn, next_cell_index=next_cell_index)
            with cancel_controller.defer_internal_cancel():
                res = await self.runtime.submit_turn(
                    system_prompt=state.effective_system_prompt or None,
                    turn_input=turn_input,
                    tools=state.gate,
                    timeout_s=attempt_timeout_s,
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
            ) = await run_turn_with_retries(
                _call_runtime,
                budget=state.budget,
                turn=state.turn,
                has_executed_cells=state.history.cell_count > 0,
            )
        except Exception as exc:
            self._halt(state, "planner_error", detail=f"{type(exc).__name__}: {exc}")
            return None

        state.retries_used += retries_used
        if stop_reason is not None:
            self._halt(state, stop_reason, detail=stop_detail)
            return None
        assert turn_result is not None

        if turn_result.assistant_text:
            self._emit_transcript({"type": "text", "text": turn_result.assistant_text})
        if turn_result.status == "cancelled" or state.stop_event.is_set():
            self._halt(state, "cancelled", detail=turn_result.error or "cancelled")
            return None
        if turn_result.status == "token_window_exceeded":
            self._halt(
                state,
                "token_window_exceeded",
                detail=turn_result.error or "token_window_exceeded",
            )
            return None
        if turn_result.status == "no_code":
            return self._handle_no_code(state, turn_result)

        effective_code = _effective_code(state, turn_result)
        if turn_result.status != "completed" or not effective_code:
            if policy_tools.finish_result is not None:
                self._halt(state, "finish", finish_result=policy_tools.finish_result)
                return None
            reason = (
                "model_returned_without_code"
                if turn_result.status == "invalid_submission"
                else "planner_error"
            )
            self._halt(
                state,
                reason,
                detail=turn_result.error
                or f"codex runtime returned status={turn_result.status!r}",
            )
            return None
        return turn_result

    def _handle_no_code(self, state: _SolveState, turn_result: CodexTurnResult) -> None:
        if turn_result.assistant_text:
            state.history.append_note(state.turn, turn_result.assistant_text)
            state.messages.append(
                {
                    "role": "assistant",
                    "turn": state.turn,
                    "text": turn_result.assistant_text,
                }
            )
        state.no_code_retries += 1
        if state.no_code_retries > self.max_no_code_retries:
            is_truncated = (
                turn_result.metadata.get("no_code_reason") == "response_truncated"
            )
            self._halt(
                state,
                "response_truncated" if is_truncated else "no_code_budget",
                detail=(
                    turn_result.error or "model response truncated"
                    if is_truncated
                    else f"model produced no python cell after {self.max_no_code_retries} retries"
                ),
            )
            return None
        state.extra_instruction = _no_code_retry_instruction(
            self.runtime.submission_tool_name
        )
        return None

    async def _execute_accepted_cell(
        self,
        state: _SolveState,
        policy_tools: CodexLentoCodePolicyTools,
        turn_result: CodexTurnResult,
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
        try:
            coro = _execute_python_cell_safely(
                policy_tools,
                code,
                tool_capture=state.gate.accepted_tool_capture,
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
            # Record any completed/partial cell before re-raising so history and
            # transcript stay paired. Emit a synthetic tool_result even when no
            # record exists yet if an internal stop cancelled the accepted cell.
            record = self._record_cell_if_new(
                state, policy_tools, assistant_text=turn_result.assistant_text
            )
            if record is not None or state.stop_event.is_set():
                self._emit_transcript(
                    {
                        "type": "tool_result",
                        "tool": PYTHON_TOOL_NAME,
                        "result": summarize_cell_tool_result(
                            record,
                            fallback_error=(
                                "cancelled during cell execution"
                                if state.stop_event.is_set()
                                else None
                            ),
                        ),
                    }
                )
                self._emit_usage(state)
            if state.stop_event.is_set():
                self._halt(state, "cancelled", detail="cancelled during cell execution")
            raise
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
            self._halt(
                state,
                halt_reason,
                detail=halt_detail,
                execution_certain=False if policy_tools.execution_uncertain else None,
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
            reason = (
                "execution_state_unknown"
                if policy_tools.execution_uncertain
                else "planner_error"
            )
            self._halt(state, reason, detail=cell_error)
            return
        if policy_tools.finish_result is not None:
            self._halt(state, "finish", finish_result=policy_tools.finish_result)
        elif record is not None and record.stop_reason == "interrupted":
            self._halt(
                state,
                "cancelled",
                detail=record.error or "interrupted during cell execution",
                execution_certain=False if policy_tools.execution_uncertain else None,
            )
        elif policy_tools.execution_uncertain:
            detail = (
                record.error if record is not None and record.error else None
            ) or "robot execution state became uncertain"
            self._halt(state, "execution_state_unknown", detail=detail)

    @staticmethod
    def _record_cell_if_new(
        state: _SolveState,
        policy_tools: CodexLentoCodePolicyTools,
        *,
        assistant_text: str | None = None,
    ) -> Any:
        record = policy_tools.last_cell_record
        if record is None or any(
            existing is record for existing in state.history.cells
        ):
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
        self, state: _SolveState, policy_tools: CodexLentoCodePolicyTools
    ) -> PlannerResult:
        if state.finish_result is None and policy_tools.finish_result is not None:
            state.finish_result = dict(policy_tools.finish_result)
        if policy_tools.execution_uncertain:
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
            "backend": "codex_lento",
            "model": self.runtime.model_name,
            "turns": state.turn,
            "turns_used": state.history.cell_count,
            "cells_executed": state.history.cell_count,
            "tool_calls": state.history.cell_count,
            "act_calls": state.history.total_act_calls,
            "requests": state.requests,
            "total_input_tokens": state.input_tokens,
            "total_cached_input_tokens": state.cached_input_tokens,
            "total_output_tokens": state.output_tokens,
            "input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "output_tokens": state.output_tokens,
            "reasoning_output_tokens": state.reasoning_output_tokens,
            "usage_observed": state.usage_observed,
            "retries_used": state.retries_used,
            "elapsed_s": round(time.monotonic() - state.started, 4),
            **self.runtime.extra_stats(),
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
        policy_tools: CodexLentoCodePolicyTools,
        dashboard_interaction: DashboardInteractionPort | None,
    ) -> bool:
        cleanup_error: str | None = None
        cleanup_external_cancel = False
        state.gate.abort_accepted_capture()

        try:
            await cancel_and_wait(policy_tools.cancel_active_and_wait)
        except asyncio.CancelledError:
            state.cleanup_complete = False
            cleanup_error = "policy tools drain cancelled"
            cleanup_external_cancel = True
        except Exception as exc:
            logger.warning("Codex Lento policy tools drain failed: %s", exc)
            state.cleanup_complete = False
            cleanup_error = f"{type(exc).__name__}: {exc}"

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

        close_task = asyncio.create_task(self.runtime.aclose())
        try:
            await _wait_for_cleanup(close_task)
        except asyncio.CancelledError:
            cleanup_external_cancel = True
        except Exception as exc:
            logger.warning("Codex Lento runtime aclose() failed: %s", exc)
            state.cleanup_complete = False
            cleanup_error = cleanup_error or f"{type(exc).__name__}: {exc}"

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
        return cleanup_external_cancel

    async def _solve(
        self,
        *,
        prompt: str,
        policy_tools: CodexLentoCodePolicyTools,
        max_turns: int,
        system_prompt: str,
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
        cancellation: PlannerCancellation,
        cancel_controller: PlannerCancelController | None = None,
    ) -> PlannerResult:
        state = self._prepare_solve(
            policy_tools=policy_tools, system_prompt=system_prompt
        )
        controller = (
            cancel_controller
            if cancel_controller is not None
            else PlannerCancelController()
        )

        def _trigger_cancel() -> None:
            state.stop_event.set()
            self.runtime.cancel()
            controller.cancel_internal("cancelled")

        def _trigger_cancel_all() -> None:
            state.stop_event.set()
            cancellation.cancel()
            controller.cancel_internal("cancelled")

        async def _run_body() -> None:
            while not state.done:
                if state.stop_event.is_set() or cancellation.requested:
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
                _, wall_detail = state.budget.compute_attempt_timeout_s(
                    turn=state.turn, attempt_index=1
                )
                if wall_detail is not None:
                    self._halt(state, "wall_budget_exhausted", detail=wall_detail)
                    break

                if policy_tools.execution_uncertain:
                    self._halt(
                        state,
                        "execution_state_unknown",
                        detail="robot execution state became uncertain",
                    )
                    break
                if state.stop_event.is_set() or cancellation.requested:
                    self._halt(state, "cancelled", detail="cancelled")
                    break

                snapshot = await self._collect_observation(state, policy_tools)
                if snapshot is None:
                    break
                turn_result = await self._run_submission_turn(
                    state,
                    policy_tools,
                    prompt,
                    snapshot,
                    max_turns,
                    cancel_controller=controller,
                )
                if turn_result is None:
                    if state.done:
                        break
                    continue
                await self._execute_accepted_cell(state, policy_tools, turn_result)

        external_cancel = False
        q_stop = q_thread = d_stop = d_thread = None
        try:
            if input_queue is not None:
                q_stop, q_thread = _start_input_queue_watcher(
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
                d_stop, d_thread = _start_dashboard_interaction_watcher(
                    dashboard_interaction,
                    stop_event=state.stop_event,
                    on_cancel=_trigger_cancel_all,
                    on_interrupt_claimed=lambda: setattr(
                        state, "interrupt_claimed", True
                    ),
                )
            with cancellation.bind(_trigger_cancel):
                policy_tools.set_tool_budget(max_turns)
                await controller.run(_run_body())
        except InternalCancelError:
            if not state.done:
                self._halt(state, "cancelled", detail="cancelled")
        except asyncio.CancelledError:
            external_cancel = True
            if not state.done:
                self._halt(state, "cancelled", detail="cancelled")
        finally:
            _stop_watcher(q_stop, q_thread)
            _stop_watcher(d_stop, d_thread)
            if await self._cleanup_solve(state, policy_tools, dashboard_interaction):
                external_cancel = True

        if external_cancel:
            raise asyncio.CancelledError
        return self._finalize_result(state, policy_tools)
