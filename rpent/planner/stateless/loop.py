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

"""Stateless code-policy execution loop: submits one Python cell per turn, then executes it."""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from uuid import uuid4

from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort
from rpent.planner.base import Planner, PlannerCancellation, PlannerResult
from rpent.planner.stateless.contracts import (
    DEFAULT_MAX_INPUT_TOKENS,
    BackendTurnResult,
    InputTokenBudgetExceeded,
    StatelessBackend,
    StatelessLimits,
    TurnImage,
    check_input_budget,
)
from rpent.planner.stateless.history import build_turn_context, render_full_feedback
from rpent.planner.stateless.observation import (
    extract_observation,
    load_latest_state_observation,
)
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.planner.stateless.retry import (
    RetryBudget,
    TurnRequest,
    TurnSubmission,
    retry_backoff_seconds,
    submit_turn_with_retries,
)
from rpent.planner.stop import normalize_stop_info
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.model_settings import ModelRequestOverrides

logger = get_logger("stateless")


@runtime_checkable
class _CaptureAttachable(Protocol):
    """Optional backend capability for recording model-level trajectory capture."""

    def attach_capture(self, state: Any | None, conversation_id: str) -> None: ...


_STATELESS_STOP_CATEGORIES: dict[str, str] = {
    "finish": "finish",
    "finish_requested": "finish",
    "native_task_success": "finish",
    "cell_budget": "budget",
    "environment_terminal": "budget",
    "response_truncated": "budget",
    "step_budget": "budget",
    "token_window_exceeded": "budget",
    "wall_budget_exhausted": "timeout",
    "retry_wall_budget_exhausted": "error",
    "model_returned_without_code": "completed",
    "cancelled": "cancelled",
    "interrupted": "cancelled",
    "host_error": "error",
    "execution_state_unknown": "error",
}
_EXEC_RECORD_KEYS = (
    "cell_id",
    "stop_reason",
    "primitive_call_count",
    "exception",
    "interrupted",
    "timed_out",
    "namespace_reset",
    "elapsed_s",
)


def _build_stateless_stop_info(run: _LoopRunState) -> dict[str, Any]:
    """Build a normalized ``stop_info`` payload preserving raw stateless reasons."""
    stop_reason = run.stop_reason
    finish_accepted = (
        isinstance(run.finish_result, Mapping)
        and run.finish_result.get("_finish") is True
    )
    category = _STATELESS_STOP_CATEGORIES.get(stop_reason) if stop_reason else None
    if stop_reason == "model_returned_without_code" and run.error is not None:
        category = "error"
    elif category is None and finish_accepted and run.error is None:
        category = "finish"

    raw: dict[str, Any] = {
        "execution_certain": bool(
            run.execution_certain and stop_reason != "execution_state_unknown"
        ),
        "result_delivery_complete": (
            stop_reason
            not in {
                "host_error",
                "execution_state_unknown",
                "retry_wall_budget_exhausted",
            }
            and not run.process_interrupted
        ),
        "cleanup_complete": bool(run.cleanup_complete),
        "allow_new_session": False,
        "process_interrupted": bool(run.process_interrupted),
    }
    if stop_reason:
        raw["reason"] = stop_reason
    if category is not None:
        raw["category"] = category
    return normalize_stop_info(
        raw, reason=stop_reason, error=run.error, finish_accepted=finish_accepted
    )


def _classify_cell_stop_reason(
    cell_result: Mapping[str, Any], finish_result: Mapping[str, Any] | None
) -> str:
    if finish_result is not None:
        return str(finish_result.get("stop_reason") or "finish_requested")
    if cell_result.get("timed_out"):
        return "python_timeout"
    if cell_result.get("interrupted"):
        return "worker_interrupted"
    if cell_result.get("act_call_limit_reached"):
        return "act_call_limit"
    if cell_result.get("exception") is not None:
        return "python_exception"
    return "cell_complete"


def _submission_usage_dict(
    sub: TurnSubmission, estimated_tokens: int, *, include_observed: bool
) -> dict[str, Any]:
    meta = sub.turn_result.metadata
    usage: dict[str, Any] = {
        "input_tokens": sub.input_tokens,
        "cached_input_tokens": sub.cached_input_tokens,
        "output_tokens": sub.output_tokens,
        "reasoning_output_tokens": sub.reasoning_output_tokens,
        "requests": sub.requests,
        "estimated_input_tokens": estimated_tokens,
    }
    if include_observed:
        usage["usage_observed"] = bool(
            meta.get("usage_observed")
            or sub.requests > 0
            or sub.input_tokens > 0
            or sub.output_tokens > 0
        )
        if meta.get("usage_detail"):
            usage["detail"] = meta["usage_detail"]
    return usage


@dataclass
class _LoopRunState:
    """Episode invariants, counters, and termination flags owned by one ``solve`` run."""

    toolkit: StatelessCodePolicyTools
    limits: StatelessLimits
    system_prompt: str
    user_message: str
    max_turns: int
    budget: RetryBudget
    cell_records: list[dict[str, Any]] = field(default_factory=list)
    transcript_messages: list[dict[str, Any]] = field(default_factory=list)
    finish_result: dict[str, Any] | None = None
    stop_reason: str | None = None
    stop_detail: str | None = None
    error: str | None = None
    error_preceded_cancel: bool = False
    execution_certain: bool = True
    process_interrupted: bool = False
    cleanup_complete: bool = True
    turns_used: int = 0
    cells_executed: int = 0
    total_tool_calls: int = 0
    total_input_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_output_tokens: int = 0
    total_requests: int = 0
    total_transient_retries: int = 0
    total_capacity_fast_retries: int = 0

    def _add_submission_usage(self, sub: TurnSubmission) -> None:
        self.turns_used += 1
        self.total_input_tokens += sub.input_tokens
        self.total_cached_input_tokens += sub.cached_input_tokens
        self.total_output_tokens += sub.output_tokens
        self.total_reasoning_output_tokens += sub.reasoning_output_tokens
        self.total_requests += sub.requests

    def _append_detail(self, msg: str) -> None:
        self.stop_detail = f"{self.stop_detail}; {msg}" if self.stop_detail else msg


@dataclass
class _TurnContext:
    """Per-turn observation, request, and submission state."""

    turn: int
    user_text: str
    turn_images: list[TurnImage]
    turn_started: float
    estimated_tokens: int = 0
    submission: TurnSubmission | None = None


class StatelessCodeLoop(Planner):
    """Submit-then-execute stateless Python planner.

    Each turn submits fresh context to ``backend`` to accept at most one
    validated ``python(code=...)`` cell, then executes that accepted cell in
    ``StatelessCodePolicyTools``' persistent worker outside the model turn.
    """

    _watcher_join_timeout_s: float = 1.0

    def __init__(
        self,
        *,
        backend: StatelessBackend,
        output_dir: str | Path,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        turn_timeout_s: float | None = None,
        wall_timeout_s: float | None = None,
        dashboard_events: DashboardEventSink | None = None,
        no_images: bool = False,
        python_tool_format_prompt: bool = False,
        include_image_pixel_source: bool = False,
    ) -> None:
        self.backend = backend
        self.output_dir = Path(output_dir) / "stateless"
        self.max_input_tokens = max_input_tokens
        self.turn_timeout_s = turn_timeout_s
        self.wall_timeout_s = wall_timeout_s
        self.dashboard_events = dashboard_events or NullDashboardEventSink()
        self.no_images = no_images
        self.python_tool_format_prompt = python_tool_format_prompt
        self.include_image_pixel_source = include_image_pixel_source

    def _retry_backoff_seconds(self, retry_index: int = 0) -> float:
        return retry_backoff_seconds(retry_index)

    def _write_budget_exceeded_turn(
        self, ctx: _TurnContext, exc: InputTokenBudgetExceeded
    ) -> None:
        payload: dict[str, Any] = {
            "planner_turn": ctx.turn,
            "request_text": ctx.user_text,
            "images": [{"label": img.label, **img.meta} for img in ctx.turn_images],
            "estimated_input_tokens": exc.estimated_tokens,
            "max_input_tokens": exc.limit,
            "code": None,
            "usage": {},
        }
        if (sub := ctx.submission) is not None:
            if sub.requests > 0 or sub.input_tokens > 0 or sub.output_tokens > 0:
                payload["usage"] = _submission_usage_dict(
                    sub, exc.estimated_tokens, include_observed=False
                )
            if sub.turn_result.submission_attempts:
                payload["submission_attempts"] = sub.turn_result.submission_attempts
            payload.update(
                transient_retries=sub.retries_used,
                turn_attempts=sub.attempts,
            )
        payload.update(
            stop_reason="token_window_exceeded",
            stop_detail=str(exc),
            error=None,
            elapsed_s=round(time.monotonic() - ctx.turn_started, 4),
        )
        self._write_turn_artifact(turn=ctx.turn, payload=payload)

    def _observe_turn(
        self, run: _LoopRunState
    ) -> tuple[dict[str, Any], list[TurnImage]] | None:
        toolkit = run.toolkit
        if not toolkit.has_underlying_tool("observe"):
            return load_latest_state_observation(
                toolkit,
                user_message=run.user_message,
                no_images=self.no_images,
                include_pixel_source=self.include_image_pixel_source,
            )
        obs = toolkit.execute_host_tool("observe", {})
        if obs.execution_uncertain:
            run.execution_certain = False
        if run.budget.stop_event.is_set() or (
            isinstance(obs.data, Mapping) and obs.data.get("code") == "tool_cancelled"
        ):
            run.stop_reason = "cancelled"
            return None
        if obs.is_error:
            run.stop_reason = "host_error"
            run.error = f"observe failed: {obs.data.get('error')}"
            run.error_preceded_cancel = True
            return None
        if isinstance(obs.data, Mapping) and obs.data.get("_finish") is True:
            run.finish_result = dict(obs.data)
            run.stop_reason = str(run.finish_result.get("stop_reason") or "finish")
            if run.stop_reason == "execution_state_unknown":
                run.error_preceded_cancel = True
            return None
        return extract_observation(
            obs,
            no_images=self.no_images,
            include_pixel_source=self.include_image_pixel_source,
        )

    def _handle_non_code_outcome(
        self,
        run: _LoopRunState,
        sub: TurnSubmission,
        record_turn: Callable[..., None],
    ) -> bool:
        """Record terminal non-code submission outcomes; return True when the loop must stop."""
        tr = sub.turn_result
        meta = tr.metadata
        cancelled = sub.cancelled_at_attempt
        failed_before_cancel = not cancelled and (
            tr.status == "error"
            or (
                tr.code is None
                and tr.error is not None
                and meta.get("no_code_reason") != "response_truncated"
            )
        )
        extra: dict[str, Any] = {"code": None}
        if tr.status == "cancelled" or (
            run.budget.stop_event.is_set() and not failed_before_cancel
        ):
            run.stop_reason = "cancelled"
            if tr.error and tr.error != "cancelled":
                run.stop_detail = tr.error
            extra["error"] = tr.error
        elif sub.wall_exhausted_detail is not None:
            run.stop_detail = sub.wall_exhausted_detail
            if sub.retry_blocked_by_wall:
                run.stop_reason = "retry_wall_budget_exhausted"
                run.error = tr.error or "backend submission failed"
                if not cancelled:
                    run.error_preceded_cancel = True
            else:
                run.stop_reason = "wall_budget_exhausted"
                run.error = tr.error if tr.status == "error" and sub.attempts else None
            extra["error"] = run.error
        elif tr.status == "error":
            run.stop_reason = "host_error"
            if sub.exhausted_detail is not None:
                run.stop_detail = sub.exhausted_detail
            run.error = tr.error or "backend submission failed"
            if not cancelled:
                run.error_preceded_cancel = True
            extra.update(
                code=tr.code,
                accepted_cell=tr.accepted_cell,
                tool_call_id=tr.tool_call_id,
                error=run.error,
            )
        elif tr.code is None:
            if meta.get("no_code_reason") == "response_truncated":
                run.stop_reason, run.stop_detail, run.error = (
                    "response_truncated",
                    tr.error,
                    tr.error,
                )
            else:
                run.stop_reason, run.stop_detail = (
                    "model_returned_without_code",
                    tr.error,
                )
                if tr.error is not None:
                    run.error = tr.error
                    if not cancelled:
                        run.error_preceded_cancel = True
            extra.update(assistant_text=tr.assistant_text, error=tr.error)
        else:
            return False

        record_turn(stop_reason=run.stop_reason, stop_detail=run.stop_detail, **extra)
        return True

    def _run_cell_in_sandbox(
        self, toolkit: StatelessCodePolicyTools, turn_result: BackendTurnResult
    ) -> tuple[ToolResult, float, str | None]:
        """Run the accepted cell; also return any trajectory feedback failure."""
        assert turn_result.code is not None
        self.dashboard_events.emit(
            TranscriptEvent(
                {
                    "type": "tool_call",
                    "tool": "python",
                    "args": {"code": turn_result.code},
                }
            )
        )
        capture = turn_result.accepted_tool_capture
        exec_started = time.monotonic()
        with capture.bind() if capture is not None else contextlib.nullcontext():
            exec_result = toolkit.execute_tool("python", {"code": turn_result.code})
        exec_elapsed = time.monotonic() - exec_started
        feedback_error = None
        if capture is not None:
            from rpent.session.planner_capture import sdk_payload

            # The cell already ran: a capture failure must not drop its record.
            try:
                capture.state.update_tool_call(
                    capture.tool_call_id,
                    feedback=sdk_payload(
                        "rpent.stateless_cell_feedback",
                        {
                            "submission": turn_result.accepted_cell,
                            "result": exec_result.to_dict(),
                        },
                    ),
                    missing={"feedback": None},
                )
            except Exception as exc:
                logger.exception("Failed to record cell feedback in the trajectory")
                feedback_error = (
                    f"trajectory feedback failed: {type(exc).__name__}: {exc}"
                )
        return exec_result, exec_elapsed, feedback_error

    def _execute_cell_and_record(
        self,
        run: _LoopRunState,
        ctx: _TurnContext,
        record_turn: Callable[..., None],
    ) -> bool:
        """Execute one accepted cell, emit events/artifacts, and return True if loop ends."""
        assert ctx.submission is not None
        tr = ctx.submission.turn_result
        assert tr.code is not None
        code, toolkit, stop_event = tr.code, run.toolkit, run.budget.stop_event

        exec_result, exec_elapsed, feedback_error = self._run_cell_in_sandbox(
            toolkit, tr
        )
        if exec_result.execution_uncertain:
            run.execution_certain = False

        if (
            isinstance(exec_result.data, Mapping)
            and exec_result.data.get("code") == "tool_cancelled"
        ):
            run.stop_reason = "cancelled"
            run.process_interrupted = True
            record_turn(
                code=code,
                accepted_cell=tr.accepted_cell,
                tool_call_id=tr.tool_call_id,
                submission_elapsed_s=round(tr.elapsed_s, 4),
                execution=None,
                stop_reason=run.stop_reason,
                error=exec_result.data.get("error"),
            )
            return True

        cell_meta = toolkit.last_cell_result or dict(exec_result.data)
        cell_calls = toolkit.last_cell_calls
        host_error = (
            str(exec_result.data.get("error") or "host cell execution error")
            if exec_result.is_error
            else feedback_error
        )
        verdict = None if host_error is not None else toolkit.finish_result
        if (
            host_error is None
            and verdict is None
            and exec_result.data.get("_finish") is True
        ):
            verdict = dict(exec_result.data)
        cell_exc = cell_meta.get("exception")
        cancelled_mid_cell = stop_event.is_set() or (
            bool(cell_meta.get("interrupted", False))
            and not bool(cell_meta.get("timed_out", False))
            and isinstance(cell_exc, Mapping)
            and cell_exc.get("type") == "InterruptedError"
        )
        if cancelled_mid_cell:
            verdict = None

        run.cells_executed += 1
        run.total_tool_calls += len(cell_calls)
        cell_id = (tr.accepted_cell or {}).get("cell_id") or (
            f"cell_{cell_meta.get('cell', run.cells_executed):06d}"
        )
        cell_stop = (
            "host_error"
            if host_error is not None
            else "cancelled"
            if stop_event.is_set()
            else _classify_cell_stop_reason(cell_meta, verdict)
        )
        cell_record = {
            "cell_id": cell_id,
            "cell": int(cell_meta.get("cell", run.cells_executed)),
            "planner_turn": ctx.turn,
            "code": code,
            "exception": cell_exc,
            "interrupted": bool(cell_meta.get("interrupted", False)),
            "timed_out": bool(cell_meta.get("timed_out", False)),
            "namespace_reset": bool(cell_meta.get("namespace_reset", False)),
            "stop_reason": cell_stop,
            "primitive_call_count": len(cell_calls),
            "elapsed_s": round(float(cell_meta.get("elapsed_s", exec_elapsed)), 4),
            "calls": cell_calls,
        }
        run.cell_records.append(cell_record)
        self._emit_cell_result(
            run,
            ctx,
            cell_record,
            record_turn,
            finished=verdict is not None,
            host_error=host_error,
        )

        if host_error is not None:
            run.stop_reason, run.error = "host_error", host_error
            run.finish_result, run.error_preceded_cancel = None, True
            return True
        if cancelled_mid_cell or stop_event.is_set():
            run.stop_reason, run.finish_result = "cancelled", None
            run.process_interrupted = True
            return True
        if verdict is not None:
            run.finish_result = verdict
            run.stop_reason = str(verdict.get("stop_reason") or "finish")
            if run.stop_reason == "execution_state_unknown":
                run.error_preceded_cancel = True
            return True
        if run.cells_executed >= run.max_turns:
            run.stop_reason = "cell_budget"
            return True
        return False

    def _emit_cell_result(
        self,
        run: _LoopRunState,
        ctx: _TurnContext,
        cell_record: dict[str, Any],
        record_turn: Callable[..., None],
        *,
        finished: bool,
        host_error: str | None = None,
    ) -> None:
        assert ctx.submission is not None
        tr = ctx.submission.turn_result
        summary = {
            "cell_id": cell_record["cell_id"],
            "stop_reason": cell_record["stop_reason"],
            "primitive_call_count": cell_record["primitive_call_count"],
            "exception": cell_record["exception"],
            "finished": finished,
        }
        self.dashboard_events.emit(
            TranscriptEvent(
                {"type": "tool_result", "tool": "python", "result": summary}
            )
        )
        self.dashboard_events.emit(
            UsageEvent(
                inp=run.total_input_tokens,
                out=run.total_output_tokens,
                tool_calls=run.total_tool_calls,
            )
        )
        run.transcript_messages.append(
            {
                "role": "assistant",
                "turn": ctx.turn,
                "tool": "python",
                "tool_call_id": tr.tool_call_id,
                "code": cell_record["code"],
                "cell_result": summary,
            }
        )
        record_turn(
            code=cell_record["code"],
            accepted_cell=tr.accepted_cell,
            tool_call_id=tr.tool_call_id,
            submission_elapsed_s=round(tr.elapsed_s, 4),
            execution={k: cell_record[k] for k in _EXEC_RECORD_KEYS},
            stop_reason="host_error" if host_error is not None else None,
            error=host_error,
        )

    def _make_turn_recorder(
        self, run: _LoopRunState, ctx: _TurnContext
    ) -> Callable[..., None]:
        assert ctx.submission is not None
        sub = ctx.submission
        tr = sub.turn_result
        turn_usage = _submission_usage_dict(
            sub, ctx.estimated_tokens, include_observed=True
        )

        def _record_turn(**extra: Any) -> None:
            saved = tr.metadata.get("input_images")
            images = (
                [dict(item) for item in saved if isinstance(item, Mapping)]
                if isinstance(saved, list) and len(saved) == len(ctx.turn_images)
                else [{"label": img.label, **img.meta} for img in ctx.turn_images]
            )
            payload: dict[str, Any] = {
                "planner_turn": ctx.turn,
                "request_text": ctx.user_text,
                "images": images,
                "usage": turn_usage,
                "submission_attempts": tr.submission_attempts,
                "transient_retries": sub.retries_used,
                "turn_attempts": sub.attempts,
            }
            for key in ("reasoning", "thread_id", "turn_id"):
                if tr.metadata.get(key):
                    payload[key] = tr.metadata[key]
            payload.update(extra)
            payload["elapsed_s"] = round(time.monotonic() - ctx.turn_started, 4)
            self._write_turn_artifact(turn=ctx.turn, payload=payload)

        return _record_turn

    def _run_turn(self, run: _LoopRunState, turn: int) -> bool:
        """Execute one stateless observe -> submit -> run-cell turn; return True to stop."""
        stop_event = run.budget.stop_event
        if stop_event.is_set():
            run.stop_reason = "cancelled"
            return True

        remaining_wall = run.budget.remaining_wall_s()
        if (
            remaining_wall is not None
            and remaining_wall <= run.budget.min_attempt_budget_s
        ):
            assert self.wall_timeout_s is not None
            run.stop_reason = "wall_budget_exhausted"
            run.stop_detail = (
                f"episode wall budget {self.wall_timeout_s:g}s exhausted "
                f"before turn {turn} (remaining={max(0.0, remaining_wall):.1f}s)"
            )
            logger.warning("Stateless loop stopping cleanly: %s", run.stop_detail)
            return True

        turn_started = time.monotonic()
        observed = self._observe_turn(run)
        if observed is None:
            return True
        obs_state, turn_images = observed
        if stop_event.is_set():
            run.stop_reason = "cancelled"
            return True

        context = build_turn_context(
            state=obs_state,
            limits=run.limits,
            namespace_epoch=run.toolkit.namespace_epoch,
            cell_records=run.cell_records,
        )
        user_text = render_full_feedback(context)
        ctx = _TurnContext(turn, user_text, turn_images, turn_started)
        try:
            ctx.estimated_tokens = check_input_budget(
                self.max_input_tokens,
                run.system_prompt,
                user_text,
                *(img.label for img in turn_images),
            )
        except InputTokenBudgetExceeded as exc:
            run.stop_reason, run.stop_detail = "token_window_exceeded", str(exc)
            self._write_budget_exceeded_turn(ctx, exc)
            return True

        if stop_event.is_set():
            run.stop_reason = "cancelled"
            return True

        sub = submit_turn_with_retries(
            self.backend,
            run.budget,
            TurnRequest(
                turn, run.cells_executed, run.system_prompt, user_text, turn_images
            ),
        )
        ctx.submission = sub
        run.total_transient_retries += sub.retries_used
        run.total_capacity_fast_retries += sub.capacity_retries_used
        if sub.fatal_error is not None:
            run.error_preceded_cancel = True
            raise sub.fatal_error
        if sub.budget_exceeded is not None:
            run._add_submission_usage(sub)
            run.stop_reason, run.stop_detail = (
                "token_window_exceeded",
                str(sub.budget_exceeded),
            )
            self._write_budget_exceeded_turn(ctx, sub.budget_exceeded)
            return True

        run._add_submission_usage(sub)
        record_turn = self._make_turn_recorder(run, ctx)
        if self._handle_non_code_outcome(run, sub, record_turn):
            return True
        return self._execute_cell_and_record(run, ctx, record_turn)

    def _finalize_run(
        self,
        run: _LoopRunState,
        *,
        watcher_thread: threading.Thread | None,
        watcher_done: threading.Event,
        watcher_errors: list[Exception],
    ) -> PlannerResult:
        watcher_done.set()
        if watcher_thread is not None:
            watcher_thread.join(timeout=self._watcher_join_timeout_s)
            if watcher_thread.is_alive():
                run.cleanup_complete = False
                msg = f"interrupt watcher did not finish within {self._watcher_join_timeout_s:g}s"
                run._append_detail(msg)
                logger.warning("Stateless %s", msg)
        for watcher_exc in watcher_errors:
            run.cleanup_complete = False
            run._append_detail(f"{type(watcher_exc).__name__}: {watcher_exc}")
        try:
            self.backend.close()
        except Exception:
            run.cleanup_complete = False
            logger.exception("Failed to close stateless backend")

        if run.budget.stop_event.is_set() and not run.error_preceded_cancel:
            if run.error is not None:
                run._append_detail(run.error)
                run.error = None
            run.stop_reason, run.finish_result, run.process_interrupted = (
                "cancelled",
                None,
                True,
            )
        elif run.stop_reason == "cancelled":
            run.finish_result, run.process_interrupted = None, True

        stop_info = _build_stateless_stop_info(run)
        self._write_report(run, stop_info)
        stats: dict[str, Any] = {
            "total_input_tokens": run.total_input_tokens,
            "total_cached_input_tokens": run.total_cached_input_tokens,
            "total_output_tokens": run.total_output_tokens,
            "total_reasoning_output_tokens": run.total_reasoning_output_tokens,
            "turns_used": run.turns_used,
            "cells_executed": run.cells_executed,
            "tool_calls": run.total_tool_calls,
            "requests": run.total_requests,
            "transient_retries": run.total_transient_retries,
            **(
                {"capacity_fast_retries": run.total_capacity_fast_retries}
                if self.backend.transport_name == "codex"
                else {}
            ),
            "stop_reason": run.stop_reason,
        }
        if run.stop_reason == "cancelled" and run.stop_detail is not None:
            stats["stop_detail"] = run.stop_detail
        return PlannerResult(
            finish_result=run.finish_result,
            messages=run.transcript_messages,
            stats=stats,
            error=run.error,
            stop_reason=run.stop_reason,
            stop_info=stop_info,
        )

    def _write_report(self, run: _LoopRunState, stop_info: dict[str, Any]) -> None:
        report = {
            "stop_reason": run.stop_reason,
            "stop_info": stop_info,
            "stop_detail": run.stop_detail,
            "cells": run.cells_executed,
            "turns": run.turns_used,
            "calls": run.total_tool_calls,
            "tokens": {
                "input": run.total_input_tokens,
                "cached_input": run.total_cached_input_tokens,
                "output": run.total_output_tokens,
                "reasoning_output": run.total_reasoning_output_tokens,
            },
            "requests": run.total_requests,
            "transient_retries": run.total_transient_retries,
            **(
                {"capacity_fast_retries": run.total_capacity_fast_retries}
                if self.backend.transport_name == "codex"
                else {}
            ),
            "wall_timeout_s": self.wall_timeout_s,
            "elapsed_s": round(time.monotonic() - run.budget.started, 4),
            "finish_result": run.finish_result,
            "error": run.error,
            "backend": self.backend.transport_name,
            "model": self.backend.model_name,
        }
        (self.output_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
    ) -> PlannerResult:
        if not isinstance(toolkit, StatelessCodePolicyTools):
            raise TypeError(
                "StatelessCodeLoop requires a StatelessCodePolicyTools toolkit "
                "(use --policy-mode stateless)"
            )
        if max_turns < 1:
            raise ValueError("max_turns must be positive")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        limits = StatelessLimits(toolkit.timeout_s, toolkit.max_calls, max_turns)
        effective_system_prompt = adapt_stateless_system_prompt(
            system_prompt,
            transport=self.backend.transport_name,
            python_tool_format=self.python_tool_format_prompt,
        )
        (self.output_dir / "system_prompt.txt").write_text(
            effective_system_prompt, encoding="utf-8"
        )
        if isinstance(self.backend, _CaptureAttachable):
            try:
                capture_state = toolkit.state
            except RuntimeError:
                capture_state = None
            self.backend.attach_capture(capture_state, uuid4().hex)

        stop_event, watcher_done = threading.Event(), threading.Event()
        watcher_errors: list[Exception] = []

        def _trigger_cancel() -> None:
            stop_event.set()
            for action, label in (
                (self.backend.cancel, "stateless backend"),
                (toolkit.cancel_active_and_wait, "active toolkit operation"),
            ):
                try:
                    action()
                except Exception as exc:
                    watcher_errors.append(exc)
                    logger.exception("Failed to cancel %s", label)

        run = _LoopRunState(
            toolkit=toolkit,
            limits=limits,
            system_prompt=effective_system_prompt,
            user_message=user_message,
            max_turns=max_turns,
            budget=RetryBudget(
                turn_timeout_s=self.turn_timeout_s,
                wall_timeout_s=self.wall_timeout_s,
                started=time.monotonic(),
                stop_event=stop_event,
                backoff_fn=self._retry_backoff_seconds,
            ),
        )
        cancel_scope = contextlib.ExitStack()
        watcher_thread: threading.Thread | None = None
        try:
            if cancellation is not None and cancel_scope.enter_context(
                cancellation.bind(_trigger_cancel)
            ):
                stop_event.set()
            watcher_thread = self._start_interrupt_watcher(
                watcher_done=watcher_done,
                on_cancel=_trigger_cancel,
                input_queue=input_queue,
                dashboard_interaction=dashboard_interaction,
            )
            for turn in range(1, max_turns + 1):
                if self._run_turn(run, turn):
                    break
            else:
                if run.stop_reason is None:
                    run.stop_reason = "cell_budget"
        except KeyboardInterrupt:
            run.stop_reason, run.process_interrupted = "cancelled", True
            raise
        except Exception as exc:
            exc_detail = f"{type(exc).__name__}: {exc}"
            if stop_event.is_set() and not run.error_preceded_cancel:
                run.stop_reason = "cancelled"
                run._append_detail(exc_detail)
                logger.info(
                    "Stateless code loop interrupted after host cancellation: %s",
                    exc_detail,
                )
            else:
                run.error_preceded_cancel = True
                run.stop_reason, run.error = "host_error", exc_detail
                logger.exception("Stateless code loop failed")
        finally:
            cancel_scope.close()
            result = self._finalize_run(
                run,
                watcher_thread=watcher_thread,
                watcher_done=watcher_done,
                watcher_errors=watcher_errors,
            )
        return result

    def _write_turn_artifact(self, *, turn: int, payload: dict[str, Any]) -> None:
        (self.output_dir / f"turn_{turn:04d}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def _start_interrupt_watcher(
        self,
        *,
        watcher_done: threading.Event,
        on_cancel: Callable[[], None],
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
    ) -> threading.Thread | None:
        if input_queue is None and dashboard_interaction is None:
            return None

        def _watch() -> None:
            while not watcher_done.wait(0.1):
                if input_queue is not None:
                    try:
                        item = input_queue.get_nowait()
                    except queue.Empty:
                        item = "keep_going"
                    if item is None:
                        on_cancel()
                        return
                if dashboard_interaction is not None and (
                    dashboard_interaction.task_replacement_requested
                    or dashboard_interaction.task_finalization_cancelled
                ):
                    on_cancel()
                    return

        thread = threading.Thread(
            target=_watch, name="stateless-interrupt-watcher", daemon=True
        )
        thread.start()
        return thread


def _positive_seconds(name: str, value: float | str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return seconds


def build_stateless_planner(
    planner_type: str,
    *,
    output_dir: str | Path,
    base_url: str | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
    context_window: int | None = None,
    planner_timeout_s: int | None = None,
    reasoning_effort: str = "none",
    dashboard_events: DashboardEventSink,
    no_images: bool = False,
    model_overrides: ModelRequestOverrides | None = None,
) -> StatelessCodeLoop:
    """Construct a ``StatelessCodeLoop`` with the selected API or Codex backend."""
    if planner_type not in ("api", "codex"):
        raise ValueError(
            f"--policy-mode stateless requires --planner {{api,codex}}, "
            f"got {planner_type!r}"
        )

    from rpent.planner import base as planner_base

    wall_timeout_s = (
        None
        if planner_timeout_s is None
        else _positive_seconds("--planner-timeout-s", planner_timeout_s)
    )
    stateless_dir = Path(output_dir) / "stateless"
    backend: StatelessBackend
    if planner_type == "api":
        from rpent.planner.stateless.backends.api import ApiStatelessBackend

        turn_timeout_s = _positive_seconds(
            "CELL_TIMEOUT_S", os.environ.get("CELL_TIMEOUT_S", "600")
        )
        if max_tokens <= 0:
            raise ValueError(
                f"--max-tokens must be a positive integer, got {max_tokens}"
            )
        max_input_tokens = (
            DEFAULT_MAX_INPUT_TOKENS if context_window is None else context_window
        )
        backend = ApiStatelessBackend(
            model=planner_base.build_api_model(model, base_url),
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            max_input_tokens=max_input_tokens,
            timeout_s=turn_timeout_s,
            no_images=no_images,
            model_overrides=model_overrides,
            output_dir=stateless_dir,
        )
        python_tool_format_prompt = backend.resolved_request.python_tool_format_prompt
        logger.info(
            "stateless API tool_choice=%s", backend.resolved_request.tool_choice
        )
    else:
        if context_window is not None:
            raise ValueError(
                "--context-window applies to the 'api' planner only; "
                "codex uses its own context configuration instead"
            )
        from rpent.planner.stateless.backends.codex import CodexStatelessBackend

        turn_timeout_s = _positive_seconds(
            "CODEX_TIMEOUT_S", os.environ.get("CODEX_TIMEOUT_S", "1800")
        )
        max_input_tokens = DEFAULT_MAX_INPUT_TOKENS
        backend = CodexStatelessBackend(
            model=model,
            reasoning_effort=reasoning_effort,
            base_url=base_url,
            timeout_s=turn_timeout_s,
            sandbox="read-only",
            no_images=no_images,
            output_dir=stateless_dir,
        )
        python_tool_format_prompt = False

    return StatelessCodeLoop(
        backend=backend,
        output_dir=output_dir,
        max_input_tokens=max_input_tokens,
        turn_timeout_s=turn_timeout_s,
        wall_timeout_s=wall_timeout_s,
        dashboard_events=dashboard_events,
        no_images=no_images,
        python_tool_format_prompt=python_tool_format_prompt,
        include_image_pixel_source=(planner_type == "codex"),
    )
