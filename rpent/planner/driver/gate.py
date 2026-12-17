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

"""Tool-call gate and single-cell submission validation."""

from __future__ import annotations

import threading
from copy import deepcopy
from typing import Any

from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.context.strategy import ContextStrategy, Decision, TurnContext
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ToolCallPart,
    ToolCallRecord,
    ToolResultPart,
)

DEFAULT_MAX_SUBMISSION_RETRIES = 3
_FINISHED_ERROR = "Task already finished; no further python cells allowed"

PYTHON_TOOL_DESCRIPTION = (
    "Submit exactly one complete Python cell. This only validates and queues "
    "code; accepted is NOT an execution result. The host ends this model turn, "
    "then executes the cell. Results and current images arrive in the next "
    "decision. Do not resubmit accepted code."
)

PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_SOURCE_BYTES,
        }
    },
    "required": ["code"],
    "additionalProperties": False,
}


def validate_program(value: Any) -> str:
    """Validate one ``python(code=...)`` submission payload without executing it.

    Checks:
    1. ``value`` is a dict with strictly one key ``"code"`` (no extra fields).
    2. ``code`` is a non-empty ``str`` whose UTF-8 encoding is at most 64 KiB.
    3. ``compile(code, "<python_cell>", "exec")`` succeeds cleanly.
    """
    if not isinstance(value, dict):
        raise ValueError("python tool arguments must be a JSON object")
    keys = set(value.keys())
    if "code" not in keys:
        raise ValueError("missing required field: code")
    extra = sorted(keys - {"code"})
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(extra)}")
    code = value["code"]
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if len(code) < 1:
        raise ValueError("code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be no larger than 64 KiB")
    compile(code, "<python_cell>", "exec")
    return code


class _ToolGate:
    """Mediate model tool calls, enforce single-cell & finish invariants, and record calls."""

    def __init__(
        self,
        policy_tools: CodePolicyTools,
        *,
        strategy: ContextStrategy | None = None,
    ) -> None:
        self._policy_tools = policy_tools
        self._strategy = strategy
        self._lock = threading.Lock()
        self._open = False
        self._next_cell_index = 1
        self._attempts: list[dict[str, Any]] = []
        self._ctx: TurnContext | None = None
        self._turn: int = 0
        self._attempt_gen: int = 0
        self._operator_tool_started: bool = False
        self._in_flight_operator_calls: int = 0
        self.accepted_code: str | None = None
        self.accepted_cell: dict[str, Any] | None = None
        self.accepted_call_id: str | None = None
        self.accepted_tool_capture: Any = None
        self.end_turn_requested: bool = False
        self._operator_tool_calls: list[ToolCallRecord] = []

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the latched terminal finish verdict, if any."""
        return self._policy_tools.finish_result

    @property
    def submission_attempts(self) -> tuple[dict[str, Any], ...]:
        """Return rejected submission attempts recorded during the current turn."""
        with self._lock:
            return tuple(self._attempts)

    @property
    def operator_tool_started(self) -> bool:
        """Return whether any operator tool call has started during the current turn."""
        with self._lock:
            return self._operator_tool_started

    @property
    def operator_tool_calls(self) -> tuple[ToolCallRecord, ...]:
        """Return operator tool call records executed during the current turn."""
        with self._lock:
            return tuple(self._operator_tool_calls)

    def operator_tool_names(self) -> tuple[str, ...]:
        """Return sorted names of available operator tools."""
        return self._policy_tools.operator_tool_names()

    def operator_tools(self) -> list[Any]:
        """Return Tool declarations for available operator tools."""
        return self._policy_tools.operator_tools()

    def begin_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        ctx: TurnContext | None = None,
    ) -> None:
        """Reset per-turn submission and call tracking for a new model turn."""
        with self._lock:
            stale_capture = self.accepted_tool_capture
            self._attempt_gen += 1
            self._operator_tool_started = False
            self._turn = turn
            self._next_cell_index = next_cell_index
            self._open = True
            self._attempts = []
            self._ctx = ctx
            self.accepted_code = None
            self.accepted_cell = None
            self.accepted_call_id = None
            self.accepted_tool_capture = None
            self.end_turn_requested = False
            self._operator_tool_calls = []
        if stale_capture is not None and not stale_capture.finished:
            stale_capture.finish("cancelled")

    def close(self) -> None:
        """Close the single-cell submission gate."""
        with self._lock:
            self._open = False

    def cancel_active(self, timeout_s: float = 5.0) -> bool:
        """Cancel active policy-tool calls within ``timeout_s`` and mark unreaped on failure."""
        try:
            drained = bool(self._policy_tools.cancel_active_and_wait(timeout_s))
        except BaseException:
            self._policy_tools.mark_worker_unreaped()
            raise
        if not drained:
            self._policy_tools.mark_worker_unreaped()
        return drained

    def mark_worker_unreaped(self) -> None:
        """Record that an active policy-tools worker did not exit cleanly."""
        self._policy_tools.mark_worker_unreaped()

    def abort_accepted_capture(self) -> None:
        """Finish any unconsumed accepted-cell capture as cancelled and clear it."""
        with self._lock:
            accepted_cap = self.accepted_tool_capture
            self.accepted_tool_capture = None
        if accepted_cap is not None and not accepted_cap.finished:
            accepted_cap.finish("cancelled")

    def _submit_python(
        self, value: Any, *, call_id: str | None = None
    ) -> dict[str, Any]:
        """Validate and accept at most one ``python(code=...)`` cell for this turn."""
        with self._lock:
            if self._policy_tools.finish_result is not None:
                return {
                    "accepted": False,
                    "error": _FINISHED_ERROR,
                    "motion_attempted": False,
                }
            if not self._open or self.accepted_cell is not None:
                return {
                    "accepted": False,
                    "error": "submission closed; only one cell may be accepted per decision",
                    "motion_attempted": False,
                }
            if self._in_flight_operator_calls > 0:
                return {
                    "accepted": False,
                    "error": "cannot submit python cell while an operator tool call is in flight",
                    "motion_attempted": False,
                }
            try:
                validate_program(value)
            except (ValueError, TypeError, SyntaxError) as exc:
                receipt = {
                    "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "motion_attempted": False,
                }
                self._attempts.append(
                    {"arguments": deepcopy(value), "result": deepcopy(receipt)}
                )
                return receipt

            cell_id = f"cell_{self._next_cell_index:06d}"
            accepted = {
                "accepted": True,
                "cell_id": cell_id,
                "planner_turn": self._turn,
                "motion_attempted": False,
                "execution": "pending_host_execution",
            }
            self._open = False
            self.accepted_code = str(value["code"])
            self.accepted_cell = dict(accepted)
            self.accepted_call_id = call_id
            return dict(accepted)

    def _consult_strategy(
        self, call: ToolCallPart, result_part: ToolResultPart
    ) -> Decision:
        with self._lock:
            strategy = self._strategy
            ctx = self._ctx
        if strategy is None or ctx is None:
            return Decision.CONTINUE
        decision = strategy.on_tool_result(ctx, call, result_part)
        if decision == Decision.END_TURN:
            with self._lock:
                self.end_turn_requested = True
        return decision

    def _finish_blocked_outcome(
        self, call: ToolCallPart, content: dict[str, Any]
    ) -> tuple[ToolResultPart, Decision]:
        result_part = ToolResultPart(
            call_id=call.call_id,
            name=call.name,
            content=content,
            is_error=True,
        )
        return self._finalize_outcome(call, result_part, force_end_turn=True)

    def _finalize_outcome(
        self,
        call: ToolCallPart,
        result_part: ToolResultPart,
        *,
        force_end_turn: bool = False,
    ) -> tuple[ToolResultPart, Decision]:
        decision = self._consult_strategy(call, result_part)
        if force_end_turn or decision == Decision.END_TURN:
            with self._lock:
                self.end_turn_requested = True
                self._open = False
            decision = Decision.END_TURN
        return result_part, decision

    def handle(self, call: ToolCallPart) -> tuple[ToolResultPart, Decision]:
        """Execute one model tool call and enforce host invariants on the decision."""
        if call.name == PYTHON_TOOL_NAME:
            with self._lock:
                finished = self._policy_tools.finish_result is not None
            if finished:
                return self._finish_blocked_outcome(
                    call,
                    {
                        "accepted": False,
                        "error": _FINISHED_ERROR,
                        "motion_attempted": False,
                    },
                )

            receipt = self._submit_python(dict(call.arguments), call_id=call.call_id)
            accepted = bool(receipt.get("accepted"))
            result_part = ToolResultPart(
                call_id=call.call_id,
                name=call.name,
                content=receipt,
                is_error=not accepted,
            )
            return self._finalize_outcome(call, result_part, force_end_turn=accepted)

        if call.name in self._policy_tools.operator_tool_names():
            with self._lock:
                finished = self._policy_tools.finish_result is not None
                closed = not self._open or self.accepted_cell is not None
                concurrent = self._in_flight_operator_calls > 0
                turn = self._turn
                if not finished and not closed and not concurrent:
                    gen = self._attempt_gen
                    self._operator_tool_started = True
                    self._in_flight_operator_calls += 1
            if finished:
                return self._finish_blocked_outcome(call, {"error": _FINISHED_ERROR})
            if closed:
                return self._finish_blocked_outcome(
                    call,
                    {"error": "submission closed; no further operator tools allowed"},
                )
            if concurrent:
                result_part = ToolResultPart(
                    call_id=call.call_id,
                    name=call.name,
                    content={
                        "error": "another operator tool call is already in flight"
                    },
                    is_error=True,
                )
                return self._finalize_outcome(call, result_part)

            tool_res = None
            payload: dict[str, Any] = {}
            try:
                tool_res = self._policy_tools.execute_operator_tool(
                    call.name, dict(call.arguments)
                )
                payload = tool_res.to_dict()
            finally:
                with self._lock:
                    self._in_flight_operator_calls -= 1
                    if tool_res is not None and self._attempt_gen == gen:
                        self._operator_tool_calls.append(
                            ToolCallRecord(
                                turn=turn,
                                tool_name=call.name,
                                arguments=dict(call.arguments),
                                result=payload,
                                is_error=bool(tool_res.is_error),
                            )
                        )
                    finished_after = self._policy_tools.finish_result is not None
                    uncertain_after = bool(
                        (
                            tool_res.execution_uncertain
                            if tool_res is not None
                            else False
                        )
                        or self._policy_tools.execution_uncertain
                    )
            result_part = ToolResultPart(
                call_id=call.call_id,
                name=call.name,
                content=payload,
                is_error=bool(tool_res.is_error),
            )
            return self._finalize_outcome(
                call,
                result_part,
                force_end_turn=(finished_after or uncertain_after),
            )

        result_part = ToolResultPart(
            call_id=call.call_id,
            name=call.name,
            content={"error": f"unknown tool: {call.name}"},
            is_error=True,
        )
        return self._finalize_outcome(call, result_part)
