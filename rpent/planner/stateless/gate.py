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
from typing import Any

from rpent.code_policy.executor import CellPolicyError, compile_cell
from rpent.code_policy.runtime import MAX_SOURCE_BYTES
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ToolCallPart,
    ToolResultPart,
)

DEFAULT_MAX_SUBMISSION_RETRIES = 3
FINISHED_ERROR = "Task already finished; no further python cells allowed"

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
    """Validate one ``python(code=...)`` submission payload without executing it."""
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
    compile_cell(code, "<python_cell>")
    return code


class _ToolGate:
    """Mediate model ``python`` submissions and enforce single-cell & finish invariants."""

    def __init__(self, policy_tools: CodePolicyTools) -> None:
        self._policy_tools = policy_tools
        self._lock = threading.Lock()
        self._open = False
        self._aborted = False
        self._next_cell_index = 1
        self._turn: int = 0
        self.accepted_code: str | None = None
        self.accepted_cell: dict[str, Any] | None = None
        self.accepted_tool_capture: Any = None
        self.rejected_submissions: int = 0

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the latched terminal finish verdict, if any."""
        return self._policy_tools.finish_result

    def begin_turn(self, *, turn: int, next_cell_index: int) -> None:
        """Reset per-turn submission tracking for a new model turn."""
        with self._lock:
            stale_capture = self.accepted_tool_capture
            self._turn = turn
            self._next_cell_index = next_cell_index
            self._open = True
            self._aborted = False
            self.accepted_code = None
            self.accepted_cell = None
            self.accepted_tool_capture = None
            self.rejected_submissions = 0
        if stale_capture is not None and not stale_capture.finished:
            stale_capture.finish("cancelled")

    def close(self) -> None:
        """Close the single-cell submission gate."""
        with self._lock:
            self._open = False

    def attach_accepted_capture(
        self, capture: Any, *, expected_turn: int | None = None
    ) -> None:
        """Store the deferred capture handle under lock, or cancel if already stale."""
        if capture is None:
            return
        cancel_now = False
        with self._lock:
            if (
                self._aborted
                or self.accepted_cell is None
                or (expected_turn is not None and self._turn != expected_turn)
            ):
                cancel_now = True
            else:
                self.accepted_tool_capture = capture
        if cancel_now and not capture.finished:
            capture.finish("cancelled")

    def abort_accepted_capture(self) -> None:
        """Finish any unconsumed accepted-cell capture as cancelled and clear it."""
        with self._lock:
            self._aborted = True
            accepted_cap = self.accepted_tool_capture
            self.accepted_tool_capture = None
        if accepted_cap is not None and not accepted_cap.finished:
            accepted_cap.finish("cancelled")

    def _submit_python(self, value: Any) -> dict[str, Any]:
        with self._lock:
            if self._policy_tools.finish_result is not None:
                return {
                    "accepted": False,
                    "error": FINISHED_ERROR,
                    "motion_attempted": False,
                }
            if not self._open or self.accepted_cell is not None:
                return {
                    "accepted": False,
                    "error": "submission closed; only one cell may be accepted per decision",
                    "motion_attempted": False,
                }
            try:
                validate_program(value)
            except (ValueError, TypeError, SyntaxError, CellPolicyError) as exc:
                self.rejected_submissions += 1
                return {
                    "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "motion_attempted": False,
                }

            accepted = {
                "accepted": True,
                "cell_id": f"cell_{self._next_cell_index:06d}",
                "planner_turn": self._turn,
                "motion_attempted": False,
                "execution": "pending_host_execution",
            }
            self._open = False
            self.accepted_code = str(value["code"])
            self.accepted_cell = dict(accepted)
            return dict(accepted)

    def handle(self, call: ToolCallPart) -> tuple[ToolResultPart, bool]:
        """Validate one model tool call. Returns ``(result_part, end_turn)``."""
        if call.name != PYTHON_TOOL_NAME:
            return (
                ToolResultPart(
                    call_id=call.call_id,
                    name=call.name,
                    content={"error": f"unknown tool: {call.name}"},
                    is_error=True,
                ),
                False,
            )

        receipt = self._submit_python(dict(call.arguments))
        accepted = bool(receipt.get("accepted"))
        finished = self._policy_tools.finish_result is not None
        if accepted or finished:
            self.close()
        return (
            ToolResultPart(
                call_id=call.call_id,
                name=call.name,
                content=receipt,
                is_error=not accepted,
            ),
            accepted or finished,
        )
