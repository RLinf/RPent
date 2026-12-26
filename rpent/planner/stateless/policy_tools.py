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

"""Stateless code-policy toolkit wrapper and cell execution helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rpent.code_policy.runtime import (
    CellException,
    CellOutcome,
    CellResult,
)
from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyTools
from rpent.planner.base import _wait_for_cleanup, cancel_and_wait
from rpent.planner.context.types import (
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    PYTHON_TOOL_NAME,
)
from rpent.planner.stateless.gate import (
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.policy_tools")

_OUTCOME_TO_STOP_REASON: dict[CellOutcome, str] = {
    CellOutcome.TIMED_OUT: "timed_out",
    CellOutcome.CANCELLED: "interrupted",
    CellOutcome.TERMINATED: "finished",
    CellOutcome.CALL_LIMIT: "act_call_limit",
    CellOutcome.EXCEPTION: "exception",
    CellOutcome.COMPLETED: "completed",
}


def _format_exception(exc: CellException | None) -> str | None:
    if exc is None:
        return None
    message = exc.message.strip()
    tb = exc.traceback.strip()
    header = f"{exc.type}: {message}" if message else exc.type
    return f"{header}\n{tb}" if tb else header


@dataclass
class CellRecord:
    """Structured record of one executed Python cell for stateless context builders."""

    cell_id: int
    turn: int
    code: str
    calls: tuple[dict[str, Any], ...] = ()
    elapsed_s: float = 0.0
    stop_reason: str = "completed"
    error: str | None = None
    finished: bool = False
    assistant_note: str | None = None


class StatelessCodePolicyTools(CodePolicyTools):
    """Configure ``CodePolicyTools`` for stateless turns and emit ``CellRecord``."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path,
        timeout_s: float = DEFAULT_STATELESS_CODE_TIMEOUT_S,
        max_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS,
        include_images: bool = True,
        exclude_tools: Collection[str] | None = None,
    ) -> None:
        if exclude_tools is None:
            obs_decl = toolkit.get_tool("observe")
            default_excluded = (
                {"observe"} if obs_decl is not None and obs_decl.readonly else set()
            )
        else:
            default_excluded = set(exclude_tools)
        super().__init__(
            toolkit,
            output_dir=output_dir,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=include_images,
            exclude_tools=default_excluded | set(OPERATOR_TOOLS),
            include_operator_tools=False,
            latch_finish=True,
            python_tool_description=PYTHON_TOOL_DESCRIPTION,
            python_tool_schema=PYTHON_TOOL_SCHEMA,
        )
        self._turn: int = 0
        self._cell_recorded: bool = False
        self._last_cell_record: CellRecord | None = None

    @property
    def last_cell_record(self) -> CellRecord | None:
        """Return the ``CellRecord`` emitted for the current turn, if any."""
        with self._scheduler.condition:
            return self._last_cell_record

    def begin_turn(self, turn: int | None = None) -> None:
        """Reset per-turn cell tracking for a new stateless planner turn."""
        with self._scheduler.condition:
            self._turn = self._turn + 1 if turn is None else turn
            self._cell_recorded = False
            self._last_cell_record = None

    def _on_cell_started(self) -> None:
        with self._scheduler.condition:
            self._cell_recorded = False

    def _on_cell_completed(
        self,
        code: str,
        cell_result: CellResult,
        calls: tuple[dict[str, Any], ...],
        verdict: dict[str, Any] | None,
    ) -> None:
        stop_reason = (
            "finished"
            if verdict is not None
            else _OUTCOME_TO_STOP_REASON.get(cell_result.outcome, "completed")
        )
        cell_id = (
            cell_result.cell_id if cell_result.cell_id > 0 else self._runner.cell + 1
        )
        with self._scheduler.condition:
            self._cell_recorded = True
            self._last_cell_record = CellRecord(
                cell_id=cell_id,
                turn=self._turn,
                code=code,
                calls=calls,
                elapsed_s=cell_result.elapsed_s,
                stop_reason=stop_reason,
                error=_format_exception(cell_result.exception),
                finished=verdict is not None,
            )

    def _on_cell_exception(
        self,
        code: str,
        cell_before: int,
        calls: tuple[dict[str, Any], ...],
        exc: Exception,
    ) -> None:
        current_cell = self._runner.cell
        with self._scheduler.condition:
            if self._cell_recorded:
                return
            cell_id = current_cell if current_cell > cell_before else cell_before + 1
            self._cell_recorded = True
            self._last_cell_record = CellRecord(
                cell_id=cell_id,
                turn=self._turn,
                code=code,
                calls=calls,
                elapsed_s=0.0,
                stop_reason="error",
                error=f"{type(exc).__name__}: {exc}",
                finished=False,
            )


async def _execute_python_cell_safely(
    policy_tools: CodePolicyTools,
    code: str,
    *,
    tool_capture: Any = None,
    on_cleanup_error: Callable[[], None] | None = None,
) -> Any:
    """Execute one ``python`` cell in a worker thread, draining cleanly on cancel."""

    def _run_cell() -> Any:
        if tool_capture is None:
            return policy_tools.execute_tool(PYTHON_TOOL_NAME, {"code": code})
        with tool_capture.bind():
            try:
                res = policy_tools.execute_tool(PYTHON_TOOL_NAME, {"code": code})
            except BaseException as exc:
                if not tool_capture.finished:
                    tool_capture.finish("failed", f"{type(exc).__name__}: {exc}")
                raise
            if not tool_capture.finished:
                if isinstance(res, ToolResult) and (
                    res.is_error or (isinstance(res.data, dict) and "error" in res.data)
                ):
                    tool_capture.finish("not_executed", str(res.data.get("error", "")))
                else:
                    tool_capture.finish("completed")
            return res

    worker = asyncio.create_task(asyncio.to_thread(_run_cell))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            try:
                await cancel_and_wait(policy_tools.cancel_active_and_wait)
            except Exception as exc:
                logger.warning("Stateless policy tools drain failed: %s", exc)
                if on_cleanup_error is not None:
                    on_cleanup_error()
            except BaseException:
                if on_cleanup_error is not None:
                    on_cleanup_error()
                raise
            finally:
                await _wait_for_cleanup(worker)
        finally:
            if tool_capture is not None and not tool_capture.finished:
                tool_capture.finish(
                    "cancelled", "Cancelled during Python cell execution."
                )
        raise


def summarize_cell_tool_result(
    record: Any | None, *, fallback_error: str | None = None
) -> str:
    """Format a compact one-line summary of an executed cell for transcript events."""
    if record is not None:
        summary = f"cell_{record.cell_id:06d} status={record.stop_reason}"
        if record.calls:
            summary += f" calls={len(record.calls)}"
        if record.error:
            summary += f" error={record.error}"
        return summary
    if fallback_error:
        return f"error={fallback_error}"
    return "completed"
