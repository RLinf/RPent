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
import threading
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyTools
from rpent.planner.base import _wait_for_cleanup, cancel_and_wait
from rpent.planner.context.types import (
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    PYTHON_TOOL_NAME,
    CellRecord,
)
from rpent.planner.stateless.gate import (
    FINISHED_ERROR,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("stateless.policy_tools")
_FINISHED_LOCK_CODE = "already_finished"


def _format_exception(exc: Any) -> str | None:
    if exc is None:
        return None
    if isinstance(exc, Mapping):
        exc_type = str(exc.get("type") or "Exception")
        message = str(exc.get("message") or "").strip()
        header = f"{exc_type}: {message}" if message else exc_type
        tb = str(exc.get("traceback") or "").strip()
        return f"{header}\n{tb}" if tb else header
    text = str(exc).strip()
    return text or None


def _derive_stop_reason(
    result: Mapping[str, Any],
    verdict: dict[str, Any] | None,
    *,
    act_call_limit_reached: bool = False,
) -> str:
    if result.get("timed_out"):
        return "timed_out"
    if result.get("interrupted"):
        return "interrupted"
    if verdict is not None or result.get("finished"):
        return "finished"
    if act_call_limit_reached:
        return "act_call_limit"
    if result.get("exception") is not None:
        return "exception"
    return "completed"


class StatelessCodePolicyTools(CodePolicyTools):
    """Expose ``python`` cell execution, latch terminal finish, and emit ``CellRecord``."""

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
        excluded = default_excluded | set(OPERATOR_TOOLS)
        super().__init__(
            toolkit,
            output_dir=output_dir,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=include_images,
            exclude_tools=excluded,
            include_operator_tools=False,
        )
        # Keep the exposed tool schema aligned with what ApiBackend/CodexTextBackend send.
        self.add_tool(
            replace(
                self.python,
                description=PYTHON_TOOL_DESCRIPTION,
                uncertain_on_error=False,
                _input_schema=dict(PYTHON_TOOL_SCHEMA),
            ),
            replace=True,
        )
        self._turn_lock = threading.Lock()
        self._turn: int = 0
        self._cell_recorded: bool = False
        self._execution_uncertain: bool = False
        self._terminal_finish_result: dict[str, Any] | None = None
        self._last_cell_record: CellRecord | None = None

    @property
    def execution_uncertain(self) -> bool:
        """Return whether a failed or cancelled robot call may have left side effects."""
        with self._turn_lock:
            local_uncertain = self._execution_uncertain
        return super().execution_uncertain or local_uncertain

    @property
    def finish_result(self) -> dict[str, Any] | None:
        with self._turn_lock:
            return (
                dict(self._terminal_finish_result)
                if self._terminal_finish_result is not None
                else None
            )

    @property
    def last_cell_record(self) -> CellRecord | None:
        with self._turn_lock:
            return self._last_cell_record

    def begin_turn(self, turn: int | None = None) -> None:
        """Reset per-turn cell tracking for a new stateless planner turn."""
        with self._turn_lock:
            self._turn = self._turn + 1 if turn is None else turn
            self._cell_recorded = False
            self._last_cell_record = None
            self._act_call_limit_reached = False

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Enforce finish latching and track uncertain execution for ``python`` cells."""
        if name != PYTHON_TOOL_NAME:
            return super().execute_tool(name, input_dict)

        python_tool = self._tools.get(PYTHON_TOOL_NAME)
        if python_tool is not None:
            try:
                python_tool.args_schema.model_validate(input_dict, strict=True)
            except ValidationError:
                return super().execute_tool(name, input_dict)

        with self._turn_lock:
            if self._terminal_finish_result is not None:
                return ToolResult(
                    data={"error": FINISHED_ERROR, "code": _FINISHED_LOCK_CODE}
                )
            self._act_call_limit_reached = False
            self._cell_recorded = False

        result = super().execute_tool(name, input_dict)
        if result.execution_uncertain:
            with self._turn_lock:
                self._execution_uncertain = True
        return result

    def _after_python_cell(
        self,
        code: str,
        result: dict[str, Any],
        verdict: dict[str, Any] | None,
    ) -> None:
        calls = tuple(self._snapshot_cell_calls())
        with self._turn_lock:
            if self._cancel_error is not None:
                self._execution_uncertain = True
            self._cell_recorded = True
            if verdict is not None:
                self._terminal_finish_result = verdict
            self._last_cell_record = CellRecord(
                cell_id=int(result["cell"]),
                turn=self._turn,
                code=code,
                calls=calls,
                elapsed_s=float(result.get("elapsed_s", 0.0)),
                stop_reason=_derive_stop_reason(
                    result, verdict, act_call_limit_reached=self._act_call_limit_reached
                ),
                error=_format_exception(result.get("exception")),
                finished=bool(result.get("finished", verdict is not None)),
            )

    def _on_python_cell_exception(
        self, code: str, cell_before: int, exc: BaseException
    ) -> None:
        current_cell = self._runner.cell
        calls = tuple(self._snapshot_cell_calls())
        with self._turn_lock:
            if current_cell > cell_before or calls:
                self._execution_uncertain = True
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

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        declaration = self._declarations.get(name) or self._toolkit.get_tool(name)
        uncertain_on_error = (
            True
            if declaration is None
            else (
                bool(declaration.uncertain_on_error)
                if declaration.uncertain_on_error is not None
                else not bool(declaration.readonly)
            )
        )
        try:
            result = super()._execute_robot_call(name, arguments)
        except BaseException:
            if uncertain_on_error:
                with self._turn_lock:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain or (
            uncertain_on_error
            and (
                bool(result.data.get("interrupted"))
                or result.data.get("code") == "tool_cancelled"
                or self._cancel_error is not None
            )
        ):
            with self._turn_lock:
                self._execution_uncertain = True
        return result


async def _execute_python_cell_safely(
    policy_tools: CodePolicyTools,
    code: str,
    *,
    tool_capture: Any = None,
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
        drained = True
        try:
            try:
                def _drain() -> None:
                    if policy_tools.cancel_active_and_wait() is False:
                        policy_tools.mark_drain_incomplete()

                await cancel_and_wait(_drain)
            except Exception as exc:
                drained = False
                logger.warning("Stateless policy tools drain failed: %s", exc)
            finally:
                await _wait_for_cleanup(worker)
        finally:
            if not drained:
                policy_tools.mark_drain_incomplete()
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
