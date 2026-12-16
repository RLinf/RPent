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

"""Stateless code-policy toolkit wrapper and bounded cell execution helpers."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Collection, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyTools
from rpent.planner.base import cancel_and_wait
from rpent.planner.context.types import (
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    PYTHON_TOOL_NAME,
    CellRecord,
)
from rpent.planner.driver.gate import _FINISHED_ERROR
from rpent.tools.base import Tool, ToolResult, finish_payload
from rpent.tools.toolkit import Toolkit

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
        exclude_tools: Collection[str] = ("observe",),
    ) -> None:
        excluded = set(exclude_tools) | set(OPERATOR_TOOLS)
        super().__init__(
            toolkit,
            output_dir=output_dir,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=include_images,
            exclude_tools=excluded,
        )
        self._turn: int = 0
        self._cell_recorded: bool = False
        self._terminal_finish_result: dict[str, Any] | None = None
        self._last_cell_record: CellRecord | None = None

    @property
    def turn(self) -> int:
        """Return the current planner turn index."""
        with self._turn_lock:
            return self._turn

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the latched terminal finish verdict, if any."""
        with self._turn_lock:
            return self._terminal_finish_result

    @property
    def last_cell_record(self) -> CellRecord | None:
        """Return the most recently recorded cell in the current turn."""
        with self._turn_lock:
            return self._last_cell_record

    def begin_turn(self, turn: int | None = None) -> None:
        """Reset per-turn cell tracking for a new stateless planner turn."""
        with self._turn_lock:
            self._turn = self._turn + 1 if turn is None else turn
            self._cell_recorded = False
            self._last_cell_record = None
            self._act_call_limit_reached = False

    def trajectory_tools(self) -> tuple[Tool, ...]:
        """Return planner-visible tools plus active underlying operator tool declarations."""
        tools = list(self.list_tools())
        seen = {t.name for t in tools}
        for op_tool in self.operator_tools():
            if op_tool.name not in seen:
                tools.append(op_tool)
                seen.add(op_tool.name)
        return tuple(tools)

    def execute_operator_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate and execute one operator tool, latching any terminal finish verdict."""
        with self._turn_lock:
            if self._terminal_finish_result is not None:
                return ToolResult(
                    data={"error": _FINISHED_ERROR, "code": _FINISHED_LOCK_CODE}
                )
        uncertain_on_error = self._uncertain_on_error(name)
        try:
            result = super().execute_operator_tool(name, arguments)
        except BaseException:
            if uncertain_on_error:
                with self._turn_lock:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain or (
            uncertain_on_error
            and (
                (
                    isinstance(result.data, Mapping)
                    and (
                        bool(result.data.get("interrupted"))
                        or result.data.get("code") == "tool_cancelled"
                    )
                )
                or self._cancel_error is not None
            )
        ):
            with self._turn_lock:
                self._execution_uncertain = True
        verdict = (
            finish_payload(
                name,
                dict(result.data),
                is_error=result.is_error,
                allowed_tools=(name,),
            )
            if isinstance(result.data, Mapping)
            else None
        )
        if verdict is not None:
            with self._turn_lock:
                if self._terminal_finish_result is None:
                    self._terminal_finish_result = verdict
            self._scheduler.cancel(close=True)
        return result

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
                    data={"error": _FINISHED_ERROR, "code": _FINISHED_LOCK_CODE}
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
        calls = tuple(deepcopy(call) for call in self._snapshot_cell_calls())
        with self._turn_lock:
            turn = self._turn
            act_call_limit_reached = self._act_call_limit_reached
            if self._cancel_error is not None:
                self._execution_uncertain = True
            self._cell_recorded = True
            if verdict is not None:
                self._terminal_finish_result = verdict
            self._last_cell_record = CellRecord(
                cell_id=int(result["cell"]),
                turn=turn,
                code=code,
                epoch=int(result.get("namespace_epoch", self.namespace_epoch)),
                namespace_reset=bool(result.get("namespace_reset", False)),
                calls=calls,
                elapsed_s=float(result.get("elapsed_s", 0.0)),
                stop_reason=_derive_stop_reason(
                    result, verdict, act_call_limit_reached=act_call_limit_reached
                ),
                error=_format_exception(result.get("exception")),
                finished=bool(result.get("finished", verdict is not None)),
            )

    def _on_python_cell_exception(
        self, code: str, cell_before: int, exc: Exception
    ) -> None:
        current_cell = self._session.cell
        epoch = self.namespace_epoch
        namespace_reset = epoch > getattr(self, "_active_cell_epoch_before", epoch)
        calls = tuple(deepcopy(call) for call in self._snapshot_cell_calls())
        with self._turn_lock:
            if current_cell > cell_before or calls:
                self._execution_uncertain = True
            if self._cell_recorded:
                return
            turn = self._turn
            cell_id = current_cell if current_cell > cell_before else cell_before + 1
            self._cell_recorded = True
            self._last_cell_record = CellRecord(
                cell_id=cell_id,
                turn=turn,
                code=code,
                epoch=epoch,
                namespace_reset=namespace_reset,
                calls=calls,
                elapsed_s=0.0,
                stop_reason="error",
                error=f"{type(exc).__name__}: {exc}",
                finished=False,
            )

    def _terminal_episode_status(
        self, *, allow_failed_reset: bool = False
    ) -> str | None:
        state = self._toolkit.optional_state
        if state is None:
            return None
        record = state.latest_record()
        if record is None:
            return None
        if allow_failed_reset:
            rec_state = record.state if isinstance(record.state, Mapping) else {}
            succeeded = (
                rec_state.get("reason") == "success" or rec_state.get("success") is True
            )
            if not succeeded:
                return None
        if record.terminated:
            return "terminated"
        if record.truncated:
            return "truncated"
        return None

    def _uncertain_on_error(self, name: str) -> bool:
        declaration = self._declarations.get(name) or self._underlying_tool(name)
        if declaration is None:
            return True
        explicit = declaration.uncertain_on_error
        if explicit is not None:
            return bool(explicit)
        return not bool(declaration.readonly)

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        declaration = self._declarations.get(name)
        is_readonly = bool(declaration.readonly) if declaration is not None else False
        if not is_readonly and name != "finish" and name not in OPERATOR_TOOLS:
            terminal_status = self._terminal_episode_status(
                allow_failed_reset=bool(
                    declaration is not None and declaration.resets_episode
                )
            )
            if terminal_status is not None:
                hint = (
                    "Episode already terminated; inspect the final state/observation "
                    "and call robo.finish(...) accordingly."
                    if terminal_status == "terminated"
                    else "Call robo.finish(...) to complete the task."
                )
                return ToolResult(
                    data={
                        "error": (
                            f"Episode already {terminal_status}; cannot call '{name}'."
                        ),
                        "terminated": terminal_status == "terminated",
                        "truncated": terminal_status == "truncated",
                        "hint": hint,
                    }
                )
        uncertain_on_error = self._uncertain_on_error(name)
        try:
            result = self._execute_robot_call_raw(name, arguments)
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


async def _drain_policy_tools_bounded(
    policy_tools: CodePolicyTools, timeout_s: float = 5.0
) -> bool:
    """Drain active policy-tool calls within ``timeout_s`` even across cancellation."""
    drain_ok = False

    def _cancel_bounded() -> bool:
        nonlocal drain_ok
        drain_ok = bool(policy_tools.cancel_active_and_wait(timeout_s))
        return drain_ok

    try:
        return bool(await cancel_and_wait(_cancel_bounded))
    except asyncio.CancelledError:
        return drain_ok
    except BaseException:
        return False


async def _execute_python_cell_safely(
    policy_tools: CodePolicyTools,
    code: str,
    *,
    tool_capture: Any = None,
) -> Any:
    """Execute one ``python`` cell in a worker thread with bounded cancel drain.

    On cancellation (including a second ``CancelledError`` during cleanup),
    drains active robot calls via ``cancel_and_wait``, marks the worker unreaped
    if drain does not complete, and finishes ``tool_capture`` before re-raising.
    """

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
                tool_capture.finish("completed")
            return res

    worker = asyncio.create_task(asyncio.to_thread(_run_cell))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        drained = False
        try:
            drained = await _drain_policy_tools_bounded(policy_tools, 5.0)
            if drained:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 2.0
                try:
                    while not worker.done():
                        rem = deadline - loop.time()
                        if rem <= 0:
                            break
                        try:
                            await asyncio.wait((worker,), timeout=rem)
                        except asyncio.CancelledError:
                            pass
                    if worker.done():
                        with contextlib.suppress(BaseException):
                            worker.result()
                    else:
                        drained = False
                except BaseException:
                    drained = False
        finally:
            if not drained:
                policy_tools.mark_worker_unreaped()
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
