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

"""Planner tools that run one-shot Python cells borrowing an existing robot toolkit."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rpent.code_policy.runtime import (
    TERMINATE_CELL,
    CellCallLimitError,
    CellOutcome,
    CellResult,
    CellRunner,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import Tool, ToolResult, finish_payload, tool
from rpent.tools.toolkit import (
    ToolCancelled,
    Toolkit,
    ToolLimitExceeded,
    current_tool_operation,
)
from rpent.utils.logging import get_logger

logger = get_logger("code_policy.toolkit")

MEMORY_TOOLS = frozenset({"read_text_file", "write_text_file", "list_dir"})
# Operator requests wait for a person, which can outlast a cell's time limit.
OPERATOR_TOOLS = frozenset({"request_scene_reset", "request_operator_verdict"})
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024
_FINISHED_ERROR = "finish has already been called; no further python cells are allowed"
_FINISHED_LOCK_CODE = "already_finished"
_CODE_FINISH_DESCRIPTION = (
    "Call when the task is complete or unrecoverable. A successful call "
    "immediately ends the cell and task, skipping any remaining code "
    "including except/finally blocks."
)


@dataclass
class _CellRun:
    calls: list[dict[str, Any]] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)
    last_result: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None


class CodePolicyTools(Toolkit):
    """Expose code execution without taking ownership of the robot toolkit.

    Python cells and operator requests are serialized at this boundary. Robot
    calls acquire only the underlying toolkit's scheduler, so each primitive
    retains its own validation, observation capture and cancellation semantics.
    All mutable control-plane state is protected by ``self._scheduler.condition``.
    """

    # The borrowed toolkit captures observations for each robot call.
    _capture_observations = False

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path,
        timeout_s: float = 120.0,
        max_calls: int = 100,
        include_images: bool = True,
        exclude_tools: Collection[str] = (),
        include_operator_tools: bool = True,
        latch_finish: bool = False,
        python_tool_description: str | None = None,
        python_tool_schema: Mapping[str, Any] | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("code timeout must be finite and positive")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("code call budget must be a positive integer")
        self._toolkit = toolkit
        excluded = MEMORY_TOOLS | frozenset(exclude_tools)
        self._declarations = {
            item.name: item
            for item in toolkit.list_tools()
            if item.name not in excluded
        }
        if "finish" in self._declarations:
            self._declarations["finish"] = replace(
                self._declarations["finish"],
                description=_CODE_FINISH_DESCRIPTION,
            )
        if "python" in self._declarations:
            raise ValueError("Robot tools conflict with the code-policy API")
        self._include_images = include_images
        self._include_operator_tools = bool(include_operator_tools)
        self._latch_finish = bool(latch_finish)
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir = Path(output_dir) / "code_policy"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # Cross-cell mutable state (guarded by self._scheduler.condition).
        self._memo: dict[str, Any] = {}
        self._finish_result: dict[str, Any] | None = None
        self._execution_uncertain: bool = False
        self._paused_underlying: bool = False
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.optional_state,
            memory=None,
        )
        if python_tool_description is not None or python_tool_schema is not None:
            self.add_tool(
                replace(
                    self.python,
                    description=(
                        python_tool_description
                        if python_tool_description is not None
                        else self.python.description
                    ),
                    _input_schema=(
                        dict(python_tool_schema)
                        if python_tool_schema is not None
                        else self.python._input_schema
                    ),
                ),
                replace=True,
            )
        self._runner = CellRunner(
            tools=[item.name for item in self.robot_tools()],
            workspace=self._output_dir,
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.python)
        if not self._include_operator_tools:
            return
        for declaration in self._declarations.values():
            if declaration.name in OPERATOR_TOOLS:
                self.add_tool(replace(declaration, readonly=False))

    def robot_tools(self) -> tuple[Tool, ...]:
        """Return the original declarations available through the Python proxy."""
        return tuple(
            item
            for item in self._declarations.values()
            if item.name not in OPERATOR_TOOLS
        )

    def has_readonly_underlying_tool(self, name: str) -> bool:
        """Return whether ``name`` is registered on the robot toolkit as readonly."""
        declaration = self._toolkit.get_tool(name)
        return declaration is not None and declaration.readonly

    def execute_host_tool(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute a readonly host-side tool on the underlying toolkit without exposing it to the planner."""
        declaration = self._toolkit.get_tool(name)
        if declaration is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        if not declaration.readonly:
            raise ValueError(
                f"execute_host_tool only permits readonly tools, got {name!r}"
            )
        return self._run_delegated_tool(
            name,
            dict(arguments),
            readonly=True,
            count_tool_call=False,
            mark_uncertain_on_exception=False,
        )

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the latched terminal finish verdict, if any."""
        with self._scheduler.condition:
            return (
                dict(self._finish_result) if self._finish_result is not None else None
            )

    @property
    def memo(self) -> dict[str, Any]:
        """Return a deep copy of the committed cross-cell memo state."""
        with self._scheduler.condition:
            return deepcopy(self._memo)

    @property
    def execution_limits(self) -> dict[str, Any]:
        """Return per-cell execution limits."""
        return {
            "timeout_s": float(self._timeout_s),
            "max_act_calls": self._max_calls,
        }

    @property
    def execution_uncertain(self) -> bool:
        """Return whether a non-readonly robot call failed or was interrupted."""
        with self._scheduler.condition:
            return self._execution_uncertain

    def _on_cell_started(self) -> None:
        """Hook invoked at the start of each Python cell."""

    def _on_cell_completed(
        self,
        code: str,
        cell_result: CellResult,
        calls: tuple[dict[str, Any], ...],
        verdict: dict[str, Any] | None,
    ) -> None:
        """Hook invoked after persisting a Python cell result."""

    def _on_cell_exception(
        self,
        code: str,
        cell_before: int,
        calls: tuple[dict[str, Any], ...],
        exc: Exception,
    ) -> None:
        """Hook invoked when executing a Python cell raises an unexpected exception."""

    @tool(uncertain_on_error=False)
    def python(self, code: str) -> ToolResult:
        """Execute a one-shot Python cell with the robot API `robo` and transactional JSON `memo`.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        operation = current_tool_operation()
        register_cancel = operation.on_cancel if operation is not None else None
        is_cancelled = operation.cancel_event.is_set if operation is not None else None
        run = _CellRun()
        cell_before = self._runner.cell
        self._on_cell_started()
        try:
            with self._scheduler.condition:
                if not self._latch_finish:
                    self._finish_result = None
                memo_in = deepcopy(self._memo)
            cell_result = self._runner.execute(
                code,
                dispatch=lambda name, arguments: self._dispatch(run, name, arguments),
                memo=memo_in,
                timeout_s=self._timeout_s,
                max_calls=self._max_calls,
                register_cancel=register_cancel,
                is_cancelled=is_cancelled,
            )
            if cell_result.memo_error:
                logger.warning(
                    "Cell %d terminated with invalid memo: %s",
                    cell_result.cell_id,
                    cell_result.memo_error,
                )

            with self._scheduler.condition:
                verdict = run.verdict
                if verdict is not None:
                    self._finish_result = verdict
                if cell_result.outcome in (
                    CellOutcome.COMPLETED,
                    CellOutcome.TERMINATED,
                ) and isinstance(cell_result.memo, dict):
                    self._memo = deepcopy(cell_result.memo)
                committed_memo = deepcopy(self._memo)
                calls_snapshot = tuple(run.calls)
                last_result = run.last_result
                images = list(run.images)

            payload = cell_result.to_dict()
            payload.update(
                memo=committed_memo,
                primitive_call_count=len(calls_snapshot),
                last_tool_result=last_result,
                finished=verdict is not None,
            )
            result_path = self._output_dir / f"cell_{cell_result.cell_id:06d}.json"
            result_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                encoding="utf-8",
            )
            self._on_cell_completed(code, cell_result, calls_snapshot, verdict)
            if verdict is not None:
                # Planners end on the finish payload; later cells are rejected.
                self._scheduler.cancel(close=True)
                return ToolResult(data=verdict, images=images)
            return ToolResult(data=payload, images=images)
        except Exception as exc:
            calls_snapshot = tuple(run.calls)
            if self._runner.cell > cell_before or calls_snapshot:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            self._on_cell_exception(code, cell_before, calls_snapshot, exc)
            raise

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch for python, finish latching, and operator tools."""
        if name == "python" and self._latch_finish:
            python_tool = self._tools.get("python")
            if python_tool is not None:
                try:
                    python_tool.args_schema.model_validate(input_dict, strict=True)
                except ValidationError:
                    return super().execute_tool(name, input_dict)
            with self._scheduler.condition:
                if self._finish_result is not None:
                    return ToolResult(
                        data={"error": _FINISHED_ERROR, "code": _FINISHED_LOCK_CODE}
                    )
        if name in OPERATOR_TOOLS and name in self._tools:
            return self._run_operator_tool(name, input_dict)
        result = super().execute_tool(name, input_dict)
        if name == "python" and result.execution_uncertain:
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result

    def _run_delegated_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        readonly: bool,
        count_tool_call: bool,
        mark_uncertain_on_exception: bool,
    ) -> ToolResult:
        try:
            with self.tool_operation(
                readonly=readonly, count_tool_call=count_tool_call
            ):
                self.raise_if_cancelled()
                result = self._toolkit.execute_tool(name, arguments)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
            )
        except Exception:
            if mark_uncertain_on_exception:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain:
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result if self._include_images else replace(result, images=[])

    def _run_operator_tool(
        self,
        name: str,
        input_dict: dict[str, Any],
    ) -> ToolResult:
        declaration = self._tools.get(name)
        valid_args = True
        if declaration is not None:
            try:
                declaration.args_schema.model_validate(input_dict, strict=True)
            except ValidationError:
                valid_args = False
        return self._run_delegated_tool(
            name,
            input_dict,
            readonly=False,
            count_tool_call=valid_args,
            mark_uncertain_on_exception=True,
        )

    def _dispatch(self, run: _CellRun, name: str, arguments: dict[str, Any]) -> Any:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise ToolCancelled("Code-policy execution was cancelled")
        if len(run.calls) >= self._max_calls:
            raise CellCallLimitError("Primitive call budget exhausted for this cell")
        if not self._declarations[name].readonly:
            run.images = []
        call_index = len(run.calls) + 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._runner.cell,
            "call": call_index,
            "tool": name,
            "arguments": arguments,
        }
        try:
            result = self._execute_robot_call(name, arguments)
            result_dict = result.to_dict()
            entry["result"] = result_dict
            run.last_result = result_dict
            if self._include_images and result.images:
                images: list[bytes] = []
                size = 0
                for image in result.images[:MAX_IMAGES]:
                    if size + len(image) > MAX_IMAGE_BYTES:
                        break
                    images.append(image)
                    size += len(image)
                run.images = images
            verdict = finish_payload(name, result.data, is_error=result.is_error)
            if verdict is not None:
                run.verdict = verdict
                with self._scheduler.condition:
                    self._finish_result = verdict
                return TERMINATE_CELL
            interrupted_call = (
                bool(result.data.get("interrupted"))
                or result.data.get("code") == "tool_cancelled"
            )
            if interrupted_call:
                self._scheduler.cancel()
                raise ToolCancelled(
                    str(result.data.get("error") or "tool operation interrupted")
                )
            return result_dict
        except BaseException as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            run.calls.append(entry)
            with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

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
            result = self._run_captured_robot_call(name, arguments)
        except BaseException:
            if uncertain_on_error:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain or (
            uncertain_on_error
            and (
                bool(result.data.get("interrupted"))
                or result.data.get("code") == "tool_cancelled"
            )
        ):
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result

    def _run_captured_robot_call(
        self, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        parent = current_tool_call.get()
        if parent is None:
            return self._toolkit.execute_tool(name, arguments)

        state = parent.state
        child = ToolCallCapture(
            state,
            state.register_tool_call(
                planner_id=None,
                name=name,
                origin="program",
                arguments=Payload(
                    "rpent.tool_args", arguments, completeness="complete"
                ),
                source_ids={"rpent.parent_tool_call_id": parent.tool_call_id},
            ),
        )
        with child.bind():
            try:
                result = self._toolkit.execute_tool(name, arguments)
            except BaseException as exc:
                if not child.finished:
                    child.finish("failed", f"{type(exc).__name__}: {exc}")
                raise
            if not child.finished:
                child.finish("not_executed", str(result.data.get("error", "")))
            state.update_tool_call(
                child.tool_call_id,
                feedback=Payload(
                    "rpent.tool_result", result.to_dict(), completeness="complete"
                ),
            )
            return result

    def cancel_active_and_wait(self) -> None:
        """Pause admission, cancel Python and underlying robot calls, and wait."""
        with self._scheduler.condition:
            already_finished = (
                self._finish_result is not None
                and not self._scheduler.active
                and not self._scheduler.pending
            )
            if not already_finished:
                self._paused_underlying = True
        calls = self._scheduler.cancel()
        if already_finished:
            return
        try:
            self._toolkit.cancel_active_and_wait()
        except BaseException:
            with self._scheduler.condition:
                self._execution_uncertain = True
            raise
        finally:
            self._scheduler.wait(calls)

    def resume_calls(self) -> None:
        """Wait for active calls, resume underlying if paused by us, then reopen admission."""
        self.wait_for_calls()
        with self._scheduler.condition:
            if self._scheduler.closed:
                raise RuntimeError("Code-policy toolkit is closed")
            should_resume_underlying = self._paused_underlying
        if should_resume_underlying:
            self._toolkit.resume_calls()
            with self._scheduler.condition:
                self._paused_underlying = False
        super().resume_calls()

    def close(self) -> None:
        """Close admission, drain active calls, and restore underlying if paused by us."""
        calls = self._scheduler.cancel(close=True)
        need_drain = bool(calls)
        with self._scheduler.condition:
            if need_drain:
                self._paused_underlying = True
            need_resume = self._paused_underlying or need_drain
        try:
            if need_drain:
                try:
                    self._toolkit.cancel_active_and_wait()
                except BaseException:
                    with self._scheduler.condition:
                        self._execution_uncertain = True
                    raise
                finally:
                    self._scheduler.wait(calls)
        finally:
            for _ in range(2):
                with self._scheduler.condition:
                    if not (need_resume or self._paused_underlying):
                        break
                    need_resume = False
                    self._paused_underlying = False
                try:
                    self._toolkit.resume_calls()
                except Exception:
                    with self._scheduler.condition:
                        self._paused_underlying = True
                    logger.warning(
                        "Underlying toolkit resume_calls() raised during CodePolicyTools.close()",
                        exc_info=True,
                    )
                    break
