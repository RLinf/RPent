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
import threading
import time
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rpent.code_policy.runtime import (
    CLOSE_WAIT_TIMEOUT_S,
    TERMINATE_CELL,
    CellCallLimitError,
    CellCancelHandle,
    CellOutcome,
    CellResult,
    CellRunner,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import Tool, ToolResult, finish_payload, tool
from rpent.tools.toolkit import ToolCancelled, Toolkit, ToolLimitExceeded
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


def _run_bounded(fn: Callable[[], Any], timeout_s: float | None) -> bool:
    """Run ``fn()`` synchronously if unbounded, or on a daemon thread up to ``timeout_s``."""
    if timeout_s is None:
        fn()
        return True
    done = threading.Event()
    errors: list[BaseException] = []

    def _target() -> None:
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    threading.Thread(target=_target, daemon=True).start()
    if not done.wait(max(0.0, timeout_s)):
        return False
    if errors:
        raise errors[0]
    return True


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
        self._memo: dict[str, Any] = {}
        self._active_handle: CellCancelHandle | None = None
        self._cell_epoch: int = 0
        self._in_flight_robot_call: bool = False
        self._in_flight_epoch: int | None = None
        self._timeout_draining: bool = False
        self._internal_timeout_cancelled_robot: bool = False
        self._drain_incomplete: bool = False
        self._toolkit_drained: bool = True
        self._cancel_error: Exception | None = None
        self._cancel_epoch: int = 0
        self._calls = 0
        self._cell_calls: list[dict[str, Any]] = []
        self._images: list[bytes] = []
        self._last_result: dict[str, Any] | None = None
        self._pending_finish_result: dict[str, Any] | None = None
        self._finish_result: dict[str, Any] | None = None
        self._execution_uncertain: bool = False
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
            dispatch=self._dispatch,
            workspace=self._output_dir,
            on_timeout=self._on_cell_timeout,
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

    def _underlying_tool(self, name: str) -> Tool | None:
        return self._toolkit.get_tool(name)

    def has_readonly_underlying_tool(self, name: str) -> bool:
        """Return whether ``name`` is registered on the robot toolkit as readonly."""
        declaration = self._underlying_tool(name)
        return declaration is not None and declaration.readonly

    def execute_host_tool(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute a readonly host-side tool on the underlying toolkit without exposing it to the planner."""
        declaration = self._underlying_tool(name)
        if declaration is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        if not declaration.readonly:
            raise ValueError(
                f"execute_host_tool only permits readonly tools, got {name!r}"
            )
        try:
            operation = self._scheduler.acquire(
                readonly=True,
                count_tool_call=False,
            )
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
        try:
            self.raise_if_cancelled()
            result = self._toolkit.execute_tool(name, dict(arguments))
            if result.execution_uncertain:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            return result if self._include_images else replace(result, images=[])
        except ToolCancelled as exc:
            return ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
            )
        finally:
            self._scheduler.release(operation)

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
            return self._execution_uncertain or (self._cancel_error is not None)

    @property
    def drain_incomplete(self) -> bool:
        """Return whether a cancelled cell drain failed to complete in time."""
        with self._scheduler.condition:
            return self._drain_incomplete

    def mark_drain_incomplete(self) -> None:
        """Record that an active cell drain did not complete cleanly."""
        with self._scheduler.condition:
            self._drain_incomplete = True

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
        cell_before = self._runner.cell
        self._on_cell_started()
        try:
            with self._scheduler.condition:
                self._cell_epoch += 1
                start_cancel_epoch = self._cancel_epoch
                self._calls = 0
                self._cell_calls = []
                self._images = []
                self._last_result = None
                self._pending_finish_result = None
                if not self._latch_finish:
                    self._finish_result = None
                handle = CellCancelHandle()
                if self._scheduler.paused or self._scheduler.closed:
                    handle.cancel("Python execution cancelled")
                self._active_handle = handle
                memo_in = deepcopy(self._memo)
            try:
                cell_result = self._runner.execute(
                    code,
                    memo=memo_in,
                    timeout_s=self._timeout_s,
                    cancel_handle=handle,
                )
            finally:
                with self._scheduler.condition:
                    self._active_handle = None
                    if self._timeout_draining:
                        # Do not rely on _toolkit_drained=False; _on_cell_timeout() can overwrite it.
                        if not self._scheduler.condition.wait_for(
                            lambda: not self._timeout_draining,
                            timeout=CLOSE_WAIT_TIMEOUT_S,
                        ):
                            self._drain_incomplete = True
                            self._execution_uncertain = True
                    internal_timeout_robot = self._internal_timeout_cancelled_robot
                    self._internal_timeout_cancelled_robot = False
                    can_auto_resume = (
                        internal_timeout_robot
                        and not self._drain_incomplete
                        and not self._timeout_draining
                        and not self._scheduler.closed
                        and self._cancel_error is None
                        and self._cancel_epoch == start_cancel_epoch
                    )
                if can_auto_resume:
                    try:
                        resumed = _run_bounded(
                            self._toolkit.resume_calls, CLOSE_WAIT_TIMEOUT_S
                        )
                    except Exception:
                        resumed = False
                        logger.warning(
                            "Underlying toolkit resume_calls() raised during auto-resume",
                            exc_info=True,
                        )
                    repause = False
                    with self._scheduler.condition:
                        if (
                            resumed
                            and not self._drain_incomplete
                            and not self._timeout_draining
                            and not self._scheduler.closed
                            and self._cancel_error is None
                            and self._cancel_epoch == start_cancel_epoch
                        ):
                            self._scheduler.paused = False
                            self._toolkit_drained = True
                        else:
                            self._toolkit_drained = False
                            if not resumed:
                                self._drain_incomplete = True
                                self._execution_uncertain = True
                            if resumed and self._cancel_epoch != start_cancel_epoch:
                                repause = True
                    if repause:
                        try:
                            if not _run_bounded(
                                self._toolkit.cancel_active_and_wait,
                                CLOSE_WAIT_TIMEOUT_S,
                            ):
                                with self._scheduler.condition:
                                    self._toolkit_drained = False
                                    self._drain_incomplete = True
                                    self._execution_uncertain = True
                        except Exception:
                            with self._scheduler.condition:
                                self._toolkit_drained = False
                                self._drain_incomplete = True
                                self._execution_uncertain = True
                            logger.warning(
                                "Underlying toolkit cancel_active_and_wait() raised during auto-resume repause",
                                exc_info=True,
                            )

            if cell_result.memo_error:
                logger.warning(
                    "Cell %d terminated with invalid memo: %s",
                    cell_result.cell_id,
                    cell_result.memo_error,
                )

            with self._scheduler.condition:
                verdict = (
                    None if cell_result.interrupted else self._pending_finish_result
                )
                self._pending_finish_result = None
                if verdict is not None:
                    self._finish_result = verdict
                elif not self._latch_finish:
                    self._finish_result = None
                if cell_result.outcome in (
                    CellOutcome.COMPLETED,
                    CellOutcome.TERMINATED,
                ) and isinstance(cell_result.memo, dict):
                    self._memo = deepcopy(cell_result.memo)
                committed_memo = deepcopy(self._memo)
                calls_snapshot = tuple(self._cell_calls)
                call_count = self._calls
                last_result = self._last_result
                images = list(self._images)
                if self._cancel_error is not None:
                    self._execution_uncertain = True

            payload = cell_result.to_dict()
            payload.update(
                memo=committed_memo,
                primitive_call_count=call_count,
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
            with self._scheduler.condition:
                calls_snapshot = tuple(self._cell_calls)
                if self._runner.cell > cell_before or calls_snapshot:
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
        try:
            with self.tool_operation(readonly=False, count_tool_call=valid_args):
                self.raise_if_cancelled()
                result = self._toolkit.execute_tool(name, input_dict)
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
            with self._scheduler.condition:
                self._execution_uncertain = True
            raise
        if result.execution_uncertain:
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result if self._include_images else replace(result, images=[])

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise RuntimeError("Code-policy execution was cancelled")
            call_handle = self._active_handle
            if call_handle is not None and call_handle.cancelled:
                raise RuntimeError("Code-policy execution was cancelled")
            if self._calls >= self._max_calls:
                raise CellCallLimitError(
                    "Primitive call budget exhausted for this cell"
                )
            if not self._declarations[name].readonly:
                self._images = []
            self._calls += 1
            call_index = self._calls
            call_epoch = self._cell_epoch
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._runner.cell,
            "call": call_index,
            "tool": name,
            "arguments": arguments,
        }
        try:
            with self._scheduler.condition:
                if self._scheduler.paused or self._scheduler.closed:
                    raise RuntimeError("Code-policy execution was cancelled")
                if call_handle is not None and call_handle.cancelled:
                    raise RuntimeError("Code-policy execution was cancelled")
                if call_epoch != self._cell_epoch:
                    raise RuntimeError("Code-policy execution was cancelled")
                self._in_flight_robot_call = True
                self._in_flight_epoch = call_epoch
            try:
                result = self._execute_robot_call(name, arguments)
            finally:
                with self._scheduler.condition:
                    if self._in_flight_epoch == call_epoch:
                        self._in_flight_robot_call = False
                        self._in_flight_epoch = None
            result_dict = result.to_dict()
            entry["result"] = result_dict
            verdict = finish_payload(name, result.data, is_error=result.is_error)
            images: list[bytes] | None = None
            if self._include_images and result.images:
                images = []
                size = 0
                for image in result.images[:MAX_IMAGES]:
                    if size + len(image) > MAX_IMAGE_BYTES:
                        break
                    images.append(image)
                    size += len(image)
            interrupted_call = bool(result.data.get("interrupted"))
            stale_call = False
            with self._scheduler.condition:
                if call_epoch != self._cell_epoch:
                    stale_call = True
                else:
                    self._last_result = result_dict
                    if images is not None:
                        self._images = images
                    if verdict is not None:
                        self._pending_finish_result = verdict
                    handle = self._active_handle if interrupted_call else None
                    is_internal = self._internal_timeout_cancelled_robot
            if stale_call:
                raise RuntimeError("Code-policy execution was cancelled")
            if interrupted_call:
                if handle is not None:
                    handle.cancel("Python execution cancelled")
                if not is_internal:
                    self._scheduler.cancel()
            return TERMINATE_CELL if verdict is not None else result_dict
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            with self._scheduler.condition:
                if call_epoch == self._cell_epoch:
                    self._cell_calls.append(entry)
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
        with self._scheduler.condition:
            has_cancel_err = self._cancel_error is not None
            if result.execution_uncertain or (
                uncertain_on_error
                and (
                    bool(result.data.get("interrupted"))
                    or result.data.get("code") == "tool_cancelled"
                    or has_cancel_err
                )
            ):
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

    def _wait_calls_bounded(
        self, calls: list[Any] | None = None, *, timeout_s: float | None = None
    ) -> bool:
        def _ready() -> bool:
            if calls is None:
                return not self._scheduler.active and not self._scheduler.pending
            return all(call.done for call in calls)

        with self._scheduler.condition:
            if timeout_s is None:
                self._scheduler.condition.wait_for(_ready)
                return True
            return self._scheduler.condition.wait_for(
                _ready, timeout=max(0.0, timeout_s)
            )

    def _on_cell_timeout(self, handle: CellCancelHandle) -> None:
        """Cancel queued cells and the underlying robot toolkit when a robot call is in flight."""
        with self._scheduler.condition:
            if self._active_handle is not handle or not self._in_flight_robot_call:
                return
            self._internal_timeout_cancelled_robot = True
            self._toolkit_drained = False
            self._timeout_draining = True
        self._scheduler.cancel()
        try:
            drained = _run_bounded(
                self._toolkit.cancel_active_and_wait, CLOSE_WAIT_TIMEOUT_S
            )
        except Exception as exc:
            with self._scheduler.condition:
                self._cancel_error = exc
                self._toolkit_drained = False
                self._drain_incomplete = True
                self._execution_uncertain = True
                self._timeout_draining = False
                self._scheduler.condition.notify_all()
        else:
            with self._scheduler.condition:
                self._toolkit_drained = drained
                if not drained:
                    self._drain_incomplete = True
                    self._execution_uncertain = True
                self._timeout_draining = False
                self._scheduler.condition.notify_all()

    def cancel_active_and_wait(self, timeout_s: float | None = None) -> bool:
        """Stop Python and drain its callbacks and underlying physical operations."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._scheduler.condition:
            self._cancel_epoch += 1
            handle = self._active_handle
        if handle is not None:
            handle.cancel("Python execution cancelled")
        calls = self._scheduler.cancel()
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            toolkit_drained = _run_bounded(
                self._toolkit.cancel_active_and_wait, remaining
            )
            with self._scheduler.condition:
                self._toolkit_drained = toolkit_drained
                if not toolkit_drained:
                    self._drain_incomplete = True
                    self._execution_uncertain = True
        except Exception as exc:
            with self._scheduler.condition:
                self._toolkit_drained = False
                self._cancel_error = exc
                self._execution_uncertain = True
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        drained = self._wait_calls_bounded(calls, timeout_s=remaining)
        if not drained:
            with self._scheduler.condition:
                self._drain_incomplete = True
                self._execution_uncertain = True
        with self._scheduler.condition:
            cancel_error = self._cancel_error
            toolkit_drained = self._toolkit_drained
        if cancel_error is not None:
            raise RuntimeError("Code-policy robot cancellation failed") from (
                cancel_error
            )
        return drained and toolkit_drained

    def resume_calls(self, timeout_s: float | None = None) -> bool:
        """Resume a drained session."""
        with self._scheduler.condition:
            if self._drain_incomplete or self._timeout_draining:
                return False
        if timeout_s is not None:
            deadline: float | None = time.monotonic() + timeout_s
            if not self._wait_calls_bounded(timeout_s=timeout_s):
                # Align with post-resume timeout below: sticky _drain_incomplete routes close() to unreaped (unlike cancel_active_and_wait).
                with self._scheduler.condition:
                    self._toolkit_drained = False
                    self._drain_incomplete = True
                    self._execution_uncertain = True
                return False
        else:
            deadline = None
            self.wait_for_calls()
        with self._scheduler.condition:
            if (
                self._drain_incomplete
                or self._timeout_draining
                or self._scheduler.closed
            ):
                return False
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            was_paused = self._scheduler.paused
            epoch = self._cancel_epoch
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            resumed = _run_bounded(self._toolkit.resume_calls, remaining)
        except Exception as exc:
            if (
                isinstance(exc, RuntimeError)
                and str(exc) == "Wait for tool cleanup before resuming."
            ):
                raise
            logger.warning(
                "Underlying toolkit resume_calls() raised during resume",
                exc_info=True,
            )
            with self._scheduler.condition:
                self._toolkit_drained = False
                self._drain_incomplete = True
                self._execution_uncertain = True
            return False
        if not resumed:
            with self._scheduler.condition:
                self._toolkit_drained = False
                self._drain_incomplete = True
                self._execution_uncertain = True
            return False
        repause = False
        cancel_error: Exception | None = None
        with self._scheduler.condition:
            if (
                self._drain_incomplete
                or self._timeout_draining
                or self._scheduler.closed
                or self._cancel_epoch != epoch
            ):
                repause = True
            elif self._cancel_error is not None:
                repause = True
                cancel_error = self._cancel_error
            elif was_paused and (self._scheduler.active or self._scheduler.pending):
                repause = True
            else:
                if was_paused:
                    super().resume_calls()
                self._toolkit_drained = True
                return True
        if repause:
            repause_timeout = (
                remaining
                if remaining is not None and remaining > 0
                else CLOSE_WAIT_TIMEOUT_S
            )
            try:
                if not _run_bounded(
                    self._toolkit.cancel_active_and_wait, repause_timeout
                ):
                    with self._scheduler.condition:
                        self._toolkit_drained = False
                        self._drain_incomplete = True
                        self._execution_uncertain = True
            except Exception:
                with self._scheduler.condition:
                    self._toolkit_drained = False
                    self._drain_incomplete = True
                    self._execution_uncertain = True
                logger.warning(
                    "Underlying toolkit cancel_active_and_wait() raised during repause",
                    exc_info=True,
                )
            if cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from cancel_error
        return False

    def close(self, timeout_s: float = CLOSE_WAIT_TIMEOUT_S) -> None:
        """Release code resources, leaving robot finalization to the run owner."""
        with self._scheduler.condition:
            self._cancel_epoch += 1
            handle = self._active_handle
            unreaped = self._drain_incomplete
            cancel_error = self._cancel_error
        if handle is not None:
            handle.cancel("Python execution cancelled")
        self._scheduler.cancel(close=True)
        deadline = time.monotonic() + timeout_s
        try:
            if unreaped:
                logger.warning(
                    "Cell drain did not complete cleanly; skipping waiting for active "
                    "calls during close"
                )
                if cancel_error is not None:
                    raise RuntimeError(
                        "Code-policy robot cancellation failed"
                    ) from cancel_error
            else:
                self.cancel_active_and_wait(timeout_s=timeout_s)
        finally:
            # The original toolkit remains available to operator verdict/recipe hooks.
            resume_timeout = (
                min(0.5, max(0.0, timeout_s))
                if unreaped
                else max(0.0, deadline - time.monotonic())
            )
            try:
                _run_bounded(self._toolkit.resume_calls, resume_timeout)
            except Exception:
                logger.warning(
                    "Underlying toolkit resume_calls() raised during CodePolicyTools.close()",
                    exc_info=True,
                )
