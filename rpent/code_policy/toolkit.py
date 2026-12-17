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

"""Planner tools for a Python session borrowing an existing robot toolkit."""

from __future__ import annotations

import inspect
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
    _CLOSE_WAIT_TIMEOUT_S,
    CellCancelHandle,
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


def _call_with_optional_timeout(
    fn: Callable[..., Any], timeout_s: float | None
) -> Any:
    """Invoke ``fn(timeout_s=...)`` when supported, else ``fn()``."""
    if timeout_s is None:
        return fn()
    try:
        params = inspect.signature(fn).parameters.values()
        accepts_timeout = any(
            p.name == "timeout_s" or p.kind is inspect.Parameter.VAR_KEYWORD
            for p in params
        )
    except (TypeError, ValueError):
        accepts_timeout = False
    return fn(timeout_s=timeout_s) if accepts_timeout else fn()


class CodePolicyCallLimitError(RuntimeError):
    """Raised when a Python cell exhausts its per-cell robot tool call budget."""


class CodePolicyTools(Toolkit):
    """Expose code execution without taking ownership of the robot toolkit.

    Python cells and operator requests are serialized at this boundary. Robot
    calls acquire only the underlying toolkit's scheduler, so each primitive
    retains its own validation, observation capture and cancellation semantics.
    An internal timeout while a robot call is in flight cancels the robot and
    resumes automatically once the cell finishes; an external stop waits for
    ``resume_calls``.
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
        if "python" in self._declarations:
            raise ValueError("Robot tools conflict with the code-policy API")
        self._include_images = include_images
        self._include_operator_tools = bool(include_operator_tools)
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir = Path(output_dir) / "code_policy"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._memo: dict[str, Any] = {}
        self._active_handle: CellCancelHandle | None = None
        self._in_flight_robot_call: bool = False
        self._internal_timeout_cancelled_robot: bool = False
        self._drain_incomplete: bool = False
        self._toolkit_drained: bool = True
        self._cancel_error: Exception | None = None
        self._cancel_epoch: int = 0
        self._calls = 0
        self._cell_calls: list[dict[str, Any]] = []
        self._images: list[bytes] = []
        self._last_result: dict[str, Any] | None = None
        self._finish_result: dict[str, Any] | None = None
        self._turn_lock = threading.Lock()
        self._execution_uncertain: bool = False
        self._act_call_limit_reached: bool = False
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.optional_state,
            memory=None,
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

    def has_underlying_tool(self, name: str) -> bool:
        """Return whether the underlying robot toolkit registers ``name``."""
        return self._underlying_tool(name) is not None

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
                with self._turn_lock:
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
        with self._turn_lock:
            return self._finish_result

    @property
    def memo(self) -> dict[str, Any]:
        """Return a deep copy of the committed cross-cell memo state."""
        with self._turn_lock:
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
        with self._turn_lock:
            uncertain = self._execution_uncertain
        with self._scheduler.condition:
            cancel_error = self._cancel_error
        return uncertain or (cancel_error is not None)

    @property
    def drain_incomplete(self) -> bool:
        """Return whether a cancelled cell drain failed to complete in time."""
        with self._turn_lock:
            return self._drain_incomplete

    def mark_drain_incomplete(self) -> None:
        """Record that an active cell drain did not complete cleanly."""
        with self._turn_lock:
            self._drain_incomplete = True

    def operator_tool_names(self) -> tuple[str, ...]:
        """Return sorted names of operator tools registered on the wrapped toolkit."""
        return tuple(
            sorted(
                item.name
                for item in self._toolkit.list_tools()
                if item.name in OPERATOR_TOOLS
            )
        )

    def operator_tools(self) -> list[Tool]:
        """Return Tool declarations from the wrapped toolkit for available operator tools."""
        by_name = {
            item.name: item
            for item in self._toolkit.list_tools()
            if item.name in OPERATOR_TOOLS
        }
        return [by_name[name] for name in sorted(by_name)]

    def execute_operator_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate and execute one operator tool directly on the wrapped toolkit."""
        if name not in OPERATOR_TOOLS:
            raise ValueError(f"{name!r} is not an operator tool")
        if self._underlying_tool(name) is None:
            raise ValueError(
                f"Operator tool {name!r} is not registered on the wrapped toolkit"
            )
        return self._run_operator_tool(name, dict(arguments), count_tool_call=False)

    def _after_python_cell(
        self,
        code: str,
        result: dict[str, Any],
        verdict: dict[str, Any] | None,
    ) -> None:
        """Hook invoked after persisting a Python cell result."""

    def _on_python_cell_exception(
        self, code: str, cell_before: int, exc: Exception
    ) -> None:
        """Hook invoked when executing a Python cell raises an unexpected exception."""

    @tool(uncertain_on_error=False)
    def python(self, code: str) -> ToolResult:
        """Execute Python with the robot API `robo` in a stateless cell.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        cell_before = self._runner.cell
        try:
            self._calls = 0
            with self._scheduler.condition:
                self._cell_calls = []
            self._images = []
            self._last_result = None
            with self._turn_lock:
                self._finish_result = None
            handle = CellCancelHandle()
            with self._scheduler.condition:
                if self._scheduler.paused or self._scheduler.closed:
                    handle.cancel("Python execution cancelled")
                self._active_handle = handle
            memo_in = self.memo
            started = time.perf_counter()
            try:
                result = self._runner.execute(
                    code,
                    memo=memo_in,
                    timeout_s=self._timeout_s,
                    cancel_handle=handle,
                )
            finally:
                with self._scheduler.condition:
                    self._active_handle = None
                    internal_timeout_robot = self._internal_timeout_cancelled_robot
                    self._internal_timeout_cancelled_robot = False
                    can_auto_resume = (
                        internal_timeout_robot
                        and not self._scheduler.paused
                        and not self._scheduler.closed
                        and self._cancel_error is None
                    )
                if can_auto_resume:
                    resumed = self._toolkit.resume_calls(
                        timeout_s=_CLOSE_WAIT_TIMEOUT_S
                    )
                    if resumed is not False:
                        with self._scheduler.condition:
                            self._toolkit_drained = True
            elapsed_s = float(result.get("elapsed_s", time.perf_counter() - started))
            with self._turn_lock:
                verdict = None if result["interrupted"] else self._finish_result
                self._finish_result = verdict
                if verdict is not None or (
                    not result["interrupted"] and result["exception"] is None
                ):
                    if isinstance(result.get("memo"), dict):
                        self._memo = deepcopy(result["memo"])
            result.update(
                memo=self.memo,
                primitive_call_count=self._calls,
                elapsed_s=elapsed_s,
                last_tool_result=self._last_result,
                finished=verdict is not None,
            )
            result_path = self._output_dir / f"cell_{result['cell']:06d}.json"
            result_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
                encoding="utf-8",
            )
            self._after_python_cell(code, result, verdict)
            if verdict is not None:
                # Planners end on the finish payload; later cells are rejected.
                self._scheduler.cancel(close=True)
                return ToolResult(data=verdict, images=self._images)
            return ToolResult(data=result, images=self._images)
        except Exception as exc:
            self._on_python_cell_exception(code, cell_before, exc)
            raise

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch for python and registered operator tools."""
        if name in OPERATOR_TOOLS and name in self._tools:
            return self._execute_operator_tool(name, input_dict)
        return super().execute_tool(name, input_dict)

    def _run_operator_tool(
        self,
        name: str,
        input_dict: dict[str, Any],
        *,
        count_tool_call: bool,
    ) -> ToolResult:
        declaration = self._tools.get(name) or self._underlying_tool(name)
        valid_args = True
        if declaration is not None:
            try:
                declaration.args_schema.model_validate(input_dict, strict=True)
            except ValidationError:
                valid_args = False
        try:
            with self.tool_operation(
                readonly=False, count_tool_call=count_tool_call and valid_args
            ):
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
        return result if self._include_images else replace(result, images=[])

    def _execute_operator_tool(
        self, name: str, input_dict: dict[str, Any]
    ) -> ToolResult:
        return self._run_operator_tool(name, input_dict, count_tool_call=True)

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise RuntimeError("Code-policy execution was cancelled")
        if self._calls >= self._max_calls:
            with self._turn_lock:
                self._act_call_limit_reached = True
            raise CodePolicyCallLimitError(
                "Primitive call budget exhausted for this cell"
            )
        if not self._declarations[name].readonly:
            self._images = []
        self._calls += 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._runner.cell,
            "call": self._calls,
            "tool": name,
            "arguments": arguments,
        }
        try:
            with self._scheduler.condition:
                if self._scheduler.paused or self._scheduler.closed:
                    raise RuntimeError("Code-policy execution was cancelled")
                self._in_flight_robot_call = True
            try:
                result = self._execute_robot_call(name, arguments)
            finally:
                with self._scheduler.condition:
                    self._in_flight_robot_call = False
            self._last_result = result.to_dict()
            if verdict := finish_payload(name, result.data, is_error=result.is_error):
                with self._turn_lock:
                    self._finish_result = verdict
            entry["result"] = self._last_result
            if self._include_images and result.images:
                images = []
                size = 0
                for image in result.images[:MAX_IMAGES]:
                    if size + len(image) > MAX_IMAGE_BYTES:
                        break
                    images.append(image)
                    size += len(image)
                self._images = images
            if result.data.get("interrupted"):
                with self._scheduler.condition:
                    handle = self._active_handle
                    is_internal = self._internal_timeout_cancelled_robot
                if handle is not None:
                    handle.cancel("Python execution cancelled")
                if not is_internal:
                    self._scheduler.cancel()
            with self._turn_lock:
                finished = self._finish_result is not None
            return None if finished else self._last_result
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            with self._scheduler.condition:
                self._cell_calls.append(entry)
            with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def _snapshot_cell_calls(self) -> list[dict[str, Any]]:
        """Return a thread-safe shallow snapshot of calls recorded for the active cell."""
        with self._scheduler.condition:
            return list(self._cell_calls)

    def _execute_robot_call_raw(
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

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return self._execute_robot_call_raw(name, arguments)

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
            return self._scheduler.condition.wait_for(_ready, timeout=max(0.0, timeout_s))

    def _on_cell_timeout(self, handle: CellCancelHandle) -> None:
        """Cancel the underlying robot toolkit only when a robot call is in flight for ``handle``."""
        with self._scheduler.condition:
            if self._active_handle is not handle or not self._in_flight_robot_call:
                return
            self._internal_timeout_cancelled_robot = True
            self._toolkit_drained = False
        try:
            raw = _call_with_optional_timeout(
                self._toolkit.cancel_active_and_wait, _CLOSE_WAIT_TIMEOUT_S
            )
        except Exception as exc:
            with self._scheduler.condition:
                self._cancel_error = exc
                self._toolkit_drained = False
        else:
            drained = True if raw is None else bool(raw)
            with self._scheduler.condition:
                self._toolkit_drained = drained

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
            raw_toolkit_drained = _call_with_optional_timeout(
                self._toolkit.cancel_active_and_wait, remaining
            )
            toolkit_drained = (
                True if raw_toolkit_drained is None else bool(raw_toolkit_drained)
            )
            with self._scheduler.condition:
                self._toolkit_drained = toolkit_drained
        except Exception as exc:
            with self._scheduler.condition:
                self._toolkit_drained = False
                self._cancel_error = exc
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        drained = self._wait_calls_bounded(calls, timeout_s=remaining)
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
        if self.drain_incomplete:
            return False
        if timeout_s is not None:
            deadline: float | None = time.monotonic() + timeout_s
            if not self._wait_calls_bounded(timeout_s=timeout_s):
                return False
        else:
            deadline = None
            self.wait_for_calls()
        if self.drain_incomplete:
            return False
        with self._scheduler.condition:
            if self._scheduler.closed:
                return False
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            was_paused = self._scheduler.paused
            epoch = self._cancel_epoch
        if deadline is not None:
            remaining = max(0.0, deadline - time.monotonic())
            resumed = _call_with_optional_timeout(
                self._toolkit.resume_calls, remaining
            )
        else:
            resumed = self._toolkit.resume_calls()
        if resumed is False:
            return False
        if not was_paused:
            return True
        repause = False
        cancel_error: Exception | None = None
        with self._scheduler.condition:
            if self._scheduler.closed or self._cancel_epoch != epoch:
                repause = True
            elif self._cancel_error is not None:
                repause = True
                cancel_error = self._cancel_error
            elif self._scheduler.active or self._scheduler.pending:
                repause = True
            else:
                super().resume_calls()
                self._toolkit_drained = True
                return True
        if repause:
            _call_with_optional_timeout(self._toolkit.cancel_active_and_wait, 0.0)
            if cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from cancel_error
        return False

    def close(self, timeout_s: float = _CLOSE_WAIT_TIMEOUT_S) -> None:
        """Release code resources, leaving robot finalization to the run owner."""
        with self._scheduler.condition:
            self._cancel_epoch += 1
            handle = self._active_handle
        if handle is not None:
            handle.cancel("Python execution cancelled")
        unreaped = self.drain_incomplete
        self._scheduler.cancel(close=True)
        deadline = time.monotonic() + timeout_s
        try:
            if unreaped:
                logger.warning(
                    "Cell drain did not complete cleanly; skipping waiting for active "
                    "calls during close"
                )
                with self._scheduler.condition:
                    cancel_error = self._cancel_error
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
                _call_with_optional_timeout(self._toolkit.resume_calls, resume_timeout)
            except Exception:
                logger.warning(
                    "Underlying toolkit resume_calls() raised during CodePolicyTools.close()",
                    exc_info=True,
                )
