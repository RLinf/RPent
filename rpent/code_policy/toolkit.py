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

import json
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

from rpent.code_policy.runtime import CodeSession
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import Tool, ToolResult, finish_payload, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("code_policy")

MEMORY_TOOLS = frozenset({"read_text_file", "write_text_file", "list_dir"})
# Operator requests wait for a person, which can outlast a cell's time limit.
OPERATOR_TOOLS = frozenset({"request_scene_reset", "request_operator_verdict"})
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024


def _summarize_for_log(value: Any) -> Any:
    """Replace bulky inline ndarray base64 blobs with metadata before logging."""
    if isinstance(value, dict):
        if len(value) == 1 and "__ndarray__" in value:
            spec = value["__ndarray__"]
            if isinstance(spec, dict) and isinstance(spec.get("b64"), str):
                return {
                    "__ndarray__": {
                        "dtype": spec.get("dtype"),
                        "shape": spec.get("shape"),
                        "b64_bytes": len(spec["b64"]),
                    }
                }
        return {key: _summarize_for_log(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_summarize_for_log(item) for item in value]
    return value


class CodePolicyTools(Toolkit):
    """Expose code execution without taking ownership of the robot toolkit.

    Python cells and operator requests are serialized at this boundary. Robot
    calls acquire only the underlying toolkit's scheduler, so each primitive
    retains its own validation, observation capture and cancellation semantics.
    A worker timeout or crash resumes automatically once the robot drains; an
    external stop waits for ``resume_calls``.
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
        exclude_tools: Iterable[str] = (),
        data_tool_prefix: str | None = "data_",
        finish_any_tool: bool = False,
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
        self._data_prefix = data_tool_prefix
        self._data_declarations: dict[str, Tool] = {}
        if data_tool_prefix:
            for name, declaration in self._declarations.items():
                if (
                    name not in OPERATOR_TOOLS
                    and name.startswith(data_tool_prefix)
                    and len(name) > len(data_tool_prefix)
                ):
                    self._data_declarations[name] = declaration
        self._finish_any_tool = bool(finish_any_tool)
        self._include_images = include_images
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir = Path(output_dir) / "code_policy"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._stop: Literal["internal", "external"] | None = None
        self._cancel_error: Exception | None = None
        self._calls = 0
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._images: list[bytes] = []
        self._last_result: dict[str, Any] | None = None
        self._finish_result: dict[str, Any] | None = None
        self._cell_calls: list[dict[str, Any]] = []
        self._last_cell_calls: list[dict[str, Any]] = []
        self._last_cell_result: dict[str, Any] | None = None
        self._python_run_seq = 0
        self._on_act_completed: (
            Callable[
                [
                    dict[str, Any],
                    Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
                ],
                None,
            ]
            | None
        ) = None
        self._on_act_started: (
            Callable[
                [
                    dict[str, Any],
                    Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
                ],
                None,
            ]
            | None
        ) = None
        self._on_act_step: (
            Callable[[dict[str, Any], Mapping[str, Any]], None] | None
        ) = None
        self._on_act_finished: Callable[[dict[str, Any]], None] | None = None
        self._active_act_lock = threading.Lock()
        self._active_act_context: dict[str, Any] | None = None
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.state,
            memory=None,
        )
        data_tool_params = (
            {
                name.removeprefix(data_tool_prefix): list(
                    declaration.args_schema.model_fields
                )
                for name, declaration in self._data_declarations.items()
            }
            if data_tool_prefix and self._data_declarations
            else None
        )
        self._session = CodeSession(
            tools=[item.name for item in self.robot_tools()],
            dispatch=self._dispatch,
            workspace=self._output_dir,
            on_interrupt=self._stop_robot,
            data_tools=data_tool_params,
            data_prefix=data_tool_prefix or "data_",
            finish_any_tool=self._finish_any_tool,
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.python)
        for declaration in self._declarations.values():
            if declaration.name in OPERATOR_TOOLS:
                self.add_tool(
                    replace(
                        declaration,
                        handler=partial(self._request_operator, declaration.name),
                        readonly=False,
                    )
                )

    def robot_tools(self) -> tuple[Tool, ...]:
        """Return the original declarations available through the ``robo`` proxy."""
        return tuple(
            item
            for item in self._declarations.values()
            if item.name not in OPERATOR_TOOLS
            and item.name not in self._data_declarations
        )

    def data_tools(self) -> tuple[Tool, ...]:
        """Return declarations exposed through the ``data`` proxy."""
        return tuple(self._data_declarations.values())

    @property
    def data_tool_prefix(self) -> str | None:
        """Return the prefix stripped when binding ``data.<name>`` helpers."""
        return self._data_prefix

    @property
    def underlying_toolkit(self) -> Toolkit:
        """Return the borrowed underlying robot toolkit."""
        return self._toolkit

    def has_underlying_tool(self, name: str) -> bool:
        """Return whether the borrowed toolkit registers ``name``."""
        return any(item.name == name for item in self._toolkit.list_tools())

    def execute_host_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> ToolResult:
        """Invoke a host-only tool directly on the borrowed underlying toolkit."""
        return self._toolkit.execute_tool(name, dict(arguments or {}))

    @property
    def last_cell_calls(self) -> list[dict[str, Any]]:
        """Return the ordered ``robo.*`` call records from the latest cell."""
        return list(self._last_cell_calls)

    @property
    def last_cell_result(self) -> dict[str, Any] | None:
        """Return the raw execution metadata dictionary from the latest cell."""
        return (
            dict(self._last_cell_result) if self._last_cell_result is not None else None
        )

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the terminal ``_finish`` payload if the session has finished."""
        return dict(self._finish_result) if self._finish_result is not None else None

    @property
    def namespace_epoch(self) -> int:
        """Return how many times the worker namespace has been reset."""
        return self._session.namespace_epoch

    @property
    def current_cell(self) -> int:
        """Return the current cell index in the Python worker."""
        return self._session.cell

    def set_act_completed_hook(
        self,
        callback: (
            Callable[
                [
                    dict[str, Any],
                    Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
                ],
                None,
            ]
            | None
        ),
    ) -> None:
        """Register an optional post-ACT callback for asynchronous observation."""
        self._on_act_completed = callback

    def set_act_step_hooks(
        self,
        *,
        on_act_started: (
            Callable[
                [
                    dict[str, Any],
                    Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
                ],
                None,
            ]
            | None
        ) = None,
        on_act_step: Callable[[dict[str, Any], Mapping[str, Any]], None] | None = None,
        on_act_finished: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Register optional mid-ACT lifecycle and per-step observation callbacks."""
        self._on_act_started = on_act_started
        self._on_act_step = on_act_step
        self._on_act_finished = on_act_finished
        self._toolkit.set_act_step_observer(
            self._forward_act_step if on_act_step is not None else None
        )

    def _forward_act_step(self, step_payload: Mapping[str, Any]) -> None:
        hook = self._on_act_step
        if hook is None:
            return
        with self._active_act_lock:
            ctx = self._active_act_context
        if ctx is None:
            return
        hook(ctx, step_payload)

    def interrupt_cell_for_replan(
        self, reason: str, *, cell: int | None = None
    ) -> bool:
        """Interrupt the active Python cell so the planner can re-observe and replan."""
        return self._session.interrupt_cell(reason, cell=cell)

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Sample live RGB observation PNGs from the underlying robot toolkit."""
        return self._toolkit.capture_live_observation_images()

    def refresh_observation_for_replan(self) -> bool:
        """Refresh cached boundary state before replanning after a planning interrupt."""
        return self._toolkit.refresh_observation_for_replan()

    @property
    def timeout_s(self) -> float:
        """Return the per-cell wall-clock limit in seconds."""
        return self._timeout_s

    @property
    def max_calls(self) -> int:
        """Return the per-cell ``robo.*`` call limit."""
        return self._max_calls

    @property
    def max_data_bytes(self) -> int:
        """Return the observation retention budget declared by the wrapped toolkit."""
        return self._toolkit.max_data_bytes

    @tool
    def python(self, code: str) -> ToolResult:
        """Execute Python with the robot API `robo` in a persistent session.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        self._python_run_seq += 1
        self._calls = 0
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._images = []
        self._last_result = None
        self._cell_calls = []
        self._last_cell_calls = []
        self._last_cell_result = None
        result = self._session.execute(code, timeout_s=self._timeout_s)
        execution_uncertain = (
            self._cell_execution_uncertain or self._cancel_error is not None
        )
        result.update(
            primitive_call_count=self._calls,
            act_call_limit_reached=self._act_call_limit_reached,
            last_tool_result=self._last_result,
            finished=self._finish_result is not None,
        )
        self._last_cell_calls = list(self._cell_calls)
        self._last_cell_result = dict(result)
        result_path = self._output_dir / f"cell_{result['cell']:06d}.json"
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        if self._finish_result is not None:
            # Planners end on the finish payload; later cells are rejected.
            self._scheduler.cancel(close=True)
            return ToolResult(
                data=self._finish_result,
                images=self._images,
                execution_uncertain=execution_uncertain,
            )
        return ToolResult(
            data=result,
            images=self._images,
            execution_uncertain=execution_uncertain,
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch, then recover an interrupted Python session."""
        run_before = self._python_run_seq
        result = super().execute_tool(name, input_dict)
        if name == "python":
            if self._python_run_seq == run_before:
                self._last_cell_calls = []
                self._last_cell_result = None
            elif result.data.get("namespace_reset"):
                # Resume only after Toolkit has released the active cell.
                self._resume(external=False)
        return result

    def _request_operator(self, name: str, **arguments: Any) -> ToolResult:
        result = self._toolkit.execute_tool(name, arguments)
        return result if self._include_images else replace(result, images=[])

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise RuntimeError("Code-policy execution was cancelled")
        # Preserve the last observation and receipt until a new cell is planned.
        if self._last_result and self._last_result.get("replan_required") is True:
            raise RuntimeError(
                "Replan from the last observation before calling another tool"
            )
        if name in self._data_declarations:
            return self._dispatch_data(name, arguments)
        if not self._declarations[name].readonly:
            self._images = []
        if self._calls >= self._max_calls:
            self._act_call_limit_reached = True
            raise RuntimeError("Primitive call budget exhausted for this cell")
        self._calls += 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._session.cell,
            "call": self._calls,
            "tool": name,
            "arguments": arguments,
        }
        declaration = self._declarations[name]
        uncertain_on_error = (
            not declaration.readonly
            if declaration.uncertain_on_error is None
            else declaration.uncertain_on_error
        )
        act_context: dict[str, Any] = {
            "cell": self._session.cell,
            "call": self._calls,
            "tool": name,
            "arguments": dict(arguments),
        }
        act_started_notified = False
        try:
            if (
                self._on_act_started is not None
                or self._on_act_step is not None
                or self._on_act_finished is not None
            ):
                with self._active_act_lock:
                    self._active_act_context = act_context
                if self._on_act_started is not None:
                    self._on_act_started(
                        dict(act_context),
                        self._toolkit.snapshot_observation_images,
                    )
                    act_started_notified = True
            try:
                result = self._execute_robot_call(name, arguments)
            finally:
                with self._active_act_lock:
                    self._active_act_context = None
                if act_started_notified and self._on_act_finished is not None:
                    self._on_act_finished(dict(act_context))
            if getattr(result, "execution_uncertain", False):
                self._cell_execution_uncertain = True
            self._last_result = result.to_dict()
            if self._finish_any_tool:
                verdict = (
                    dict(result.data)
                    if (
                        not result.is_error
                        and result.data.get("error") is None
                        and result.data.get("_finish") is True
                    )
                    else None
                )
            else:
                verdict = finish_payload(name, result.data, is_error=result.is_error)
            if verdict is not None:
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
                    # A robot-side stop is external unless this toolkit paused.
                    if not self._scheduler.paused:
                        self._stop = "external"
                self._session.cancel()
            elif self._finish_result is None and self._on_act_completed is not None:
                entry["elapsed_s"] = time.perf_counter() - started
                captured_images = (
                    list(result.images[:MAX_IMAGES]) if result.images else []
                )
                captured_raw_metas = (
                    list(result.data.get("images"))
                    if isinstance(result.data.get("images"), list)
                    else []
                )

                def _provide_images() -> tuple[list[dict[str, Any]], list[bytes]]:
                    if captured_images:
                        metas = [
                            dict(captured_raw_metas[idx])
                            if idx < len(captured_raw_metas)
                            and isinstance(captured_raw_metas[idx], dict)
                            else {}
                            for idx in range(len(captured_images))
                        ]
                        return metas, captured_images
                    try:
                        return self._toolkit.snapshot_observation_images()
                    except Exception as exc:
                        logger.warning("Async ACT image snapshot failed: %s", exc)
                        return [], []

                try:
                    self._on_act_completed(dict(entry), _provide_images)
                except Exception as exc:
                    logger.warning("Async ACT completed hook failed: %s", exc)
            return None if self._finish_result is not None else self._last_result
        except Exception as exc:
            if uncertain_on_error:
                self._cell_execution_uncertain = True
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            self._cell_calls.append(dict(entry))
            with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        _summarize_for_log(entry), ensure_ascii=False, default=str
                    )
                    + "\n"
                )

    def _dispatch_data(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a ``data.<x>`` helper without consuming per-cell ACT budget."""
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._session.cell,
            "kind": "data",
            "tool": name,
            "arguments": arguments,
        }
        try:
            result = self._execute_robot_call(name, arguments)
            if getattr(result, "execution_uncertain", False):
                self._cell_execution_uncertain = True
            payload = result.to_dict()
            entry["result"] = payload
            return payload
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            with (self._output_dir / "calls.jsonl").open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        _summarize_for_log(entry), ensure_ascii=False, default=str
                    )
                    + "\n"
                )

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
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

    def _stop_robot(self) -> None:
        """Pause admission and drain the robot once per worker interruption."""
        with self._scheduler.condition:
            self._stop = self._stop or "internal"
            self._scheduler.cancel()
        try:
            self._toolkit.cancel_active_and_wait()
        except Exception as exc:
            self._cancel_error = exc

    def cancel_active_and_wait(self) -> None:
        """Stop Python and drain its callbacks and underlying physical operations."""
        with self._scheduler.condition:
            self._stop = "external"
        self._session.cancel()
        super().cancel_active_and_wait()
        if self._cancel_error is not None:
            raise RuntimeError("Code-policy robot cancellation failed") from (
                self._cancel_error
            )

    def resume_calls(self) -> None:
        """Resume a drained session; an interrupted worker gets a fresh namespace."""
        self._resume(external=True)

    def _resume(self, *, external: bool) -> None:
        self.wait_for_calls()
        with self._scheduler.condition:
            if (
                self._stop is None
                or self._scheduler.closed
                or (self._stop == "external" and not external)
            ):
                return
            if self._cancel_error is not None:
                raise RuntimeError("Robot cancellation failed") from self._cancel_error
            self._toolkit.resume_calls()
            self._session.resume()
            super().resume_calls()
            self._stop = None

    def close(self) -> None:
        """Release code resources, leaving robot finalization to the run owner."""
        self.set_act_step_hooks()
        self._scheduler.cancel(close=True)
        try:
            self.cancel_active_and_wait()
        finally:
            self._session.close()
        # The original toolkit remains available to operator verdict/recipe hooks.
        self._toolkit.resume_calls()
