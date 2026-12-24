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

"""Base class for agent tools.

``Toolkit`` is the agent-facing tool container. Subclasses can register tools
during ``__init__`` via :meth:`Toolkit.add_tool`; planners discover declarations
through :meth:`Toolkit.list_tools` and dispatch through :meth:`Toolkit.execute_tool`
or :meth:`Toolkit.execute_readonly_batch`.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    StepRecordEvent,
)
from rpent.session import Payload
from rpent.session.env_capture import current_tool_call
from rpent.tools.base import (
    Tool,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    iter_tools,
)
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

logger = get_logger("toolkit")

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager
    from rpent.session import EnvState, StepRecord
    from rpent.utils.mcp_servers import McpServerSpec


@dataclass(eq=False)
class _ToolOperation:
    readonly: bool
    _condition: threading.Condition
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _cancel_callbacks: list[Callable[[], None]] = field(default_factory=list)
    done: bool = False

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a cancellation hook, invoking immediately if already cancelled."""
        with self._condition:
            already_cancelled = self.cancel_event.is_set()
            if not already_cancelled:
                self._cancel_callbacks.append(callback)
        if already_cancelled:
            callback()
            return lambda: None

        def unregister() -> None:
            with self._condition:
                try:
                    self._cancel_callbacks.remove(callback)
                except ValueError:
                    pass

        return unregister


_current_operation: ContextVar[_ToolOperation | None] = ContextVar(
    "_current_operation", default=None
)


def current_tool_operation() -> _ToolOperation | None:
    """Return the scheduler operation bound to the running tool handler, if any."""
    return _current_operation.get()


class _Scheduler:
    """Share readonly calls; run queued exclusive calls in arrival order.

    A plain RWLock only provides mutual exclusion. Tool calls also need ordered
    writers, cancellation of queued and active calls, and pause/close with drain.
    One condition keeps admission and these lifecycle transitions synchronized.
    """

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.pending: list[_ToolOperation] = []
        self.active: set[_ToolOperation] = set()
        self.paused = False
        self.closed = False
        self.limit: int | None = None
        self.calls = 0

    def acquire(
        self, *, readonly: bool, count_tool_call: bool = True
    ) -> _ToolOperation:
        with self.condition:
            if self.closed:
                raise ToolCancelled("Toolkit is closed.")
            if self.paused:
                raise ToolCancelled("Tool calls are paused.")
            call = _ToolOperation(readonly=readonly, _condition=self.condition)
            self.pending.append(call)
            self.condition.notify_all()
            try:
                while True:
                    if call.cancel_event.is_set():
                        raise ToolCancelled("tool operation interrupted")
                    if (
                        count_tool_call
                        and self.limit is not None
                        and self.calls >= self.limit
                    ):
                        raise ToolLimitExceeded("RPent tool-call budget exhausted.")
                    exclusive = next(
                        (item for item in self.pending if not item.readonly), None
                    )
                    if (
                        readonly
                        and exclusive is None
                        and all(item.readonly for item in self.active)
                    ) or (not readonly and not self.active and call is exclusive):
                        self.pending.remove(call)
                        self.active.add(call)
                        if count_tool_call:
                            self.calls += 1
                        return call
                    self.condition.wait()
            except BaseException:
                self.pending.remove(call)
                call.done = True
                self.condition.notify_all()
                raise

    def release(self, call: _ToolOperation) -> None:
        with self.condition:
            self.active.remove(call)
            call.done = True
            self.condition.notify_all()

    def cancel(self, *, close: bool = False) -> list[_ToolOperation]:
        callbacks: list[Callable[[], None]] = []
        with self.condition:
            self.paused = True
            self.closed |= close
            calls = [*self.pending, *self.active]
            for call in calls:
                call.cancel_event.set()
                callbacks.extend(call._cancel_callbacks)
                call._cancel_callbacks.clear()
            self.condition.notify_all()
        for callback in callbacks:
            callback()
        return calls

    def wait(self, calls: list[_ToolOperation]) -> None:
        with self.condition:
            self.condition.wait_for(lambda: all(call.done for call in calls))

    def resume(self) -> None:
        with self.condition:
            if self.active or self.pending:
                raise RuntimeError("Wait for tool cleanup before resuming.")
            if not self.closed:
                self.paused = False


class ToolCancelled(Exception):
    """Raised when an environment reaches a safe cancellation boundary."""


class ToolLimitExceeded(Exception):
    """The task has exhausted its RPent tool-call budget."""


class Toolkit:
    """Base toolkit: registers common tools and dispatches tool calls.

    Subclasses extend ``__init__`` (calling ``super().__init__()`` first)
    and register additional tools with :meth:`add_tool`. Robot-specific
    subclasses receive their env/model/etc. as constructor arguments and
    build the underlying env primitives in ``__init__``; the toolkit
    base class optionally contributes the common file/IO and finish tools.
    Override :meth:`close` to release robot-side primitives / servers at the
    end of the run.
    """

    _capture_observations = True
    #: Whether planners may attach adapter-owned tools such as ``read_image``.
    planner_builtin_tools: bool = True

    def __init__(
        self,
        *,
        dashboard_events: DashboardEventSink | None = None,
        state: Any = None,
        memory: "MemoryManager | None",
        action_model_available: bool = True,
        include_common_tools: bool = True,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._registered_mcp_servers: set[str] = set()
        self._dashboard_events: DashboardEventSink = (
            NullDashboardEventSink() if dashboard_events is None else dashboard_events
        )
        self._state = state
        self._memory = memory
        self._action_model_available = action_model_available
        self._scheduler = _Scheduler()
        if include_common_tools:
            self._register_common_tools()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def add_tool(self, tool: Tool, *, replace: bool = False) -> None:
        """Register a bound declaration, explicitly opting into replacement.

        Args:
            tool: A decorated function or bound instance method.
            replace: Replace an existing declaration, for robot-specific tools
                or execution guards such as an exploration finish check.
        """
        if tool._unbound_method:
            raise TypeError("Register an instance's tool method, not an unbound method")
        if tool.requires_action_model and not self._action_model_available:
            return
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def add_tools(self, tools: Iterable[Tool]) -> None:
        """Register declarations collected from explicitly chosen tool owners."""
        for tool in tools:
            self.add_tool(tool)

    def add_mcp_servers(
        self,
        servers: Sequence["McpServerSpec"],
    ) -> tuple[str, ...]:
        """Register tools from external MCP servers onto this toolkit.

        Servers already registered explicitly via :meth:`add_mcp_tools` are
        skipped so a robot can customize specific servers without duplicating
        them when ``get_toolkit`` attaches remaining ``RunConfig.mcp_servers``.

        Args:
            servers: Validated MCP server specs, usually ``RunConfig.mcp_servers``.

        Returns:
            The registered ``<server>__<tool>`` tool names.
        """
        from rpent.tools.mcp_tools import register_mcp_servers

        return register_mcp_servers(self, servers)

    def add_mcp_tools(
        self,
        servers: Sequence["McpServerSpec"],
        *,
        tools: Mapping[str, Sequence[str]],
        sync_with_robot: bool | None = None,
    ) -> tuple[str, ...]:
        """Register selected external MCP tools explicitly in robot code.

        Each registered tool is named ``<server>__<tool>`` and exposed through
        every online planner. Servers listed in ``tools`` are marked registered
        so automatic server attachment skips them.

        Args:
            servers: Candidate specs, usually ``RunConfig.mcp_servers``.
            tools: Server name to the remote tool names to register. Servers
                not listed are ignored.
            sync_with_robot: Override ``spec.sync_with_robot`` for these tools.
                When ``True``, calls run exclusively alongside robot actions,
                trigger ``get_env_state``, and preserve their payload under
                ``tool_result``.

        Returns:
            The registered ``<server>__<tool>`` tool names.
        """
        from rpent.tools.mcp_tools import register_mcp_tools

        return register_mcp_tools(
            self, servers, tools=tools, sync_with_robot=sync_with_robot
        )

    def _register_common_tools(self) -> None:
        from rpent.tools.common import CommonTools

        common = CommonTools(memory=self._memory)
        if self._memory is None:
            self.add_tool(common.finish)
            return

        self._memory.check_layout()
        for declaration in iter_tools(common):
            if declaration.name in {"read_text_file", "list_dir"}:
                declaration = declaration.with_description(
                    declaration.description + self._memory.file_tool_description
                )
            self.add_tool(declaration)

    # ------------------------------------------------------------------
    # Planner-facing API
    # ------------------------------------------------------------------

    @property
    def memory(self) -> "MemoryManager | None":
        """Return the toolkit's memory manager, or None when memory is disabled."""
        return self._memory

    @property
    def state(self) -> EnvState:
        """Return the run's artifact and step store."""
        if self._state is None:
            raise RuntimeError("toolkit has no environment state")
        return self._state

    @property
    def optional_state(self) -> "EnvState | None":
        """Return the run's artifact and step store, or None when absent."""
        return self._state

    def list_tools(self) -> tuple[Tool, ...]:
        """Return the native declarations with templated descriptions resolved."""
        return tuple(
            tool.with_description(substitute(tool.description))
            if "{{" in tool.description
            else tool
            for tool in self._tools.values()
        )

    def list_specs(self) -> tuple[ToolSpec, ...]:
        """Return stateless :class:`ToolSpec` entries for all registered tools."""
        return tuple(tool.spec for tool in self.list_tools())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Serialize registered tools in OpenAI function-calling format."""
        return [tool.to_openai_schema() for tool in self.list_tools()]

    def get_tool(self, name: str) -> Tool | None:
        """Return the registered declaration for ``name``, if any."""
        return self._tools.get(name)

    def set_tool_budget(self, limit: int | None) -> None:
        """Start a task's budget, or clear its limit with None after cleanup."""
        if limit is not None and limit < 1:
            raise ValueError("max_turns must be positive")
        with self._scheduler.condition:
            if self._scheduler.active or self._scheduler.pending:
                raise RuntimeError("Wait for tool cleanup before starting a task.")
            self._scheduler.limit = limit
            if limit is not None:
                self._scheduler.calls = 0
                self._scheduler.resume()

    @property
    def tool_calls_used(self) -> int:
        """Return admitted calls, including calls whose execution failed."""
        with self._scheduler.condition:
            return self._scheduler.calls

    @property
    def tool_limit_reached(self) -> bool:
        """Whether this task can no longer admit tool calls."""
        with self._scheduler.condition:
            return (
                self._scheduler.limit is not None
                and self._scheduler.calls >= self._scheduler.limit
            )

    def wait_for_calls(self) -> None:
        """Drain admitted operations without cancelling them."""
        with self._scheduler.condition:
            self._scheduler.condition.wait_for(
                lambda: not self._scheduler.active and not self._scheduler.pending
            )

    @contextmanager
    def tool_operation(
        self, *, readonly: bool, count_tool_call: bool = True
    ) -> Iterator[None]:
        """Schedule an adapter-owned tool under the same budget and cancellation."""
        operation = self._scheduler.acquire(
            readonly=readonly, count_tool_call=count_tool_call
        )
        token = _current_operation.set(operation)
        try:
            yield
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    # ------------------------------------------------------------------
    # Validation and execution hooks
    # ------------------------------------------------------------------

    def validate_tool_relations(self, name: str, arguments: dict[str, Any]) -> None:
        """Optional hook for cross-field argument checks not expressible in schema."""
        del name, arguments

    def validate_call(self, tool: Tool, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate arguments for ``tool`` and return keyword arguments."""
        return tool.validate_arguments(
            arguments, relation_validator=self.validate_tool_relations
        )

    def format_validation_error(self, error: ToolValidationError) -> ToolResult:
        """Convert a :class:`ToolValidationError` into a model-facing result."""
        return error.to_result()

    def after_tool_result(
        self, tool: Tool, result: ToolResult, *, elapsed_s: float
    ) -> ToolResult:
        """Optional post-execution hook invoked for single and batched calls."""
        del tool, elapsed_s
        return result

    @staticmethod
    def _ensure_json_serializable(result: ToolResult) -> ToolResult:
        try:
            json.dumps(result.to_dict(), allow_nan=False, default=str)
        except (TypeError, ValueError) as exc:
            return ToolResult(
                data={
                    "error": f"Tool result serialization failed: {exc}",
                    "code": "tool_result_serialization_failed",
                },
                images=result.images,
                execution_uncertain=result.execution_uncertain,
            )
        return result

    def _invoke_handler(
        self,
        tool: Tool,
        kwargs: dict[str, Any],
        input_dict: Mapping[str, Any],
        *,
        capture: Any = None,
    ) -> tuple[ToolResult, bool]:
        """Execute ``tool`` while translating runtime exceptions into ``ToolResult``."""
        from rpent.tools.common import _WriteAccessDenied

        handler_started = False
        uncertain_on_error = tool.may_have_side_effects_on_error
        try:
            self.raise_if_cancelled()
            if capture is not None:
                capture.start(action_source=tool.action_source)
            handler_started = True
            native = tool(**kwargs)
        except _WriteAccessDenied as exc:
            native = ToolResult(data={"error": str(exc)})
        except TypeError as exc:
            native = ToolResult(
                data={
                    "error": f"bad arguments for {tool.name}: {exc}",
                    "got": dict(input_dict),
                },
                execution_uncertain=handler_started and uncertain_on_error,
            )
        except ToolCancelled as exc:
            native = ToolResult(
                data={
                    "error": str(exc),
                    "code": "tool_cancelled",
                    "interrupted": True,
                },
                execution_uncertain=handler_started and uncertain_on_error,
            )
        except Exception as exc:
            logger.exception("Tool %s failed", tool.name)
            native = ToolResult(
                data={"error": str(exc), "traceback": traceback.format_exc()},
                execution_uncertain=handler_started and uncertain_on_error,
            )
        return native, handler_started

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Validate one call, execute it, and capture state for advancing tools."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            kwargs = self.validate_call(tool, input_dict)
        except ToolValidationError as exc:
            return self.format_validation_error(exc)

        try:
            operation = self._scheduler.acquire(readonly=tool.readonly)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return ToolResult(
                data={"error": str(exc), "code": "tool_cancelled", "interrupted": True}
            )

        try:
            started = time.perf_counter()
            capture = current_tool_call.get()
            token = _current_operation.set(operation)
            try:
                native, handler_started = self._invoke_handler(
                    tool, kwargs, input_dict, capture=capture
                )
            finally:
                _current_operation.reset(token)

            if capture is not None and capture.started:
                capture.result(
                    Payload(
                        format="rpent.tool_result",
                        format_version="1",
                        data={"data": native.data, "images": native.images},
                        completeness="complete",
                    )
                )

            elapsed_s: float | None = None
            if (
                tool.should_capture_observation
                and handler_started
                and self._capture_observations
            ):
                elapsed_s = round(time.perf_counter() - started, 2)
                result_dict = native.to_dict()
                command = {"action": name, **input_dict}
                record: StepRecord | None = None
                try:
                    observed = self.get_env_state(
                        command=command,
                        result=result_dict,
                        elapsed_s=elapsed_s,
                    )
                except Exception as exc:
                    logger.exception("State capture failed after %s", name)
                    native.data["state_capture_error"] = str(exc)
                    if not native.is_error:
                        native.data["error"] = (
                            f"failed to capture state after {name}: {exc}"
                        )
                    native.data.setdefault("traceback", traceback.format_exc())
                    native.execution_uncertain = True
                else:
                    record = (
                        self._state.latest_record() if self._state is not None else None
                    )
                    if native.is_error:
                        for key, value in native.data.items():
                            observed.data.setdefault(key, value)
                        observed.data["error"] = native.data["error"]
                    elif tool.preserve_result and native.data:
                        observed.data.setdefault("tool_result", native.data)
                    native = ToolResult(
                        data=observed.data,
                        images=native.images + observed.images,
                        execution_uncertain=(
                            native.execution_uncertain or observed.execution_uncertain
                        ),
                        model_text=observed.model_text or native.model_text,
                    )
                if record is not None:
                    self._publish_step(record)

            if type(self).after_tool_result is not Toolkit.after_tool_result:
                if elapsed_s is None:
                    elapsed_s = round(time.perf_counter() - started, 4)
                native = self.after_tool_result(tool, native, elapsed_s=elapsed_s)
            native = self._ensure_json_serializable(native)
            if capture is not None:
                interrupted = native.data.get("interrupted") is True
                timed_out = native.data.get("timed_out") is True
                exc_obj = native.data.get("exception")
                exc_type = exc_obj.get("type") if isinstance(exc_obj, dict) else None
                detail = native.data.get("error") or (
                    exc_obj.get("message", "") if isinstance(exc_obj, dict) else ""
                )
                was_cancelled = native.data.get("code") == "tool_cancelled" or (
                    interrupted
                    and not timed_out
                    and exc_type in (None, "InterruptedError")
                )
                capture.finish(
                    "cancelled"
                    if was_cancelled
                    else "failed"
                    if native.is_error or timed_out or interrupted
                    else "completed",
                    str(detail),
                )
            return native
        finally:
            self._scheduler.release(operation)

    def _dispatch_readonly_batch(
        self,
        calls: Sequence[tuple[Tool, dict[str, Any], Mapping[str, Any]]],
    ) -> list[ToolResult]:
        """Execute validated readonly calls concurrently while preserving order.

        Subclasses can override this hook to coalesce shared backend calls
        (for example batching multiple same-frame segmentation queries).
        """
        if len(calls) == 1:
            tool, kwargs, raw_args = calls[0]
            result, _ = self._invoke_handler(tool, kwargs, raw_args)
            return [result]

        operation = current_tool_operation()

        def _run_one(
            entry: tuple[Tool, dict[str, Any], Mapping[str, Any]],
        ) -> ToolResult:
            tool, kwargs, raw_args = entry
            token = _current_operation.set(operation)
            try:
                result, _ = self._invoke_handler(tool, kwargs, raw_args)
                return result
            finally:
                _current_operation.reset(token)

        with ThreadPoolExecutor(
            max_workers=min(len(calls), 8), thread_name_prefix="readonly-batch"
        ) as pool:
            return list(pool.map(_run_one, calls))

    def execute_readonly_batch(
        self,
        calls: Sequence[tuple[str, Mapping[str, Any]]],
    ) -> list[ToolResult]:
        """Validate and execute one or more readonly tool calls in input order.

        Every registered tool named in ``calls`` must declare ``readonly=True``.
        Unknown tools and argument validation failures are isolated per entry so
        valid sibling calls still run, and all calls share one readonly
        scheduler admission.

        Args:
            calls: Ordered ``(tool_name, arguments)`` pairs.

        Returns:
            A list of :class:`ToolResult` objects aligned with ``calls``.

        Raises:
            ValueError: If a registered tool in ``calls`` is not readonly.
        """
        if not calls:
            return []

        results: list[ToolResult | None] = [None] * len(calls)
        valid_entries: list[tuple[int, Tool, dict[str, Any], Mapping[str, Any]]] = []

        for index, (name, raw_args) in enumerate(calls):
            tool = self._tools.get(name)
            if tool is None:
                results[index] = ToolResult(data={"error": f"unknown tool: {name}"})
                continue
            if not tool.readonly:
                raise ValueError(
                    f"execute_readonly_batch only permits readonly tools, got {name!r}"
                )
            try:
                kwargs = self.validate_call(tool, raw_args)
            except ToolValidationError as exc:
                results[index] = self.format_validation_error(exc)
                continue
            valid_entries.append((index, tool, kwargs, raw_args))

        if not valid_entries:
            return [item for item in results if item is not None]

        try:
            operation = self._scheduler.acquire(readonly=True)
        except ToolLimitExceeded as exc:
            err = ToolResult(data={"error": str(exc), "code": "tool_limit"})
            return [err if item is None else item for item in results]
        except ToolCancelled as exc:
            err = ToolResult(
                data={"error": str(exc), "code": "tool_cancelled", "interrupted": True}
            )
            return [err if item is None else item for item in results]

        try:
            started = time.perf_counter()
            token = _current_operation.set(operation)
            try:
                dispatched = self._dispatch_readonly_batch(
                    [(tool, kwargs, raw) for _, tool, kwargs, raw in valid_entries]
                )
            finally:
                _current_operation.reset(token)
            elapsed_total = round(time.perf_counter() - started, 4)
            for (index, tool, _, _), native in zip(
                valid_entries, dispatched, strict=True
            ):
                processed = self.after_tool_result(
                    tool, native, elapsed_s=elapsed_total
                )
                results[index] = self._ensure_json_serializable(processed)
            return [item for item in results if item is not None]
        finally:
            self._scheduler.release(operation)

    def refresh_observation(self) -> ToolResult:
        """Capture and publish a fresh observation without executing an action.

        Capture runs exclusively. A paused or closed toolkit raises ToolCancelled.
        If the refresh is cancelled during capture, a completed step is published
        before ToolCancelled reaches the caller. Only the caller owning
        cancellation may resume calls.

        Returns:
            The fresh native observation, including its images.
        """
        operation = self._scheduler.acquire(readonly=False, count_tool_call=False)
        try:
            self.raise_if_cancelled()
            previous = self._state.latest_record() if self._state is not None else None
            observed = self.get_env_state(
                command={"action": "refresh_observation"},
                result={},
                elapsed_s=0,
            )
            record = self._state.latest_record() if self._state is not None else None
            if record is not None and (
                previous is None or record.step_idx != previous.step_idx
            ):
                self._publish_step(record)
            self.raise_if_cancelled()
            return observed
        finally:
            self._scheduler.release(operation)

    def _publish_step(self, record: StepRecord) -> None:
        """Publish one recorded environment step to the dashboard sink."""
        self._dashboard_events.emit(
            StepRecordEvent(
                record=record,
                env_state=self._state,
            )
        )

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Capture and return the observation produced by a stateful tool."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Episode and server lifecycle hooks (overridden by robot toolkits)
    # ------------------------------------------------------------------

    def initial_observation(self) -> ToolResult | None:
        """Return an opening observation for rollout/session runners, if supported."""
        return None

    def completion_result(self) -> dict[str, Any] | None:
        """Return terminal episode status once the environment has ended, if any."""
        return None

    def finalize_episode(self) -> ToolResult | None:
        """Run optional terminal grading or cleanup at episode exit."""
        return None

    def cancel_active_and_wait(self) -> None:
        """Pause admission, cancel queued and active calls, and wait for cleanup."""
        self._scheduler.wait(self._scheduler.cancel())

    def resume_calls(self) -> None:
        """Reopen admission after interrupted calls and their workers have drained."""
        self._scheduler.resume()

    def raise_if_cancelled(self) -> None:
        """Raise at an environment-defined safe cancellation boundary."""
        with self._scheduler.condition:
            if any(call.cancel_event.is_set() for call in self._scheduler.active):
                raise ToolCancelled("tool operation interrupted")

    def close(self) -> None:
        """Close admission and drain calls before subclasses release resources."""
        self._scheduler.cancel(close=True)
        self.cancel_active_and_wait()

    def exploration_continuation(self, *, explicit: bool = False) -> str | None:
        """Return a rule-checked continuation at an idle planner boundary."""
        return None

    def solved(self) -> bool:
        """Whether the env has reported the task complete.

        Ground truth for the session loop: an agent may call ``finish`` with
        ``status="success"`` on a cell it did not actually finish, so the
        handoff decision reads the environment, not the agent.
        """
        raise NotImplementedError

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """Collect run metrics after tools drain and before runtime shutdown.

        Args:
            success: The environment verdict collected for this episode.

        Returns:
            Robot-specific metrics for result artifacts, not planner feedback.
        """
        return {}

    def write_recipe(self, recipe_tag: str) -> str | None:
        """Write a replay recipe for this robot, if supported."""
        return None
