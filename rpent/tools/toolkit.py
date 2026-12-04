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
through :meth:`Toolkit.list_tools` and dispatch through :meth:`Toolkit.execute_tool`.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from rpent.dashboard.events import DashboardEventSink, StepRecordEvent
from rpent.session import Payload
from rpent.session.env_capture import current_tool_call
from rpent.tools.base import Tool, ToolResult, iter_tools
from rpent.tools.common import CommonTools, _WriteAccessDenied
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
    count_tool_call: bool
    _condition: threading.Condition
    synchronized: bool = True
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _cancel_callbacks: list[Callable[[], None]] = field(default_factory=list)
    _cleanup_callbacks: list[Callable[[], None]] = field(default_factory=list)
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
        self._children: list[_Scheduler] = []

    def add_child(self, child: _Scheduler) -> None:
        with self.condition:
            paused = self.paused
            closed = self.closed
            if child not in self._children:
                self._children.append(child)
        if paused or closed:
            child.cancel(close=closed)

    def remove_child(self, child: _Scheduler) -> None:
        with self.condition:
            try:
                self._children.remove(child)
            except ValueError:
                pass

    def cancel_operation(self, call: _ToolOperation) -> None:
        callbacks: list[Callable[[], None]] = []
        with self.condition:
            if call.done:
                return
            call.cancel_event.set()
            callbacks.extend(call._cancel_callbacks)
            call._cancel_callbacks.clear()
            self.condition.notify_all()
        for callback in callbacks:
            callback()

    def acquire(
        self,
        *,
        readonly: bool,
        synchronized: bool = True,
        count_tool_call: bool = True,
    ) -> _ToolOperation:
        outer = current_tool_operation()
        unregister_outer: Callable[[], None] | None = None
        with self.condition:
            if self.closed:
                raise ToolCancelled("Toolkit is closed.")
            if self.paused:
                raise ToolCancelled("Tool calls are paused.")
            call = _ToolOperation(
                readonly=readonly,
                synchronized=synchronized,
                count_tool_call=count_tool_call,
                _condition=self.condition,
            )
            self.pending.append(call)
            self.condition.notify_all()
        if outer is not None and outer._condition is not self.condition:
            unregister_outer = outer.on_cancel(lambda: self.cancel_operation(call))
        try:
            with self.condition:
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
                    coordinated = [item for item in self.active if item.synchronized]
                    if (
                        not synchronized
                        or (
                            readonly
                            and exclusive is None
                            and all(item.readonly for item in coordinated)
                        )
                        or (not readonly and not coordinated and call is exclusive)
                    ):
                        self.pending.remove(call)
                        self.active.add(call)
                        if count_tool_call:
                            self.calls += 1
                        if unregister_outer is not None:
                            call._cleanup_callbacks.append(unregister_outer)
                        return call
                    self.condition.wait()
        except BaseException:
            if unregister_outer is not None:
                unregister_outer()
            with self.condition:
                if call in self.pending:
                    self.pending.remove(call)
                call.done = True
                self.condition.notify_all()
            raise

    def release(self, call: _ToolOperation) -> None:
        with self.condition:
            self.active.remove(call)
            call.done = True
            cleanups = list(call._cleanup_callbacks)
            call._cleanup_callbacks.clear()
            self.condition.notify_all()
        for cleanup in cleanups:
            cleanup()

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
            children = list(self._children)
            self.condition.notify_all()
        for callback in callbacks:
            callback()
        for child in children:
            calls.extend(child.cancel(close=close))
        return calls

    def wait(self, calls: list[_ToolOperation]) -> None:
        for call in calls:
            with call._condition:
                call._condition.wait_for(lambda c=call: c.done)

    def resume(self) -> None:
        with self.condition:
            if self.active or self.pending:
                raise RuntimeError("Wait for tool cleanup before resuming.")
            if not self.closed:
                self.paused = False
            children = list(self._children)
        for child in children:
            child.resume()


class ToolCancelled(Exception):
    """Raised when an environment reaches a safe cancellation boundary."""


class ToolLimitExceeded(Exception):
    """The task has exhausted its RPent tool-call budget."""


class Toolkit:
    """Base toolkit: registers common tools and dispatches tool calls.

    Subclasses extend ``__init__`` (calling ``super().__init__()`` first)
    and register additional tools with :meth:`add_tool`. Robot-specific
    subclasses receive their env/model/etc. as constructor arguments and
    build the underlying env Primitives in ``__init__``; the toolkit
    base class only contributes the common file/IO tools. Override
    :meth:`close` to release robot-side primitives / servers at the end of the run.
    """

    def __init__(
        self,
        *,
        dashboard_events: DashboardEventSink,
        state: Any = None,
        memory: "MemoryManager",
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._registered_mcp_servers: set[str] = set()
        self._dashboard_events = dashboard_events
        self._state = state
        self._memory = memory
        self._scheduler = _Scheduler()
        self._charge_tool_budget: ContextVar[bool] = ContextVar(
            "charge_tool_budget", default=True
        )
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
        common = CommonTools(memory=self._memory)
        self._memory.check_layout()
        for declaration in iter_tools(common):
            if declaration.name in {"read_text_file", "list_dir"}:
                declaration = replace(
                    declaration,
                    description=declaration.description
                    + self._memory.file_tool_description,
                )
            self.add_tool(declaration)

    # ------------------------------------------------------------------
    # Planner-facing API
    # ------------------------------------------------------------------

    @property
    def memory(self) -> "MemoryManager":
        """Return the run's required memory manager."""
        return self._memory

    @property
    def state(self) -> EnvState:
        """Return the run's artifact and step store."""
        if self._state is None:
            raise RuntimeError("toolkit has no environment state")
        return self._state

    def _get_tool(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> tuple[Tool, ...]:
        """Return the native declarations with run-specific descriptions resolved."""
        return tuple(
            replace(tool, description=substitute(tool.description))
            for tool in self._tools.values()
        )

    def set_tool_budget(self, limit: int | None) -> None:
        """Start a task's budget, or clear its limit with None after cleanup."""
        if limit is not None and limit < 1:
            raise ValueError("max_turns must be positive")
        children: list[_Scheduler] = []
        with self._scheduler.condition:
            if self._scheduler.active or self._scheduler.pending:
                raise RuntimeError("Wait for tool cleanup before starting a task.")
            self._scheduler.limit = limit
            if limit is not None:
                self._scheduler.calls = 0
                if not self._scheduler.closed:
                    self._scheduler.paused = False
                children = list(self._scheduler._children)
        for child in children:
            child.resume()

    @property
    def tool_calls_used(self) -> int:
        """Return budgeted calls, including calls whose execution failed."""
        with self._scheduler.condition:
            return self._scheduler.calls

    @property
    def tool_limit_reached(self) -> bool:
        """Whether this task can no longer admit budgeted tool calls."""
        with self._scheduler.condition:
            return (
                self._scheduler.limit is not None
                and self._scheduler.calls >= self._scheduler.limit
            )

    def wait_for_calls(self, *, budgeted_only: bool = False) -> None:
        """Wait for queued and active calls to finish without cancelling them.

        Args:
            budgeted_only: Wait only for calls charged to the task's budget.
                Background calls still need cancellation and drain at shutdown.
        """
        with self._scheduler.condition:
            self._scheduler.condition.wait_for(
                lambda: (
                    not any(
                        not budgeted_only or call.count_tool_call
                        for call in (*self._scheduler.active, *self._scheduler.pending)
                    )
                )
            )

    @contextmanager
    def tool_budget_scope(self, *, charge: bool) -> Iterator[None]:
        """Choose budget accounting for this context without changing scheduling.

        Args:
            charge: Whether calls in this context consume the task's budget.
                Child tasks and ``asyncio.to_thread`` inherit the setting.
        """
        token = self._charge_tool_budget.set(charge)
        try:
            yield
        finally:
            self._charge_tool_budget.reset(token)

    @contextmanager
    def tool_operation(self, *, readonly: bool) -> Iterator[None]:
        """Schedule an adapter-owned tool under the current budget scope."""
        operation = self._scheduler.acquire(
            readonly=readonly, count_tool_call=self._charge_tool_budget.get()
        )
        token = _current_operation.set(operation)
        try:
            yield
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Validate one call, execute it, and capture state for advancing tools."""
        tool = self._get_tool(name)
        if tool is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            parameters = tool.args_schema.model_validate(input_dict, strict=True)
        except ValidationError as exc:
            return ToolResult(
                data={
                    "error": f"bad arguments for {name}",
                    "errors": exc.errors(
                        include_url=False,
                        include_context=False,
                        include_input=False,
                    ),
                }
            )
        kwargs = {
            field: getattr(parameters, field) for field in type(parameters).model_fields
        }
        # A registered remote tool's schema may admit properties this model does
        # not declare (``extra="allow"``); forward them so the call carries
        # every argument the server accepted. Local schemas forbid extras.
        kwargs.update(parameters.model_extra or {})

        try:
            operation = self._scheduler.acquire(
                readonly=tool.readonly,
                synchronized=tool.synchronized,
                count_tool_call=self._charge_tool_budget.get(),
            )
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
            handler_started = False
            uncertain_on_error = (
                not tool.readonly
                if tool.uncertain_on_error is None
                else tool.uncertain_on_error
            )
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
                        "error": f"bad arguments for {name}: {exc}",
                        "got": input_dict,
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
                logger.exception("Tool %s failed", name)
                native = ToolResult(
                    data={"error": str(exc), "traceback": traceback.format_exc()},
                    execution_uncertain=handler_started and uncertain_on_error,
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

            if not tool.readonly and handler_started:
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
                    record = self._state.latest_record()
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
                    )
                if record is not None:
                    self._publish_step(record)

            try:
                json.dumps(native.to_dict(), allow_nan=False, default=str)
            except (TypeError, ValueError) as exc:
                native = ToolResult(
                    data={
                        "error": f"Tool result serialization failed: {exc}",
                        "code": "tool_result_serialization_failed",
                    },
                    images=native.images,
                    execution_uncertain=native.execution_uncertain,
                )
            if capture is not None:
                capture.finish(
                    "cancelled"
                    if native.data.get("code") == "tool_cancelled"
                    else "failed"
                    if native.is_error
                    else "completed",
                    str(native.data.get("error", "")),
                )
            return native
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
        token = _current_operation.set(operation)
        try:
            self.raise_if_cancelled()
            previous = self.state.latest_record()
            observed = self.get_env_state(
                command={"action": "refresh_observation"},
                result={},
                elapsed_s=0,
            )
            record = self.state.latest_record()
            if record is not None and (
                previous is None or record.step_idx != previous.step_idx
            ):
                self._publish_step(record)
            self.raise_if_cancelled()
            return observed
        finally:
            _current_operation.reset(token)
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
    # Server lifecycle hooks (overridden by robot toolkits)
    # ------------------------------------------------------------------

    def cancel_active_and_wait(self) -> None:
        """Pause admission, cancel queued and active calls, and wait for cleanup."""
        self._scheduler.wait(self._scheduler.cancel())

    def resume_calls(self) -> None:
        """Reopen admission after interrupted calls and their workers have drained."""
        self._scheduler.resume()

    def raise_if_cancelled(self) -> None:
        """Raise at an environment-defined safe cancellation boundary."""
        operation = current_tool_operation()
        if operation is not None:
            if operation.cancel_event.is_set():
                raise ToolCancelled("tool operation interrupted")
            return
        with self._scheduler.condition:
            if self._scheduler.paused and any(
                call.cancel_event.is_set() for call in self._scheduler.active
            ):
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


class SubagentToolkit(Toolkit):
    """Run independent subagent tools on a dedicated scheduler.

    Unsynchronized tools (``tool.synchronized=False``, such as external MCP
    services configured with ``sync_with_robot=False``) execute on this
    toolkit's own scheduler so slow remote calls never block exclusive robot
    actions on the parent toolkit, and stopping this toolkit never pauses or
    cancels parent actions. Synchronized observation tools delegate to the
    parent toolkit outside its tool-call budget while forwarding local
    cancellation to that delegated operation alone.
    """

    def __init__(self, parent: Toolkit) -> None:
        self._parent = parent
        super().__init__(
            dashboard_events=parent._dashboard_events,
            state=parent._state,
            memory=parent._memory,
        )
        self._charge_tool_budget = ContextVar("charge_tool_budget", default=False)
        parent._scheduler.add_child(self._scheduler)

    @property
    def parent(self) -> Toolkit:
        """Return the robot toolkit owning environment state and locks."""
        return self._parent

    def _register_common_tools(self) -> None:
        pass

    def _get_tool(self, name: str) -> Tool | None:
        return self._parent._get_tool(name)

    def list_tools(self) -> tuple[Tool, ...]:
        """Return the parent toolkit's resolved declarations."""
        return self._parent.list_tools()

    @contextmanager
    def tool_operation(self, *, readonly: bool) -> Iterator[None]:
        """Schedule an adapter-owned observation across both schedulers."""
        operation = self._scheduler.acquire(
            readonly=readonly,
            synchronized=False,
            count_tool_call=False,
        )
        token = _current_operation.set(operation)
        try:
            with (
                self._parent.tool_budget_scope(charge=False),
                self._parent.tool_operation(readonly=readonly),
            ):
                yield
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Run unsynchronized tools locally; delegate synchronized ones to parent."""
        tool = self._get_tool(name)
        if tool is not None and tool.synchronized:
            try:
                operation = self._scheduler.acquire(
                    readonly=tool.readonly,
                    synchronized=False,
                    count_tool_call=False,
                )
            except ToolCancelled as exc:
                return ToolResult(
                    data={
                        "error": str(exc),
                        "code": "tool_cancelled",
                        "interrupted": True,
                    }
                )
            token = _current_operation.set(operation)
            try:
                with self._parent.tool_budget_scope(charge=False):
                    return self._parent.execute_tool(name, input_dict)
            finally:
                _current_operation.reset(token)
                self._scheduler.release(operation)
        return super().execute_tool(name, input_dict)

    def close(self) -> None:
        """Close this subagent scheduler and detach it from the parent toolkit."""
        super().close()
        self._parent._scheduler.remove_child(self._scheduler)
