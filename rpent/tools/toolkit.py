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

"""Composable agent tool bus with provider mounting, freezing, and lock-group scheduling.

``Toolkit`` is the agent-facing tool container. Composed robots mount
:class:`ToolProvider` instances via :meth:`Toolkit.mount` (and legacy subclasses
can register bound methods via :meth:`Toolkit.add_tool`); planners discover
declarations through :meth:`Toolkit.list_tools` and dispatch through
:meth:`Toolkit.execute_tool` or :meth:`Toolkit.execute_readonly_batch`.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from itertools import groupby
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar

from typing_extensions import Unpack

from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    StepRecordEvent,
)
from rpent.session import Payload
from rpent.session.env_capture import current_tool_call
from rpent.tools.base import (
    Tool,
    ToolRefusedError,
    ToolResult,
    ToolValidationError,
)
from rpent.tools.execution import (
    ToolCancelled,
    ToolLimitExceeded,
    ToolScheduler,
    _current_operation,
    _ToolOperation,
    current_tool_operation,
)
from rpent.tools.media import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    CameraMetadata,
    ImageDeliveryPolicy,
    _delivered_indices,
    _select_image_indices,
    reconcile_selected_image_data,
    recorded_image,
    validate_image_delivery,
)
from rpent.tools.protocol import BatchScopeProvider, EpisodeHooks, ToolProvider
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

logger = get_logger("toolkit")

_ToolkitT = TypeVar("_ToolkitT", bound="Toolkit")

_image_delivery_override_var: ContextVar[ImageDeliveryPolicy | None] = ContextVar(
    "rpent_image_delivery_override", default=None
)

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager
    from rpent.session import EnvState, StepRecord
    from rpent.utils.mcp_servers import McpServerSpec

__all__ = [
    "ToolCancelled",
    "ToolLimitExceeded",
    "Toolkit",
    "_ToolOperation",
    "current_tool_operation",
]


def _validate_name_filter(names: Collection[str], *, param: str) -> frozenset[str]:
    if isinstance(names, (str, bytes)):
        raise TypeError(
            f"{param} must be a collection of tool names, not a single {type(names).__name__}"
        )
    result: set[str] = set()
    for item in names:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{param} entries must be non-empty strings, got {item!r}")
        result.add(item)
    return frozenset(result)


class _ToolkitInitKwargs(TypedDict, total=False):
    dashboard_events: DashboardEventSink | None
    state: EnvState | None
    memory: MemoryManager | None
    action_model_available: bool
    include_common_tools: bool
    image_delivery: ImageDeliveryPolicy
    hooks: EpisodeHooks | None


class Toolkit:
    """Composable agent tool bus supporting providers and backward-compatible subclasses.

    Callers can compose toolkits via :meth:`mount` (:class:`ToolProvider`), or
    subclass ``Toolkit`` and register tools with :meth:`add_tool`. Top-level
    assembly entrypoints (such as :func:`rpent.robots.base.get_toolkit` after
    attaching external MCP servers) call :meth:`freeze` to lock the tool
    manifest before rendering prompts or wrapping in :class:`CodePolicyTools`.
    """

    _capture_observations = True

    def __init__(
        self,
        *,
        dashboard_events: DashboardEventSink | None = None,
        state: Any = None,
        memory: "MemoryManager | None",
        action_model_available: bool = True,
        include_common_tools: bool = True,
        image_delivery: ImageDeliveryPolicy = "all",
        hooks: EpisodeHooks | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._providers: list[ToolProvider] = []
        self._provider_tool_names: dict[int, dict[str, str]] = {}
        self._provider_mounted_orig_names: dict[int, set[str]] = {}
        self._hooks = hooks
        self._frozen = False
        self._closing_providers = False
        self._closing_providers_thread_id: int | None = None
        self._providers_closed = False
        self._running_on_close = False
        self._running_on_close_thread_id: int | None = None
        self._on_close_done = False
        self._dashboard_events: DashboardEventSink = (
            NullDashboardEventSink() if dashboard_events is None else dashboard_events
        )
        self._state = state
        self._memory = memory
        self._action_model_available = action_model_available
        self._image_delivery: ImageDeliveryPolicy = validate_image_delivery(
            image_delivery
        )
        self._scheduler = ToolScheduler()
        if include_common_tools:
            self._register_common_tools()
        elif self._memory is not None:
            self._memory.check_layout()

    # ------------------------------------------------------------------
    # Composition, Replacement, Freezing, and Registration
    # ------------------------------------------------------------------

    @property
    def is_frozen(self) -> bool:
        """Whether this toolkit's tool manifest has been frozen against mutation."""
        with self._scheduler.condition:
            return self._frozen

    @property
    def providers(self) -> tuple[ToolProvider, ...]:
        """Return mounted providers in registration order."""
        with self._scheduler.condition:
            return tuple(self._providers)

    def provider_tool_names(self, provider: ToolProvider) -> tuple[str, ...]:
        """Return currently registered tool names owned by ``provider``."""
        with self._scheduler.condition:
            return tuple(self._provider_tool_names.get(id(provider), ()))

    def provider_mounted_names(self, provider: ToolProvider) -> frozenset[str]:
        """Return original unprefixed tool names originally mounted from ``provider``."""
        with self._scheduler.condition:
            return frozenset(self._provider_mounted_orig_names.get(id(provider), ()))

    def freeze(self) -> tuple[Tool, ...]:
        """Lock the registered tool set against further edits and return the manifest."""
        with self._scheduler.condition:
            if self._scheduler.closed:
                raise RuntimeError("Toolkit is closed")
            self._frozen = True
        return self.list_tools()

    def _ensure_mutable_locked(self) -> None:
        if self._scheduler.closed:
            raise RuntimeError("Toolkit is closed; cannot modify registered tools")
        if self._frozen:
            raise RuntimeError("Toolkit is frozen; cannot modify registered tools")

    def _check_casefold_collision_locked(
        self,
        name: str,
        *,
        replace: bool,
        ignore_name: str | None = None,
    ) -> None:
        target_fold = name.casefold()
        for existing in self._tools:
            if ignore_name is not None and existing == ignore_name:
                continue
            if existing.casefold() == target_fold:
                if replace and existing == name:
                    continue
                raise ValueError(
                    f"Tool already registered: {name!r} (conflicts with {existing!r})"
                )

    @classmethod
    @contextmanager
    def assemble(
        cls: type[_ToolkitT], **init_kwargs: Unpack[_ToolkitInitKwargs]
    ) -> Iterator[_ToolkitT]:
        """Construct a toolkit and close it if the caller's body raises."""
        toolkit = cls(**init_kwargs)
        try:
            yield toolkit
        except BaseException:
            try:
                toolkit.close()
            except Exception:
                logger.warning(
                    "Toolkit close() failed while unwinding assemble()",
                    exc_info=True,
                )
            raise

    def __enter__(self: _ToolkitT) -> _ToolkitT:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        self.close()
        return False

    def mount(
        self,
        provider: ToolProvider,
        *,
        prefix: str | None = None,
        sep: str = "_",
        include: Collection[str] | None = None,
        exclude: Collection[str] | None = None,
        replace: bool = False,
        close_on_error: bool = False,
    ) -> tuple[str, ...]:
        """Atomically mount a :class:`ToolProvider` with optional prefix and filtering."""
        try:
            return self._mount_impl(
                provider,
                prefix=prefix,
                sep=sep,
                include=include,
                exclude=exclude,
                replace=replace,
            )
        except BaseException:
            if close_on_error:
                try:
                    provider.close()
                except Exception:
                    logger.warning(
                        "Failed to close provider %s after mount error",
                        type(provider).__name__,
                        exc_info=True,
                    )
            raise

    def _resolve_mount_selection(
        self,
        provider: ToolProvider,
        *,
        include: Collection[str] | None,
        exclude: Collection[str] | None,
    ) -> list[Tool]:
        if include is not None and exclude is not None:
            raise ValueError("Pass either include or exclude to mount(), not both")
        include_set = (
            _validate_name_filter(include, param="include")
            if include is not None
            else None
        )
        exclude_set = (
            _validate_name_filter(exclude, param="exclude")
            if exclude is not None
            else None
        )
        # Run discovery outside the scheduler lock so remote I/O never stalls calls.
        declarations = tuple(provider.tools())
        available = {decl.name for decl in declarations}
        if include_set is not None:
            unknown = sorted(include_set - available)
            if unknown:
                raise ValueError(
                    f"Provider {provider.name!r} does not expose requested tool(s): "
                    f"{unknown}; available: {sorted(available)}"
                )
            return [decl for decl in declarations if decl.name in include_set]
        if exclude_set is not None:
            unknown = sorted(exclude_set - available)
            if unknown:
                raise ValueError(
                    f"Provider {provider.name!r} does not expose excluded tool(s): "
                    f"{unknown}; available: {sorted(available)}"
                )
            return [decl for decl in declarations if decl.name not in exclude_set]
        return list(declarations)

    def _prepare_mount_candidates(
        self,
        provider_name: str,
        selected: Sequence[Tool],
        *,
        prefix: str | None,
        sep: str,
    ) -> list[tuple[Tool, str]]:
        candidates: list[tuple[Tool, str]] = []
        seen_fold: set[str] = set()
        for declaration in selected:
            if declaration._unbound_method:
                raise TypeError(
                    "Register an instance's tool method, not an unbound method"
                )
            if declaration.requires_action_model and not self._action_model_available:
                continue
            original_name = declaration.name
            if prefix is not None:
                declaration = declaration.wrap(name=f"{prefix}{sep}{declaration.name}")
            folded = declaration.name.casefold()
            if folded in seen_fold:
                raise ValueError(
                    f"Provider {provider_name!r} produced duplicate tool name: "
                    f"{declaration.name!r}"
                )
            seen_fold.add(folded)
            candidates.append((declaration, original_name))
        return candidates

    def _mount_impl(
        self,
        provider: ToolProvider,
        *,
        prefix: str | None,
        sep: str,
        include: Collection[str] | None,
        exclude: Collection[str] | None,
        replace: bool,
    ) -> tuple[str, ...]:
        provider_name = provider.name
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError(
                f"provider.name must be a non-empty string, got {provider_name!r}"
            )
        if prefix is not None and (not isinstance(prefix, str) or not prefix.strip()):
            raise ValueError(f"prefix must be a non-empty string, got {prefix!r}")
        if not isinstance(sep, str):
            raise TypeError(f"sep must be a string, got {type(sep).__name__}")
        cleaned_prefix = prefix.strip() if prefix is not None else None

        with self._scheduler.condition:
            self._ensure_mutable_locked()

        selected = self._resolve_mount_selection(
            provider, include=include, exclude=exclude
        )
        candidates = self._prepare_mount_candidates(
            provider_name, selected, prefix=cleaned_prefix, sep=sep
        )

        with self._scheduler.condition:
            self._ensure_mutable_locked()
            for declaration, _ in candidates:
                self._check_casefold_collision_locked(declaration.name, replace=replace)

            provider_map = self._provider_tool_names.setdefault(id(provider), {})
            mounted_orig = self._provider_mounted_orig_names.setdefault(
                id(provider), set()
            )
            for declaration, original_name in candidates:
                self._tools[declaration.name] = declaration
                for other_id, other_map in self._provider_tool_names.items():
                    if other_id != id(provider):
                        other_map.pop(declaration.name, None)
                provider_map[declaration.name] = original_name
                mounted_orig.add(original_name)
            if not any(existing is provider for existing in self._providers):
                self._providers.append(provider)
        return tuple(declaration.name for declaration, _ in candidates)

    def add_tool(self, tool: Tool, *, replace: bool = False) -> None:
        """Register a bound declaration, explicitly opting into replacement.

        Args:
            tool: A decorated function or bound instance method.
            replace: Replace an existing declaration, for robot-specific tools
                or execution guards such as an exploration finish check.
        """
        if tool._unbound_method:
            raise TypeError("Register an instance's tool method, not an unbound method")
        with self._scheduler.condition:
            self._ensure_mutable_locked()
            if tool.requires_action_model and not self._action_model_available:
                return
            self._check_casefold_collision_locked(tool.name, replace=replace)
            self._tools[tool.name] = tool
            for name_map in self._provider_tool_names.values():
                name_map.pop(tool.name, None)

    def add_tools(self, tools: Iterable[Tool], *, replace: bool = False) -> None:
        """Atomically register declarations collected from explicitly chosen tool owners."""
        items = tuple(tools)
        for item in items:
            if item._unbound_method:
                raise TypeError(
                    "Register an instance's tool method, not an unbound method"
                )
        with self._scheduler.condition:
            self._ensure_mutable_locked()
            candidates: list[Tool] = []
            seen_fold: set[str] = set()
            for item in items:
                if item.requires_action_model and not self._action_model_available:
                    continue
                folded = item.name.casefold()
                if folded in seen_fold:
                    raise ValueError(f"Duplicate tool name in add_tools: {item.name!r}")
                self._check_casefold_collision_locked(item.name, replace=replace)
                seen_fold.add(folded)
                candidates.append(item)
            for item in candidates:
                self._tools[item.name] = item
                for name_map in self._provider_tool_names.values():
                    name_map.pop(item.name, None)

    def remove_tool(self, name: str, *, missing_ok: bool = False) -> Tool | None:
        """Remove a registered tool by name and return it (or ``None`` if ``missing_ok``)."""
        with self._scheduler.condition:
            self._ensure_mutable_locked()
            removed = self._tools.pop(name, None)
            if removed is not None:
                for name_map in self._provider_tool_names.values():
                    name_map.pop(name, None)
        if removed is None and not missing_ok:
            raise KeyError(f"Tool not registered: {name!r}")
        return removed

    def replace_tool(self, old_name: str, new_tool: Tool) -> None:
        """Replace ``old_name`` in place with ``new_tool`` (allowing a different name)."""
        if new_tool._unbound_method:
            raise TypeError("Register an instance's tool method, not an unbound method")
        with self._scheduler.condition:
            self._ensure_mutable_locked()
            if new_tool.requires_action_model and not self._action_model_available:
                raise ValueError(
                    f"Cannot replace {old_name!r} with {new_tool.name!r}: "
                    "tool requires an active action model"
                )
            if old_name not in self._tools:
                raise KeyError(f"Tool not registered: {old_name!r}")
            self._check_casefold_collision_locked(
                new_tool.name, replace=False, ignore_name=old_name
            )
            rebuilt: dict[str, Tool] = {}
            for existing_name, existing_tool in self._tools.items():
                if existing_name == old_name:
                    rebuilt[new_tool.name] = new_tool
                else:
                    rebuilt[existing_name] = existing_tool
            self._tools = rebuilt
            for name_map in self._provider_tool_names.values():
                name_map.pop(old_name, None)
                name_map.pop(new_tool.name, None)

    def add_mcp_servers(
        self,
        servers: Sequence["McpServerSpec"],
    ) -> tuple[str, ...]:
        """Register tools from unattached external MCP servers onto this toolkit.

        Servers already registered explicitly via :meth:`add_mcp_tools` or a
        mounted :class:`~rpent.tools.mcp_tools.McpToolProvider` are skipped so
        a robot can customize specific servers without duplicating them when
        ``get_toolkit`` attaches remaining ``RunConfig.mcp_servers``.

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
        every online planner. Servers listed in ``tools`` are recorded as
        attached so automatic server attachment skips them.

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

        self.mount(CommonTools(memory=self._memory))

    # ------------------------------------------------------------------
    # Image delivery & state properties
    # ------------------------------------------------------------------

    @property
    def image_delivery(self) -> ImageDeliveryPolicy:
        """Return the configured observation image delivery policy."""
        return self._image_delivery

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

    # ------------------------------------------------------------------
    # Planner-facing API
    # ------------------------------------------------------------------

    def list_tools(self) -> tuple[Tool, ...]:
        """Return the native declarations with templated descriptions resolved."""
        with self._scheduler.condition:
            tools = tuple(self._tools.values())
        return tuple(
            tool.wrap(description=substitute(tool.description))
            if "{{" in tool.description
            else tool
            for tool in tools
        )

    def get_tool(self, name: str) -> Tool | None:
        """Return the registered declaration for ``name``, if any."""
        with self._scheduler.condition:
            return self._tools.get(name)

    @property
    def parallel_readonly_tools(self) -> tuple[str, ...]:
        """Return tool names explicitly opted into parallel read-only batching."""
        with self._scheduler.condition:
            return tuple(
                tool.name for tool in self._tools.values() if tool.parallel_batchable
            )

    @property
    def argument_hints(self) -> Mapping[str, str]:
        """Return optional per-tool retry hints appended to validation errors."""
        return {}

    @contextmanager
    def _override_image_delivery(self, policy: ImageDeliveryPolicy) -> Iterator[None]:
        """Temporarily override this toolkit's image delivery policy during wrapper delegation."""
        validated = validate_image_delivery(policy)
        token = _image_delivery_override_var.set(validated)
        try:
            yield
        finally:
            _image_delivery_override_var.reset(token)

    def initial_observation(self) -> ToolResult | None:
        """Return an optional step-0 observation captured before the first turn."""
        if self._hooks is None:
            return None
        result = self._hooks.initial_observation()
        if result is None:
            return None
        override_policy = _image_delivery_override_var.get()
        effective_policy = (
            self._image_delivery if override_policy is None else override_policy
        )
        if result.images:
            result = self._apply_image_delivery(result, policy=effective_policy)
        return self._validate_json_result(result)

    def episode_status(self) -> Mapping[str, Any] | None:
        """Return optional structured native episode status and fault metadata."""
        if self._hooks is not None:
            return self._hooks.episode_status()
        return None

    def set_tool_budget(self, limit: int | None) -> None:
        """Start a task's budget, or clear its limit with None after cleanup."""
        if limit is not None and (type(limit) is not int or limit < 1):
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
        self,
        *,
        readonly: bool,
        exclusive: bool | None = None,
        lock_group: str | None = "robot",
        count_tool_call: bool = True,
    ) -> Iterator[None]:
        """Schedule an adapter-owned tool under the same budget and cancellation."""
        operation = self._scheduler.acquire(
            readonly=readonly,
            exclusive=exclusive,
            lock_group=lock_group,
            count_tool_call=count_tool_call,
        )
        token = _current_operation.set(operation)
        try:
            yield
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    @contextmanager
    def readonly_batch_operation(
        self, count: int, *, lock_group: str | None = "robot"
    ) -> Iterator[int]:
        """Atomically admit up to ``count`` read-only calls under one shared lease.

        Yields the number of admitted calls charged to the tool-call budget.
        When ``count == 0`` or the budget is already exhausted, yields ``0``
        without acquiring a scheduler lease or setting
        :func:`current_tool_operation`; callers must not run tool work in that
        case. Raises :class:`ToolCancelled` when ``count > 0`` and the toolkit
        is paused, closed, or cancelled while waiting.
        """
        operation, admitted = self._scheduler.acquire_readonly_batch(
            count, lock_group=lock_group
        )
        if operation is None:
            yield 0
            return
        token = _current_operation.set(operation)
        try:
            yield admitted
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def _invoke_handler(
        self,
        tool: Tool,
        name: str,
        input_dict: dict[str, Any],
        kwargs: dict[str, Any],
        *,
        capture: Any = None,
    ) -> tuple[ToolResult, bool]:
        handler_started = False
        uncertain_on_error = tool.may_have_side_effects_on_error
        try:
            self.raise_if_cancelled()
            if capture is not None:
                capture.start(action_source=tool.action_source)
            handler_started = True
            native = tool(**kwargs)
        except ToolRefusedError as exc:
            handler_started = False
            native = ToolResult(data={"error": str(exc)})
        except TypeError as exc:
            native = ToolResult(
                data={
                    "error": f"bad arguments for {name}: {exc}",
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
            logger.exception("Tool %s failed", name)
            native = ToolResult(
                data={"error": str(exc), "traceback": traceback.format_exc()},
                execution_uncertain=handler_started and uncertain_on_error,
            )
        return native, handler_started

    @staticmethod
    def _validate_json_result(
        native: ToolResult, *, action_contract: str | None = None
    ) -> ToolResult:
        try:
            json.dumps(native.to_dict(), allow_nan=False, default=str)
        except (TypeError, ValueError) as exc:
            err_data: dict[str, Any] = {
                "error": f"Tool result serialization failed: {exc}",
                "code": "tool_result_serialization_failed",
            }
            if action_contract is not None:
                err_data["action_contract"] = action_contract
            return ToolResult(
                data=err_data,
                images=native.images,
                image_metadata=native.image_metadata,
                execution_uncertain=native.execution_uncertain,
                _recorded_step=native._recorded_step,
            )
        return native

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        """Validate and execute read-only calls atomically under one shared lease per lock group.

        Mounted :class:`BatchScopeProvider` instances (for example,
        ``PerceptionToolProvider`` coalescing multiple text ``segment`` queries
        on one frame) automatically wrap admitted calls in their batch scope.
        Subclasses that customize batch execution can also use
        :meth:`readonly_batch_operation`.
        """
        return self._execute_readonly_batch(calls, apply_image_delivery=True)

    def _execute_readonly_batch(
        self,
        calls: Sequence[tuple[str, dict[str, Any]]],
        *,
        apply_image_delivery: bool = True,
    ) -> list[ToolResult]:
        override_policy = _image_delivery_override_var.get()
        effective_policy = (
            self._image_delivery if override_policy is None else override_policy
        )
        if not calls:
            return []
        results: list[ToolResult | None] = [None] * len(calls)
        valid_calls: list[tuple[int, Tool, str, dict[str, Any], dict[str, Any]]] = []
        with self._scheduler.condition:
            tools_snapshot = dict(self._tools)
            batch_providers = [
                (provider, dict(self._provider_tool_names.get(id(provider), {})))
                for provider in self._providers
                if isinstance(provider, BatchScopeProvider)
            ]
        for index, (name, input_dict) in enumerate(calls):
            tool = tools_snapshot.get(name)
            if tool is None:
                results[index] = ToolResult(data={"error": f"unknown tool: {name}"})
                continue
            if not tool.parallel_batchable:
                results[index] = ToolResult(
                    data={
                        "error": (
                            f"tool {name!r} is not marked parallel_batchable=True "
                            "and cannot run in a readonly batch"
                        )
                    }
                )
                continue
            try:
                kwargs = tool.validated_kwargs(input_dict)
            except ToolValidationError as exc:
                err_result = exc.to_result()
                if tool.action_contract is not None:
                    err_result.data.setdefault("action_contract", tool.action_contract)
                results[index] = err_result
                continue
            valid_calls.append((index, tool, name, input_dict, kwargs))

        if not valid_calls:
            return [result for result in results if result is not None]

        try:
            for lock_group, run_iter in groupby(
                valid_calls, key=lambda entry: entry[1].lock_group
            ):
                group_calls = list(run_iter)
                with self.readonly_batch_operation(
                    len(group_calls), lock_group=lock_group
                ) as admitted:
                    admitted_calls = group_calls[:admitted]
                    try:
                        with ExitStack() as stack:
                            for provider, name_map in batch_providers:
                                provider_calls = [
                                    (name_map[name], kwargs)
                                    for _, _, name, _, kwargs in admitted_calls
                                    if name in name_map
                                ]
                                if provider_calls:
                                    stack.enter_context(
                                        provider.readonly_batch_scope(provider_calls)
                                    )
                            for (
                                index,
                                tool,
                                name,
                                input_dict,
                                kwargs,
                            ) in admitted_calls:
                                native, _ = self._invoke_handler(
                                    tool, name, input_dict, kwargs
                                )
                                if tool.action_contract is not None:
                                    native.data.setdefault(
                                        "action_contract", tool.action_contract
                                    )
                                if apply_image_delivery and native.images:
                                    native = self._apply_image_delivery(
                                        native, policy=effective_policy
                                    )
                                results[index] = self._validate_json_result(
                                    native, action_contract=tool.action_contract
                                )
                    except ToolCancelled:
                        raise
                    except Exception as exc:
                        logger.exception("Batch scope provider failed")
                        tb = traceback.format_exc()
                        for index, tool, *_ in admitted_calls:
                            if results[index] is None:
                                err_data: dict[str, Any] = {
                                    "error": str(exc),
                                    "traceback": tb,
                                }
                                if tool.action_contract is not None:
                                    err_data["action_contract"] = tool.action_contract
                                results[index] = ToolResult(data=err_data)
                    for index, tool, *_ in group_calls[admitted:]:
                        limit_data: dict[str, Any] = {
                            "error": "RPent tool-call budget exhausted.",
                            "code": "tool_limit",
                        }
                        if tool.action_contract is not None:
                            limit_data["action_contract"] = tool.action_contract
                        results[index] = ToolResult(data=limit_data)
        except ToolCancelled as exc:
            for index, tool, *_ in valid_calls:
                if results[index] is None:
                    cancel_data: dict[str, Any] = {
                        "error": str(exc),
                        "code": "tool_cancelled",
                        "interrupted": True,
                    }
                    if tool.action_contract is not None:
                        cancel_data["action_contract"] = tool.action_contract
                    results[index] = ToolResult(data=cancel_data)
        return [result for result in results if result is not None]

    def _apply_image_delivery(
        self,
        result: ToolResult,
        *,
        policy: ImageDeliveryPolicy,
    ) -> ToolResult:
        if not result.images or policy == "all":
            return result
        pairs = list(result.iter_images())
        metadata = [meta for _, meta in pairs]
        kept_indices = _delivered_indices(metadata, policy)
        data = reconcile_selected_image_data(result.data, metadata, kept_indices)
        return ToolResult.from_images(
            data=data,
            images=(pairs[idx] for idx in kept_indices),
            execution_uncertain=result.execution_uncertain,
            recorded_step=result.recorded_step,
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Validate one call, execute it, and capture state when configured."""
        return self._execute_tool(name, input_dict, count_tool_call=True)

    def _execute_tool(
        self,
        name: str,
        input_dict: dict[str, Any],
        *,
        count_tool_call: bool = True,
        apply_image_delivery: bool = True,
    ) -> ToolResult:
        override_policy = _image_delivery_override_var.get()
        effective_policy = (
            self._image_delivery if override_policy is None else override_policy
        )
        tool = self.get_tool(name)
        if tool is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            kwargs = tool.validated_kwargs(input_dict)
        except ToolValidationError as exc:
            err_result = exc.to_result()
            if tool.action_contract is not None:
                err_result.data.setdefault("action_contract", tool.action_contract)
            return err_result

        try:
            operation = self._scheduler.acquire(
                readonly=tool.readonly,
                exclusive=tool.exclusive,
                lock_group=tool.lock_group,
                count_tool_call=count_tool_call,
            )
        except ToolLimitExceeded as exc:
            limit_data: dict[str, Any] = {"error": str(exc), "code": "tool_limit"}
            if tool.action_contract is not None:
                limit_data["action_contract"] = tool.action_contract
            return ToolResult(data=limit_data)
        except ToolCancelled as exc:
            cancel_data: dict[str, Any] = {
                "error": str(exc),
                "code": "tool_cancelled",
                "interrupted": True,
            }
            if tool.action_contract is not None:
                cancel_data["action_contract"] = tool.action_contract
            return ToolResult(data=cancel_data)

        token = _current_operation.set(operation)
        try:
            started = time.perf_counter()
            capture = current_tool_call.get()
            native, handler_started = self._invoke_handler(
                tool, name, input_dict, kwargs, capture=capture
            )

            if capture is not None and capture.started:
                capture.result(
                    Payload(
                        format="rpent.tool_result",
                        format_version="1",
                        data={"data": native.data, "images": native.images},
                        completeness="complete",
                    )
                )

            obs_mode = tool.observation_mode
            if obs_mode != "none" and handler_started and self._capture_observations:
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
                except ToolCancelled as exc:
                    native.data["error"] = str(exc)
                    native.data["code"] = "tool_cancelled"
                    native.data["interrupted"] = True
                    native.execution_uncertain = (
                        native.execution_uncertain
                        or tool.may_have_side_effects_on_error
                    )
                    if apply_image_delivery and native.images:
                        native = self._apply_image_delivery(
                            native, policy=effective_policy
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
                    if apply_image_delivery and native.images:
                        native = self._apply_image_delivery(
                            native, policy=effective_policy
                        )
                else:
                    record = (
                        self._state.latest_record() if self._state is not None else None
                    )
                    delivery_policy: ImageDeliveryPolicy = (
                        "none"
                        if effective_policy == "none"
                        else ("all" if obs_mode == "full" else effective_policy)
                    )
                    native_pairs = list(native.iter_images())
                    observed_pairs = list(observed.iter_images())
                    combined_pairs = native_pairs + observed_pairs
                    if (
                        apply_image_delivery
                        and delivery_policy != "all"
                        and combined_pairs
                    ):
                        combined_meta = [meta for _, meta in combined_pairs]
                        kept_indices = _delivered_indices(
                            combined_meta, delivery_policy
                        )
                        split = len(native_pairs)
                        kept_native = [idx for idx in kept_indices if idx < split]
                        kept_observed = [
                            idx - split for idx in kept_indices if idx >= split
                        ]
                        native_data = (
                            reconcile_selected_image_data(
                                native.data,
                                combined_meta[:split],
                                kept_native,
                            )
                            if native_pairs
                            else dict(native.data)
                        )
                        observed_data = (
                            reconcile_selected_image_data(
                                observed.data,
                                combined_meta[split:],
                                kept_observed,
                            )
                            if observed_pairs
                            else dict(observed.data)
                        )
                        final_images = [combined_pairs[idx] for idx in kept_indices]
                    else:
                        native_data = dict(native.data)
                        observed_data = dict(observed.data)
                        final_images = combined_pairs

                    if native.is_error:
                        for key, value in native_data.items():
                            observed_data.setdefault(key, value)
                        observed_data["error"] = native_data["error"]
                    elif tool.preserve_result and native_data:
                        observed_data.setdefault("tool_result", native_data)
                    if tool.action_contract is not None:
                        observed_data.setdefault(
                            "action_contract", tool.action_contract
                        )
                    native = ToolResult.from_images(
                        data=observed_data,
                        images=final_images,
                        execution_uncertain=(
                            native.execution_uncertain or observed.execution_uncertain
                        ),
                        recorded_step=observed.recorded_step,
                    )
                if record is not None:
                    self._publish_step(record)
            else:
                if tool.action_contract is not None:
                    native.data.setdefault("action_contract", tool.action_contract)
                if apply_image_delivery and native.images:
                    native = self._apply_image_delivery(native, policy=effective_policy)
            if tool.action_contract is not None:
                native.data.setdefault("action_contract", tool.action_contract)

            native = self._validate_json_result(
                native, action_contract=tool.action_contract
            )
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
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def observation_tool(self) -> str | None:
        """Select a readonly reader, skipping recorded views on an empty trace."""
        for name in ("observe", "view_env_state"):
            declaration = self.get_tool(name)
            if declaration is None or not declaration.readonly:
                continue
            if (
                name == "view_env_state"
                and self._state is not None
                and self._state.latest_record() is None
            ):
                return None
            return name
        return None

    def _read_observation_tool(self) -> tuple[str, ToolResult] | None:
        name = self.observation_tool()
        return (
            (
                name,
                self._execute_tool(
                    name,
                    {},
                    count_tool_call=False,
                    apply_image_delivery=False,
                ),
            )
            if name
            else None
        )

    def read_observation(
        self,
        *,
        max_images: int = MAX_IMAGES,
        max_total_image_bytes: int = MAX_IMAGE_BYTES,
    ) -> tuple[str, ToolResult] | None:
        """Read the preferred observation or recover its recorded artifacts without acting."""
        observation = self._read_observation_tool()
        record = self._state.latest_record() if self._state is not None else None
        delivery_policy = self._image_delivery
        if observation is not None:
            name, result = observation
            if (
                name == "view_env_state"
                and record is None
                and result.data.get("code") == "no_observation"
            ):
                return None
            if (
                name == "observe"
                or not result.is_error
                or record is None
                or result.data.get("code") in ("tool_cancelled", "cancelled")
            ):
                if not result.images:
                    return observation
                declaration = self.get_tool(name)
                fallback_step = (
                    record.step_idx
                    if name == "view_env_state" and record is not None
                    else None
                )
                preserved_step = result.recorded_step
                if preserved_step is None:
                    preserved_step = fallback_step
                pairs = list(result.iter_images(fallback_step=fallback_step))
                metadata = [meta for _, meta in pairs]
                effective_policy: ImageDeliveryPolicy = (
                    "none"
                    if delivery_policy == "none"
                    else (
                        "all"
                        if (
                            name == "observe"
                            or (
                                declaration is not None
                                and declaration.observation_mode == "full"
                            )
                        )
                        else delivery_policy
                    )
                )
                policy_indices = _delivered_indices(metadata, effective_policy)
                policy_pairs = [pairs[idx] for idx in policy_indices]
                selected_rel = _select_image_indices(
                    policy_pairs,
                    max_images=max_images,
                    max_total_image_bytes=max_total_image_bytes,
                )
                kept_indices = [policy_indices[rel] for rel in selected_rel]
                data = reconcile_selected_image_data(
                    result.data, metadata, kept_indices
                )
                return name, ToolResult.from_images(
                    data,
                    (pairs[idx] for idx in kept_indices),
                    execution_uncertain=result.execution_uncertain,
                    recorded_step=preserved_step,
                )
        if record is None:
            return None
        artifact_pairs = list(self._artifact_images(record))
        artifact_meta = [meta for _, meta in artifact_pairs]
        policy_indices = _delivered_indices(artifact_meta, delivery_policy)
        policy_pairs = [artifact_pairs[idx] for idx in policy_indices]
        selected_rel = _select_image_indices(
            policy_pairs,
            max_images=max_images,
            max_total_image_bytes=max_total_image_bytes,
        )
        kept_indices = [policy_indices[rel] for rel in selected_rel]
        return "artifacts", ToolResult.from_images(
            record.to_blob(),
            (artifact_pairs[idx] for idx in kept_indices),
            execution_uncertain=observation is not None
            and observation[1].execution_uncertain,
            recorded_step=record.step_idx,
        )

    def _artifact_images(
        self, record: StepRecord
    ) -> Iterator[tuple[bytes, CameraMetadata]]:
        for name in sorted(record.artifacts):
            path = Path(name)
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                continue
            try:
                raw = self.state.load_bytes(name, step=record.step_idx)
            except OSError:
                continue
            yield recorded_image(raw, record, path.stem, name)

    def refresh_observation(self) -> ToolResult:
        """Capture and publish a fresh observation without executing an action.

        Capture runs exclusively on ``lock_group="robot"`` without charging the
        tool-call budget. A paused or closed toolkit raises :class:`ToolCancelled`.
        If the refresh is cancelled during capture, a completed step is published
        before :class:`ToolCancelled` reaches the caller. Only the caller owning
        cancellation may resume calls.

        Returns:
            The fresh native observation, including its delivered images.
        """
        operation = self._scheduler.acquire(
            readonly=False,
            exclusive=True,
            lock_group="robot",
            count_tool_call=False,
        )
        token = _current_operation.set(operation)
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
            if observed.images:
                observed = self._apply_image_delivery(
                    observed, policy=self._image_delivery
                )
            return self._validate_json_result(observed)
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def capture_initial_state(self) -> ToolResult:
        """Capture and publish the step-0 observation right after toolkit assembly."""
        operation = self._scheduler.acquire(
            readonly=False,
            exclusive=True,
            lock_group="robot",
            count_tool_call=False,
        )
        token = _current_operation.set(operation)
        try:
            self.raise_if_cancelled()
            previous = self._state.latest_record() if self._state is not None else None
            observed = self.get_env_state(command={}, result={}, elapsed_s=0.0)
            record = self._state.latest_record() if self._state is not None else None
            if record is not None and (
                previous is None or record.step_idx != previous.step_idx
            ):
                self._publish_step(record)
            if observed.images:
                observed = self._apply_image_delivery(
                    observed, policy=self._image_delivery
                )
            return self._validate_json_result(observed)
        finally:
            _current_operation.reset(token)
            self._scheduler.release(operation)

    def _publish_step(self, record: StepRecord) -> None:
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
        if self._hooks is not None:
            return self._hooks.capture(
                command=command, result=result, elapsed_s=elapsed_s
            )
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Server lifecycle hooks (providers + backward-compatible subclasses)
    # ------------------------------------------------------------------

    def cancel_active_and_wait(self) -> None:
        """Pause admission, cancel queued and active calls, and wait for cleanup."""
        self._scheduler.wait(self._scheduler.cancel())

    def resume_calls(self) -> None:
        """Reopen admission after interrupted calls and their workers have drained."""
        self._scheduler.resume()

    def raise_if_cancelled(self) -> None:
        """Raise at an environment-defined safe cancellation boundary."""
        current = _current_operation.get()
        if current is not None and current.cancel_event.is_set():
            raise ToolCancelled("tool operation interrupted")
        with self._scheduler.condition:
            if (
                self._scheduler.paused
                or self._scheduler.closed
                or any(call.cancel_event.is_set() for call in self._scheduler.active)
            ):
                raise ToolCancelled("tool operation interrupted")

    def _close_providers(self) -> None:
        """Close all mounted providers in reverse order, safe against concurrency and BaseException."""
        with self._scheduler.condition:
            if (
                self._closing_providers
                and self._closing_providers_thread_id == threading.get_ident()
            ):
                return
            while self._closing_providers:
                self._scheduler.condition.wait()
            if self._providers_closed:
                return
            self._closing_providers = True
            self._closing_providers_thread_id = threading.get_ident()

        first_base_exc: BaseException | None = None
        interrupt_count = 0
        try:
            while True:
                with self._scheduler.condition:
                    if not self._providers:
                        self._provider_tool_names.clear()
                        self._provider_mounted_orig_names.clear()
                        self._providers_closed = True
                        break
                    provider = self._providers.pop()
                    self._provider_tool_names.pop(id(provider), None)
                    self._provider_mounted_orig_names.pop(id(provider), None)
                try:
                    provider.close()
                except Exception:
                    logger.warning(
                        "Provider %s close() failed", provider.name, exc_info=True
                    )
                except BaseException as exc:
                    logger.warning(
                        "Provider %s close() interrupted by %s",
                        provider.name,
                        type(exc).__name__,
                        exc_info=True,
                    )
                    if first_base_exc is None:
                        first_base_exc = exc
                    if isinstance(exc, KeyboardInterrupt):
                        interrupt_count += 1
                        if interrupt_count >= 2:
                            break
        finally:
            with self._scheduler.condition:
                self._closing_providers = False
                self._closing_providers_thread_id = None
                self._scheduler.condition.notify_all()
        if first_base_exc is not None:
            raise first_base_exc

    def _on_close(self) -> None:
        """Subclass hook executed during :meth:`close` after providers drain."""

    def _is_reentrant_close_locked(self) -> bool:
        """True when ``close()`` is re-entered by the thread already draining providers or running ``_on_close``."""
        tid = threading.get_ident()
        return (
            self._closing_providers and self._closing_providers_thread_id == tid
        ) or (self._running_on_close and self._running_on_close_thread_id == tid)

    def _run_on_close(self) -> None:
        """Run the ``_on_close`` hook at most once, serialized across threads."""
        with self._scheduler.condition:
            if (
                self._running_on_close
                and self._running_on_close_thread_id == threading.get_ident()
            ):
                return
            # Wait for any in-flight hook owned by another thread.
            while self._running_on_close:
                self._scheduler.condition.wait()
            if self._on_close_done:
                return
            self._running_on_close = True
            self._running_on_close_thread_id = threading.get_ident()
        try:
            self._on_close()
        finally:
            # Mark done even on failure: the hook is one-shot by contract.
            with self._scheduler.condition:
                self._running_on_close = False
                self._on_close_done = True
                self._running_on_close_thread_id = None
                self._scheduler.condition.notify_all()

    def close(self) -> None:
        """Idempotently drain active calls, close providers, and run ``_on_close``."""
        with self._scheduler.condition:
            if self._is_reentrant_close_locked():
                return
        calls = self._scheduler.cancel(close=True)
        first_error: BaseException | None = None

        def _record(step: str, exc: BaseException) -> None:
            nonlocal first_error
            if first_error is None:
                first_error = exc
            else:
                logger.warning(
                    "Toolkit %s failed after earlier close error",
                    step,
                    exc_info=True,
                )

        try:
            self.cancel_active_and_wait()
        except BaseException as exc:
            _record("cancel_active_and_wait()", exc)
        finally:
            try:
                self._scheduler.wait(calls)
            except BaseException as exc:
                _record("wait()", exc)
            try:
                self._close_providers()
            except BaseException as exc:
                _record("_close_providers()", exc)
            try:
                self._run_on_close()
            except BaseException as exc:
                _record("_on_close()", exc)
        if first_error is not None:
            raise first_error

    def exploration_continuation(self, *, explicit: bool = False) -> str | None:
        """Return a rule-checked continuation at an idle planner boundary."""
        return None

    def solved(self) -> bool:
        """Whether the env has reported the task complete.

        Ground truth for the session loop: an agent may call ``finish`` with
        ``status="success"`` on a cell it did not actually finish, so the
        handoff decision reads the environment (or ``EpisodeHooks.solved()``),
        not the agent.
        """
        if self._hooks is not None:
            return bool(self._hooks.solved())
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
