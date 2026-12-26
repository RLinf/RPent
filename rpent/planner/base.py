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

"""Shared abstract base class for high-level reasoning backends."""

from __future__ import annotations

import asyncio
import math
import os
import queue
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote, urlsplit, urlunsplit

from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.interaction import DashboardInteractionPort
from rpent.planner.stop import STOP_CATEGORIES as STOP_CATEGORIES
from rpent.planner.stop import normalize_stop_info as normalize_stop_info
from rpent.utils.config import (
    get_memory_dir,
    get_repo_root,
)
from rpent.utils.logging import get_logger

logger = get_logger("planner")

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from rpent.planner.context.strategy import BaseContextStrategy

    # These are contracts for the planner's own interfaces, not imports it
    # executes; keeping them here lets the CLI read this module's constants
    # without the planner packages installed.
    from rpent.tools.base import ToolResult
    from rpent.tools.toolkit import Toolkit

#: MCP namespace prefix for RPent tools (``mcp__<server>__<tool>``).
#: Toolkits expose plain tool names; planners add/strip this prefix.
MCP_TOOL_PREFIX = "mcp__rpent__"
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")
CODEX_SANDBOX_CHOICES = ("read-only", "workspace-write", "full-access")
CONTEXT_PLANNERS: tuple[str, ...] = ("api", "codex")


def resolve_model(planner: str, model: str | None) -> str | None:
    """Resolve the model using the planner's explicit/environment precedence."""
    return model or (os.environ.get("CODEX_MODEL") if planner == "codex" else None)


def resolve_codex_sandbox(
    planner: str | None,
    raw_codex_sandbox: str | None,
    strategy: BaseContextStrategy | None,
) -> str | None:
    """Resolve the effective Codex sandbox mode for ``planner`` and ``strategy``."""
    if planner != "codex":
        return None
    if raw_codex_sandbox is not None:
        return raw_codex_sandbox
    if strategy is None:
        return "full-access"
    if strategy.defaults.codex_sandbox is not None:
        return strategy.defaults.codex_sandbox
    return "read-only"


def add_mcp_prefix(name: str) -> str:
    """Return the namespaced MCP tool name for a bare tool name."""
    if name.startswith(MCP_TOOL_PREFIX):
        return name
    return f"{MCP_TOOL_PREFIX}{name}"


def strip_mcp_prefix(name: str) -> str:
    """Return the bare tool name, dropping the MCP namespace if present."""
    return name.removeprefix(MCP_TOOL_PREFIX)


def _normalize_google_endpoint(
    model: str, base_url: str | None
) -> tuple[str, str | None]:
    """Split a complete Gemini generateContent URL for the Google SDK."""
    if not base_url or not model.startswith("google:"):
        return model, base_url

    parsed = urlsplit(base_url)
    root_path, marker, endpoint = parsed.path.rpartition("/models/")
    if (
        not marker
        or not root_path.endswith("/v1beta")
        or not endpoint.endswith(":generateContent")
    ):
        return model, base_url

    endpoint_model = endpoint.removesuffix(":generateContent")
    if not endpoint_model or "/" in endpoint_model:
        return model, base_url

    if model.removeprefix("google:") != unquote(endpoint_model):
        raise ValueError("--model does not match the model in the Gemini endpoint URL")

    provider_path = root_path.removesuffix("/v1beta")
    provider_base_url = urlunsplit(parsed._replace(path=provider_path))
    return model, provider_base_url


async def _wait_for_cleanup(worker: asyncio.Future) -> None:
    """Finish cleanup asynchronously even if the caller is cancelled again."""
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled = True
    worker.result()
    if cancelled:
        raise asyncio.CancelledError


async def cancel_and_wait(cancel: Callable[[], Any]) -> None:
    """Drain tools without competing for their potentially saturated worker pool."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool-control") as pool:
        worker = asyncio.get_running_loop().run_in_executor(pool, cancel)
        await _wait_for_cleanup(worker)


async def execute_tool(toolkit: Toolkit, name: str, arguments: dict) -> ToolResult:
    """Retain tool workers, including queued executor jobs, through cancellation."""
    worker = asyncio.create_task(
        asyncio.to_thread(toolkit.execute_tool, name, arguments)
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        try:
            await cancel_and_wait(toolkit.cancel_active_and_wait)
        finally:
            await _wait_for_cleanup(worker)
        raise


class PlannerResult:
    """Result returned by a planner invocation.

    ``stop_reason`` optionally describes why planning ended, independently
    of environment success. For example, reaching a tool limit can stop
    planning without setting ``error``.
    """

    __slots__ = (
        "finish_result",
        "messages",
        "stats",
        "error",
        "stop_reason",
        "stop_info",
    )

    def __init__(
        self,
        *,
        finish_result: dict | None = None,
        messages: list[dict] | None = None,
        stats: dict | None = None,
        error: str | None = None,
        stop_reason: str | None = None,
        stop_info: dict | None = None,
    ):
        """Initialize a serializable planner result."""
        self.finish_result = (
            finish_result  # {"status": "success"/"failure"/"stuck", "summary": "..."}
        )
        self.messages = messages or []  # serialisable conversation transcript
        self.stats = (
            stats or {}
        )  # {"total_input_tokens", "total_output_tokens", "turns_used", "tool_calls"}
        self.error = error  # str | None  — set when the planner raises
        self.stop_reason = stop_reason
        self.stop_info = stop_info


def is_recoverable_agent_error(agent_error: str | None) -> bool:
    """Whether the error allows a fresh exploration session."""
    lowered = (agent_error or "").lower()
    return "timed out" in lowered or "planner response truncated" in lowered


def exploration_handoff(result: PlannerResult) -> Literal["next", "recover", "stop"]:
    """Return next for a normal handoff, recover for an allowed retry, or stop."""
    stop_info = getattr(result, "stop_info", None)
    if stop_info is None:
        stop_info = result.stats.get("stop_info")
    if stop_info is not None:
        if isinstance(stop_info, Mapping) and all(
            stop_info.get(key) is True
            for key in (
                "execution_certain",
                "result_delivery_complete",
                "cleanup_complete",
                "allow_new_session",
            )
        ):
            return "recover"
        return "stop"

    reason = getattr(result, "stop_reason", None) or result.stats.get("stop_reason")
    if reason == "response_truncated":
        return "recover"
    if normalize_stop_info(None, reason=reason)["category"] in {"cancelled", "error"}:
        return "stop"
    if result.error:
        return "recover" if is_recoverable_agent_error(result.error) else "stop"
    return "next"


class PlannerCancellation:
    """Cancel one planner run from its owning session thread."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requested = False
        self._callbacks: list[Callable[[], None]] = []
        self._task_cancellers: list[Callable[[], None]] = []

    @property
    def requested(self) -> bool:
        """Whether cancellation has been requested."""
        with self._lock:
            return self._requested

    def cancel(self) -> None:
        """Request cancellation before or during the planner loop."""
        with self._lock:
            if self._requested:
                return
            self._requested = True
            callbacks = list(self._callbacks)
            task_cancellers = list(self._task_cancellers)
        for callback in (*callbacks, *task_cancellers):
            try:
                callback()
            except Exception:
                logger.warning("Planner cancellation callback failed", exc_info=True)

    @contextmanager
    def bind(self, callback: Callable[[], None]) -> Iterator[None]:
        """Register ``callback`` while active; invoke immediately if already cancelled."""
        with self._lock:
            already_requested = self._requested
            if not already_requested:
                self._callbacks.append(callback)
        if already_requested:
            try:
                callback()
            except Exception:
                logger.warning("Planner cancellation callback failed", exc_info=True)
        try:
            yield
        finally:
            with self._lock:
                for idx in range(len(self._callbacks) - 1, -1, -1):
                    if self._callbacks[idx] is callback:
                        del self._callbacks[idx]
                        break

    async def _run(self, solve: Coroutine[Any, Any, PlannerResult]) -> PlannerResult:
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        assert task is not None

        def _cancel_task() -> None:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass

        with self._lock:
            if self._requested:
                raise asyncio.CancelledError
            self._task_cancellers.append(_cancel_task)
        try:
            return await solve
        finally:
            with self._lock:
                for idx in range(len(self._task_cancellers) - 1, -1, -1):
                    if self._task_cancellers[idx] is _cancel_task:
                        del self._task_cancellers[idx]
                        break


def run_planner_loop(
    solve: Coroutine[Any, Any, PlannerResult], cancellation: PlannerCancellation | None
) -> PlannerResult:
    """Run a planner loop with optional cancellation from another thread."""
    if cancellation is None:
        return asyncio.run(solve)
    with closing(solve):
        return asyncio.run(cancellation._run(solve))


class Planner(ABC):
    """A planner selects or supplies the actions used to solve a task.

    It is given one system prompt, one initial user message, and a set of
    tool definitions.  It returns a ``PlannerResult`` after the task is
    finished or the turn budget is exhausted.
    """

    @abstractmethod
    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
        cancellation: PlannerCancellation | None = None,
    ) -> PlannerResult:
        """Run the multi-turn agent loop until completion or budget.

        Args:
            system_prompt: System-level instructions (role, rules, workflow).
            user_message: Initial user message (task description, first steps).
            toolkit: The full :class:`~rpent.tools.toolkit.Toolkit`
                (common + robot tools). Backends derive ``tools_spec`` via
                ``toolkit.list_tools()`` and dispatch calls via
                ``toolkit.execute_tool()``.
            max_turns: RPent tool-call budget for this task, shared by follow-ups.
            input_queue: Optional queue of user-typed lines for interactive steering.
            dashboard_interaction: Optional Dashboard interaction channel.
            cancellation: Optional cancellation for the model loop.

        Returns:
            ``PlannerResult`` with finish status, conversation transcript,
            token-usage stats, and optional error string.
        """
        raise NotImplementedError

    def effective_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt actually sent to the model backend."""
        return system_prompt


# ---------------------------------------------------------------------------
# Planner construction
# ---------------------------------------------------------------------------


def build_api_model(model: str | None, base_url: str | None = None) -> "Model":
    """Resolve the pydantic-ai model used by the API planner.

    This is the single provider-resolution path: both :func:`build_planner`
    and the connectivity check in :mod:`rpent.planner.check` call it, so a
    passing check constructs the same model a real run will.

    The API key is always read from the provider's own env vars (e.g.
    ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``, ``OPENAI_API_KEY``). When
    ``base_url`` is given it overrides the provider's default endpoint or base
    URL environment variable.

    Args:
        model: Provider-prefixed model id, e.g. ``anthropic:claude-opus-4-8``.
        base_url: Base URL overriding the provider's own env var.

    Returns:
        The resolved pydantic-ai ``Model``.

    Raises:
        ValueError: If ``model`` is empty or conflicts with the endpoint model.
    """
    if not model:
        raise ValueError(
            "the 'api' planner requires a model id; pass --model with a "
            "provider prefix (e.g. 'anthropic:claude-opus-4-8', "
            "'google:Argon', 'openai:gpt-5.5', "
            "'openai-chat:glm-5.2')."
        )

    if model.startswith("google:"):
        base_url = base_url or os.environ.get("GEMINI_BASE_URL")
    model, base_url = _normalize_google_endpoint(model, base_url)

    import inspect

    from pydantic_ai.models import infer_model
    from pydantic_ai.providers import infer_provider, infer_provider_class

    def _provider_factory(provider_name: str):
        """Build the provider for ``provider_name``."""
        if not base_url:
            return infer_provider(provider_name)
        provider_cls = infer_provider_class(provider_name)
        params = inspect.signature(provider_cls.__init__).parameters
        kwargs = {}
        if "base_url" in params:
            kwargs["base_url"] = base_url
        return provider_cls(**kwargs)

    return infer_model(model, provider_factory=_provider_factory)


def _resolve_timeout_env(*env_names: str, default: float) -> float:
    for env_name in env_names:
        raw = os.environ.get(env_name)
        if not raw:
            continue
        try:
            parsed = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"{env_name} must be a finite positive number, got {raw!r}"
            ) from exc
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(
                f"{env_name} must be a finite positive number, got {raw!r}"
            )
        return parsed
    return float(default)


def _validate_planner_timeout(planner_timeout_s: int | float | None) -> float | None:
    if planner_timeout_s is None:
        return None
    if (
        isinstance(planner_timeout_s, bool)
        or not isinstance(planner_timeout_s, (int, float))
        or not math.isfinite(planner_timeout_s)
        or planner_timeout_s <= 0
    ):
        raise ValueError("planner_timeout_s must be finite and greater than 0")
    return float(planner_timeout_s)


def _resolve_context_turn_timeout(planner_type: str) -> float:
    from rpent.planner.stateless.model_backends.codex import (
        DEFAULT_CODEX_TURN_TIMEOUT_S,
    )
    from rpent.planner.stateless.retry import DEFAULT_TURN_TIMEOUT_S

    default = (
        DEFAULT_CODEX_TURN_TIMEOUT_S
        if planner_type == "codex"
        else DEFAULT_TURN_TIMEOUT_S
    )
    return _resolve_timeout_env("RPENT_TURN_TIMEOUT_S", default=default)


def _validate_max_tokens(max_tokens: Any) -> int:
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        raise ValueError("max_tokens must be a positive integer")
    return max_tokens


def _resolve_api_context_window(resolved_model: Any, context_window: int | None) -> int:
    from rpent.planner.context.types import DEFAULT_MAX_INPUT_TOKENS

    if context_window is not None:
        return context_window
    from pydantic_ai_harness.compaction import resolve_context_window

    resolved_ctx = resolve_context_window(resolved_model)
    if isinstance(resolved_ctx, int) and resolved_ctx > 0:
        return resolved_ctx
    return DEFAULT_MAX_INPUT_TOKENS


def build_context_planner(
    planner_type: str,
    *,
    context_strategy: str | None = None,
    strategy: BaseContextStrategy | None = None,
    output_dir: str | Path | None = None,
    base_url: str | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
    context_window: int | None = None,
    planner_timeout_s: float | None = None,
    reasoning_effort: str | None = None,
    codex_sandbox: str | None = None,
    codex_transport: Literal["text", "items"] | None = None,
    dashboard_events: DashboardEventSink | None = None,
    no_images: bool = False,
) -> Planner:
    """Assemble ``StatelessPlanner`` from a context strategy and backend.

    Args:
        planner_type: Backend family (``"api"`` or ``"codex"``).
        context_strategy: Registered stateless strategy name.
        strategy: Pre-constructed ``BaseContextStrategy`` instance.
        output_dir: Optional directory for planner artifacts.
        base_url: Optional provider endpoint override.
        model: Optional model identifier.
        max_tokens: Maximum output tokens per model call.
        context_window: Optional input token window override.
        planner_timeout_s: Optional total planner wall-clock timeout in seconds.
        reasoning_effort: Optional reasoning effort override.
        codex_sandbox: Optional Codex sandbox mode override.
        codex_transport: Optional Codex stateless transport mode: ``"text"``
            (default when ``None``) uses ``CodexTextBackend`` and ``"items"``
            uses ``CodexItemsBackend`` (``thread/inject_items``). Only valid
            when ``planner_type == "codex"``.
        dashboard_events: Optional dashboard event sink.
        no_images: Omit images from model requests when ``True``.

    Returns:
        Configured ``StatelessPlanner`` instance.

    Raises:
        ValueError: If ``codex_transport`` is not ``"text"``, ``"items"``, or
            ``None``; if ``codex_transport`` is set for a non-``"codex"``
            ``planner_type``; or if strategy/planner arguments are invalid.
    """
    from rpent.planner.context.strategy import (
        TurnContext,
        load_strategy,
        require_strategy_context,
    )
    from rpent.planner.context.types import DEFAULT_MAX_INPUT_TOKENS
    from rpent.planner.stateless.planner import StatelessPlanner

    validated_timeout_s = _validate_planner_timeout(planner_timeout_s)
    validated_max_tokens = _validate_max_tokens(max_tokens)
    if codex_transport is not None and codex_transport not in ("text", "items"):
        raise ValueError(
            f"unsupported codex_transport: {codex_transport!r} "
            "(expected 'text' or 'items')"
        )
    if codex_transport is not None and planner_type != "codex":
        raise ValueError("codex_transport is only supported when planner_type='codex'")

    if strategy is None:
        if context_strategy is None:
            raise ValueError(
                "build_context_planner requires context_strategy or strategy"
            )
        strategy = load_strategy(context_strategy)
        if strategy is None:
            raise ValueError(
                "build_context_planner requires a stateless context_strategy "
                "(not 'default')"
            )
    elif context_strategy is not None and context_strategy.strip() == "default":
        raise ValueError(
            "build_context_planner requires a stateless context_strategy "
            "(not 'default')"
        )
    strategy = require_strategy_context(
        strategy, TurnContext, caller="build_context_planner"
    )
    if planner_type not in CONTEXT_PLANNERS:
        raise ValueError(
            f"Stateless context strategy {strategy.name!r} is only supported for "
            f"api and codex planners, got {planner_type!r}"
        )

    effective_turn_timeout = _resolve_context_turn_timeout(planner_type)
    effective_reasoning = (
        strategy.defaults.reasoning_effort
        if reasoning_effort is None and strategy.defaults.reasoning_effort is not None
        else ("high" if reasoning_effort is None else reasoning_effort)
    )

    if planner_type == "api":
        from rpent.planner.stateless.model_backends.api import ApiBackend

        resolved_model = build_api_model(model, base_url)
        effective_ctx = _resolve_api_context_window(resolved_model, context_window)
        backend = ApiBackend(
            model=resolved_model,
            max_tokens=validated_max_tokens,
            reasoning_effort=effective_reasoning,
            no_images=no_images,
            timeout_s=effective_turn_timeout,
        )
    else:
        from rpent.planner.stateless.model_backends.codex import (
            CodexItemsBackend,
            CodexTextBackend,
        )

        effective_ctx = (
            DEFAULT_MAX_INPUT_TOKENS if context_window is None else context_window
        )
        effective_sandbox = resolve_codex_sandbox("codex", codex_sandbox, strategy)
        assert effective_sandbox is not None
        backend_cls = (
            CodexItemsBackend if codex_transport == "items" else CodexTextBackend
        )
        backend = backend_cls(
            model=model,
            reasoning_effort=effective_reasoning,
            base_url=base_url,
            timeout_s=effective_turn_timeout,
            sandbox=effective_sandbox,
            no_images=no_images,
        )

    if validated_timeout_s is None:
        effective_planner_timeout_s = (
            _resolve_timeout_env("CODEX_TIMEOUT_S", "CELL_TIMEOUT_S", default=1200.0)
            if planner_type == "codex"
            else _resolve_timeout_env("CELL_TIMEOUT_S", default=1200.0)
        )
    else:
        effective_planner_timeout_s = validated_timeout_s

    return StatelessPlanner(
        backend,
        strategy=strategy,
        context_window=effective_ctx,
        planner_timeout_s=effective_planner_timeout_s,
        turn_timeout_s=effective_turn_timeout,
        no_images=no_images,
        output_dir=output_dir,
        dashboard_events=dashboard_events,
    )


def build_planner(
    planner_type: str,
    *,
    output_dir: str | Path,
    recipe_tag: str,
    robot_name: str,
    base_url: str | None = None,
    model: str | None = None,
    memory_dir: str | Path | None = None,
    use_memory: bool = True,
    max_tokens: int = 8192,
    context_window: int | None = None,
    planner_timeout_s: int | float | None = None,
    reasoning_effort: str | None = None,
    codex_sandbox: str | None = None,
    codex_transport: Literal["text", "items"] | None = None,
    claude_code_max_budget_usd: float | None = None,
    dashboard_events: DashboardEventSink,
    no_images: bool = False,
    interactive: bool = False,
    context_strategy: str = "default",
    strategy: BaseContextStrategy | None = None,
) -> Planner:
    """Build a planner for the given backend, resolving credentials from env vars."""
    validated_timeout_s = _validate_planner_timeout(planner_timeout_s)
    max_tokens = _validate_max_tokens(max_tokens)
    # Imports are deferred to avoid a circular import: api_loop / claude_code /
    # codex / gemini_cli / opencode all import from this module (PlannerResult).
    from rpent.planner.check import ACP_PLANNERS

    context_strategy = context_strategy.strip()
    if strategy is not None and context_strategy == "default":
        context_strategy = strategy.name
    if context_strategy != "default" or strategy is not None:
        return build_context_planner(
            planner_type,
            context_strategy=context_strategy,
            strategy=strategy,
            output_dir=output_dir,
            base_url=base_url,
            model=model,
            max_tokens=max_tokens,
            context_window=context_window,
            planner_timeout_s=validated_timeout_s,
            reasoning_effort=reasoning_effort,
            codex_sandbox=codex_sandbox,
            codex_transport=codex_transport,
            dashboard_events=dashboard_events,
            no_images=no_images,
        )

    if codex_transport is not None:
        raise ValueError(
            "codex_transport requires a non-default stateless context_strategy"
        )

    # CLI planners reach the memory corpus only through these extra directories.
    memory_dirs = [str(memory_dir or get_memory_dir(robot_name))] if use_memory else []
    if planner_type == "api":
        from rpent.planner.api_loop import ApiAgentLoop

        api_model = build_api_model(model, base_url)
        api_timeout_s = (
            validated_timeout_s
            if validated_timeout_s is not None
            else _resolve_timeout_env("CELL_TIMEOUT_S", default=1200.0)
        )
        api_reasoning_effort = "none" if reasoning_effort is None else reasoning_effort
        return ApiAgentLoop(
            model=api_model,
            max_tokens=max_tokens,
            context_window=context_window,
            reasoning_effort=api_reasoning_effort,
            dashboard_events=dashboard_events,
            no_images=no_images,
            timeout_s=api_timeout_s,
            interactive=interactive,
        )
    if planner_type == "claude_code":
        from rpent.planner.claude_code import ClaudeCodePlanner

        cc_timeout_s = (
            validated_timeout_s
            if validated_timeout_s is not None
            else _resolve_timeout_env("CELL_TIMEOUT_S", default=1200.0)
        )
        cc_budget = claude_code_max_budget_usd
        if cc_budget is None:
            cc_budget = float(os.environ.get("MAX_BUDGET_USD", "10"))
        cc_reasoning_effort = "none" if reasoning_effort is None else reasoning_effort
        return ClaudeCodePlanner(
            output_dir=output_dir,
            repo_root=get_repo_root(),
            model=model or "sonnet",
            timeout_s=cc_timeout_s,
            max_budget_usd=cc_budget,
            extra_dirs=memory_dirs,
            output_path=Path(output_dir) / f"claude_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=cc_reasoning_effort,
        )
    if planner_type == "codex":
        from rpent.planner.codex import CodexPlanner

        cx_timeout_s = (
            validated_timeout_s
            if validated_timeout_s is not None
            else _resolve_timeout_env(
                "CODEX_TIMEOUT_S", "CELL_TIMEOUT_S", default=1200.0
            )
        )
        effective_sandbox = "full-access" if codex_sandbox is None else codex_sandbox
        cx_reasoning_effort = "none" if reasoning_effort is None else reasoning_effort
        return CodexPlanner(
            output_dir=output_dir,
            repo_root=get_repo_root(),
            model=model,
            timeout_s=cx_timeout_s,
            extra_dirs=memory_dirs,
            output_path=Path(output_dir) / f"codex_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=cx_reasoning_effort,
            sandbox=effective_sandbox,
        )
    if planner_type in ACP_PLANNERS:
        from rpent.planner.gemini_cli import GeminiCliPlanner
        from rpent.planner.opencode import OpenCodePlanner

        timeout_s = (
            validated_timeout_s
            if validated_timeout_s is not None
            else (
                _resolve_timeout_env(
                    "GEMINI_CLI_TIMEOUT_S", "CELL_TIMEOUT_S", default=1200.0
                )
                if planner_type == "gemini_cli"
                else _resolve_timeout_env("CELL_TIMEOUT_S", default=1200.0)
            )
        )
        planner_class = (
            GeminiCliPlanner if planner_type == "gemini_cli" else OpenCodePlanner
        )
        prefix = "gemini" if planner_type == "gemini_cli" else "opencode"
        acp_reasoning_effort = "none" if reasoning_effort is None else reasoning_effort
        return planner_class(
            output_dir=str(output_dir),
            model=model,
            timeout_s=timeout_s,
            output_path=Path(output_dir) / f"{prefix}_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=acp_reasoning_effort,
        )
    if planner_type == "flash":
        from rpent.planner.flash import FlashPlanner

        return FlashPlanner(
            recipe_tag=recipe_tag,
            robot_name=robot_name,
        )
    raise ValueError(f"unknown planner_type: {planner_type}")
