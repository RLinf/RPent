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
import os
import queue
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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

if TYPE_CHECKING:
    from pydantic_ai.models import Model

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


def resolve_model(
    planner: str,
    model: str | None,
    *,
    stateless_backend: str = "codex",
) -> str | None:
    """Resolve the model using the planner's explicit/environment precedence."""
    if model:
        return model
    if planner == "codex":
        return os.environ.get("CODEX_MODEL")
    if planner == "stateless" and stateless_backend == "codex":
        from rpent.stateless.backends import DEFAULT_CODEX_STATELESS_MODEL

        return os.environ.get("CODEX_MODEL") or DEFAULT_CODEX_STATELESS_MODEL
    return None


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


async def cancel_and_wait(cancel: Callable[[], None]) -> None:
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

        Returns:
            ``PlannerResult`` with finish status, conversation transcript,
            token-usage stats, and optional error string.
        """
        raise NotImplementedError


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


def build_planner(
    planner_type: str,
    *,
    output_dir: str | Path,
    recipe_tag: str,
    robot_name: str,
    base_url: str | None = None,
    model: str | None = None,
    subagent: str | None = None,
    memory_dir: str | Path | None = None,
    use_memory: bool = True,
    max_tokens: int = 8192,
    planner_timeout_s: int | None = None,
    reasoning_effort: str = "none",
    codex_sandbox: str = "full-access",
    claude_code_max_budget_usd: float | None = None,
    dashboard_events: DashboardEventSink,
    no_images: bool = False,
    interactive: bool = False,
    stateless_backend: str = "codex",
    max_cells: int = 120,
    max_input_tokens: int = 300_000,
    stateless_tool_choice: str | None = None,
    turn_retries: int = 3,
    capacity_fast_retries: int | None = None,
    turn_retry_backoff_s: float = 30.0,
    turn_retry_max_backoff_s: float | None = None,
    wall_timeout_s: float | None = None,
    codex_stream_max_retries: int | None = 0,
    model_overrides: Any = None,
    full_feedback_layout: str | None = None,
    async_observer: bool = False,
    observer_model: str | None = None,
    observer_base_url: str | None = None,
    observer_api_key: str | None = None,
    observer_mid_act: bool | None = None,
    observer_mid_act_poll_interval_s: float | None = None,
    observer_mid_act_min_steps: int | None = None,
    observer_mid_act_confirm_count: int | None = None,
    observer_planning_poll_interval_s: float | None = None,
    inference_context: Any | None = None,
) -> Planner:
    """Build a planner and optional subagent sharing its model and credentials."""
    from rpent.planner.subagents import validate_subagent

    validate_subagent(planner_type, subagent)
    # Imports are deferred to avoid a circular import: api_loop / claude_code /
    # codex / gemini_cli / opencode all import from this module (PlannerResult).
    from rpent.planner.check import ACP_PLANNERS

    # CLI planners reach the memory corpus only through these extra directories.
    memory_dirs = [str(memory_dir or get_memory_dir(robot_name))] if use_memory else []
    if planner_type == "api":
        from rpent.planner.api_loop import ApiAgentLoop

        api_model = build_api_model(model, base_url)
        api_timeout_s = planner_timeout_s
        if api_timeout_s is None:
            api_timeout_s = int(os.environ.get("CELL_TIMEOUT_S", "1200"))
        return ApiAgentLoop(
            model=api_model,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            dashboard_events=dashboard_events,
            no_images=no_images,
            timeout_s=api_timeout_s,
            interactive=interactive,
            subagent_name=subagent,
            model_overrides=model_overrides,
        )
    if planner_type == "stateless":
        from rpent.stateless import (
            ApiStatelessBackend,
            CodexStatelessBackend,
            StatelessCodeLoop,
        )

        stateless_dir = Path(output_dir) / "stateless"
        if stateless_backend == "codex":
            turn_timeout_s = (
                float(planner_timeout_s)
                if planner_timeout_s is not None
                else float(os.environ.get("CODEX_TIMEOUT_S", "1800"))
            )
            codex_retries = (
                None
                if codex_stream_max_retries is None or codex_stream_max_retries < 0
                else codex_stream_max_retries
            )
            backend: Any = CodexStatelessBackend(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_s=turn_timeout_s,
                sandbox="read-only",
                no_images=no_images,
                output_dir=stateless_dir,
                stream_max_retries=codex_retries,
                request_max_retries=codex_retries,
            )
        elif stateless_backend == "api":
            api_model = build_api_model(model, base_url)
            turn_timeout_s = (
                float(planner_timeout_s)
                if planner_timeout_s is not None
                else float(os.environ.get("CELL_TIMEOUT_S", "600"))
            )
            backend = ApiStatelessBackend(
                model=api_model,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                tool_choice=stateless_tool_choice,
                model_overrides=model_overrides,
                max_input_tokens=max_input_tokens,
                no_images=no_images,
                timeout_s=turn_timeout_s,
                output_dir=stateless_dir,
                inference_context=inference_context,
            )
        elif stateless_backend == "stream":
            from rpent.stateless.duplex_stream import StreamingApiStatelessBackend

            planner_ep = (
                inference_context.planner if inference_context is not None else None
            )
            stream_url = (
                base_url
                or (
                    getattr(planner_ep, "url", None) if planner_ep is not None else None
                )
                or os.environ.get("OPENAI_BASE_URL")
                or "http://127.0.0.1:8000/v1"
            )
            raw_model = (
                model
                or (
                    getattr(planner_ep, "model", None)
                    if planner_ep is not None
                    else None
                )
                or os.environ.get("OMNI_MODEL")
                or "default"
            )
            for prefix in ("openai-chat:", "openai:"):
                if raw_model.startswith(prefix):
                    raw_model = raw_model[len(prefix) :]
                    break
            stream_key = (
                (
                    getattr(planner_ep, "api_key", None)
                    if planner_ep is not None
                    else None
                )
                or os.environ.get("OPENAI_API_KEY")
                or "EMPTY"
            )
            turn_timeout_s = (
                float(planner_timeout_s)
                if planner_timeout_s is not None
                else float(os.environ.get("CELL_TIMEOUT_S", "600"))
            )
            backend = StreamingApiStatelessBackend(
                base_url=str(stream_url),
                model_name=str(raw_model),
                api_key=stream_key,
                planner_endpoint=planner_ep,
                inference_context=inference_context,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                tool_choice=stateless_tool_choice,
                model_overrides=model_overrides,
                max_input_tokens=max_input_tokens,
                no_images=no_images,
                timeout_s=turn_timeout_s,
                output_dir=stateless_dir,
            )
        else:
            raise ValueError(f"unknown stateless_backend: {stateless_backend}")
        observer_instance = None
        if async_observer:
            from rpent.stateless.async_observer import (
                AsyncEnvironmentObserver,
                AsyncObserverConfig,
            )

            resolved_obs_base_url = observer_base_url or base_url
            if not resolved_obs_base_url or not observer_model:
                raise ValueError(
                    "async_observer requires observer_model and observer_base_url/base_url"
                )
            resolved_api_key = (
                observer_api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
            )
            obs_kwargs: dict[str, Any] = {
                "base_url": resolved_obs_base_url,
                "model": observer_model,
                "api_key": resolved_api_key,
            }
            if observer_mid_act is not None:
                obs_kwargs["enable_mid_act_observer"] = bool(observer_mid_act)
            if observer_mid_act_poll_interval_s is not None:
                obs_kwargs["mid_act_poll_interval_s"] = float(
                    observer_mid_act_poll_interval_s
                )
            if observer_mid_act_min_steps is not None:
                obs_kwargs["mid_act_min_steps"] = int(observer_mid_act_min_steps)
            if observer_mid_act_confirm_count is not None:
                obs_kwargs["mid_act_confirm_count"] = int(
                    observer_mid_act_confirm_count
                )
            if observer_planning_poll_interval_s is not None:
                obs_kwargs["planning_poll_interval_s"] = float(
                    observer_planning_poll_interval_s
                )
            observer_instance = AsyncEnvironmentObserver(
                AsyncObserverConfig(**obs_kwargs),
                output_dir=stateless_dir,
                inference_context=inference_context,
            )
        return StatelessCodeLoop(
            backend=backend,
            output_dir=output_dir,
            max_cells=max_cells,
            max_input_tokens=max_input_tokens,
            turn_timeout_s=turn_timeout_s,
            wall_timeout_s=wall_timeout_s,
            turn_retries=turn_retries,
            capacity_fast_retries=capacity_fast_retries,
            turn_retry_backoff_s=turn_retry_backoff_s,
            turn_retry_max_backoff_s=turn_retry_max_backoff_s,
            dashboard_events=dashboard_events,
            no_images=no_images,
            full_feedback_layout=full_feedback_layout,
            async_observer=observer_instance,
            auto_bind_observer=async_observer,
            inference_context=inference_context,
        )
    if planner_type == "claude_code":
        from rpent.planner.claude_code import ClaudeCodePlanner

        cc_timeout_s = planner_timeout_s
        if cc_timeout_s is None:
            cc_timeout_s = int(os.environ.get("CELL_TIMEOUT_S", "1200"))
        cc_budget = claude_code_max_budget_usd
        if cc_budget is None:
            cc_budget = float(os.environ.get("MAX_BUDGET_USD", "10"))
        return ClaudeCodePlanner(
            output_dir=output_dir,
            repo_root=get_repo_root(),
            model=model or "sonnet",
            timeout_s=cc_timeout_s,
            max_budget_usd=cc_budget,
            extra_dirs=memory_dirs,
            output_path=Path(output_dir) / f"claude_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=reasoning_effort,
            subagent_name=subagent,
        )
    if planner_type == "codex":
        from rpent.planner.codex import CodexPlanner

        cx_timeout_s = planner_timeout_s
        if cx_timeout_s is None:
            cx_timeout_s = int(
                os.environ.get(
                    "CODEX_TIMEOUT_S",
                    os.environ.get("CELL_TIMEOUT_S", "1200"),
                )
            )
        return CodexPlanner(
            output_dir=output_dir,
            repo_root=get_repo_root(),
            model=model,
            timeout_s=cx_timeout_s,
            extra_dirs=memory_dirs,
            output_path=Path(output_dir) / f"codex_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=reasoning_effort,
            sandbox=codex_sandbox,
            subagent_name=subagent,
        )
    if planner_type in ACP_PLANNERS:
        from rpent.planner.gemini_cli import GeminiCliPlanner
        from rpent.planner.opencode import OpenCodePlanner

        timeout_s = planner_timeout_s
        if timeout_s is None:
            timeout_s = int(
                os.environ.get(
                    "GEMINI_CLI_TIMEOUT_S"
                    if planner_type == "gemini_cli"
                    else "CELL_TIMEOUT_S",
                    os.environ.get("CELL_TIMEOUT_S", "1200"),
                )
            )
        planner_class = (
            GeminiCliPlanner if planner_type == "gemini_cli" else OpenCodePlanner
        )
        prefix = "gemini" if planner_type == "gemini_cli" else "opencode"
        return planner_class(
            output_dir=str(output_dir),
            model=model,
            timeout_s=timeout_s,
            output_path=Path(output_dir) / f"{prefix}_{recipe_tag}.txt",
            dashboard_events=dashboard_events,
            reasoning_effort=reasoning_effort,
        )
    if planner_type == "flash":
        from rpent.planner.flash import FlashPlanner

        return FlashPlanner(
            recipe_tag=recipe_tag,
            robot_name=robot_name,
        )
    raise ValueError(f"unknown planner_type: {planner_type}")
