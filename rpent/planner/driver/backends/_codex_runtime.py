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

"""Codex stateless config isolation, MCP bridge, and stream event runtime."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from rpent.planner._codex_shared import (
    _extract_usage_tuple,
    format_disabled_skills_override,
)
from rpent.planner.context.types import PYTHON_TOOL_NAME, ToolCallPart
from rpent.planner.driver.driver import BackendTurnResult
from rpent.planner.driver.gate import PYTHON_TOOL_DESCRIPTION, PYTHON_TOOL_SCHEMA
from rpent.planner.driver.retry import classify_error, is_context_window_error
from rpent.planner.utils.sdk import (
    get_field,
    json_object,
    jsonable,
    status_field,
    unwrap,
)
from rpent.session.env_capture import current_tool_call
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.driver.gate import _ToolGate

logger = get_logger("stateless.backends.codex_runtime")

# Client-side Codex capabilities disabled in stateless mode so only the
# single-cell MCP submission tool is available to the model.
CODEX_STATELESS_DISABLED_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "multi_agent",
    "hooks",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "computer_use",
    "image_generation",
    "code_mode",
    "goals",
    "sleep_tool",
    "skill_search",
    "skill_mcp_dependency_install",
    "view_image",
    "tool_suggest",
    "remote_plugin",
    "workspace_dependencies",
)

_CODEX_STATELESS_OVERRIDES: tuple[str, ...] = (
    *(f"features.{feature}=false" for feature in CODEX_STATELESS_DISABLED_FEATURES),
    "features.skip_host_skill_discovery=true",
    # Codex requires its local host even for direct MCP tools; disabling it hides
    # the rpent python tool as well. Shell, browser, and file tools remain off.
    "features.code_mode_host=true",
    "memories.use_memories=false",
    "memories.generate_memories=false",
    'developer_instructions=""',
    "tools.view_image=false",
    'web_search="disabled"',
)


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")).expanduser()


def _reject_host_mcp_servers(cwd: str) -> None:
    """Reject host or project Codex configs that declare active ``mcp_servers``."""
    cwd_path = Path(cwd).resolve()
    candidates = (
        _codex_home() / "config.toml",
        *(p / ".codex/config.toml" for p in (cwd_path, *cwd_path.parents)),
        Path("/etc/codex/config.toml"),
        Path("/etc/codex/managed_config.toml"),
    )
    hint = (
        "remove conflicting entries or use a separate CODEX_HOME "
        "(see docs: planner-codex-isolation)."
    )
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise RuntimeError(
                f"Cannot verify Codex MCP isolation in {path}: {exc}; {hint}"
            ) from exc
        servers = data.get("mcp_servers")
        if servers is not None and not isinstance(servers, dict):
            raise RuntimeError(f"Unexpected mcp_servers entry in {path}; {hint}")
        if isinstance(servers, dict) and "rpent" in servers:
            raise RuntimeError(
                f"Codex stateless mode refuses to start: {path} declares "
                f"[mcp_servers.rpent] (even when disabled, it overrides RPent's "
                f"submission server); {hint}"
            )
        active = sorted(
            str(k)
            for k, v in (servers or {}).items()
            if not (isinstance(v, dict) and v.get("enabled") is False)
        )
        if active:
            raise RuntimeError(
                f"Codex stateless mode refuses to start: {path} configures extra "
                f"mcp_servers ({', '.join(active)}) merged with RPent's override; {hint}"
            )


def _codex_mcp_isolation_override(
    mcp_url: str, *, submission_tool: str = PYTHON_TOOL_NAME
) -> str:
    """Register RPent's ``rpent`` MCP server override (merged with host config)."""
    return (
        f"mcp_servers={{rpent={{url={json.dumps(mcp_url)},"
        f"enabled_tools=[{json.dumps(submission_tool)}],"
        f'required=true,default_tools_approval_mode="approve",'
        f'tools={{{submission_tool}={{approval_mode="approve",output_token_limit=30000}}}}}}}}'
    )


def _walk_skills_no_cycles(root: Path) -> set[Path]:
    """Walk ``root`` following symlinks while guarding against directory cycles."""
    found: set[Path] = set()
    visited_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            st = os.stat(dirpath)
        except OSError:
            dirnames[:] = []
            continue
        dir_key = (st.st_dev, st.st_ino)
        if dir_key in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_key)
        if "SKILL.md" in filenames:
            try:
                resolved = (Path(dirpath) / "SKILL.md").resolve()
                if resolved.is_file():
                    found.add(resolved)
            except OSError:
                pass
    return found


def _codex_disabled_host_skills_override(cwd: str) -> str | None:
    """Build a ``skills.config=[...]`` override disabling host ``SKILL.md`` files."""
    roots = (
        _codex_home() / "skills",
        Path.home() / ".agents/skills",
        Path(cwd) / ".agents/skills",
    )
    seen: set[Path] = set()
    for root in roots:
        try:
            is_dir = root.is_dir()
        except OSError:
            continue
        if is_dir:
            seen.update(_walk_skills_no_cycles(root))
    if not seen:
        return None
    return format_disabled_skills_override(seen)


def build_stateless_codex_config(
    *,
    mcp_url: str,
    base_url: str | None,
    api_key: str | None,
    cwd: str,
    sandbox: str = "read-only",
    trace_root: Path | None = None,
) -> Any:
    """Build an isolated ``openai_codex.CodexConfig`` for stateless turns."""
    from rpent.planner._codex_shared import PROVIDER_ID, build_codex_config

    _reject_host_mcp_servers(cwd)
    base_cfg = build_codex_config(
        mcp_url=None,
        base_url=base_url,
        api_key=api_key,
        cwd=cwd,
        sandbox=sandbox,
        trace_root=trace_root,
        include_disabled_skills=False,
    )
    skills = _codex_disabled_host_skills_override(cwd)
    extra = [*_CODEX_STATELESS_OVERRIDES, _codex_mcp_isolation_override(mcp_url)]
    if skills:
        extra.append(skills)
    if base_url:
        extra.extend(
            (
                f"model_providers.{PROVIDER_ID}.stream_max_retries=0",
                f"model_providers.{PROVIDER_ID}.request_max_retries=0",
            )
        )
    existing = tuple(base_cfg.config_overrides or ())
    return replace(base_cfg, config_overrides=(*existing, *extra))


class _NullEventSink:
    """Lightweight no-op event sink avoiding runtime dashboard imports."""

    @property
    def enabled(self) -> bool:
        return False

    def emit(self, event: Any) -> None:
        return None


class _BridgeToolkit(Toolkit):
    """MCP bridge toolkit exposing ``python(code)``."""

    def __init__(self) -> None:
        self._gate_lock = threading.Lock()
        self._gate: _ToolGate | None = None
        super().__init__(dashboard_events=_NullEventSink(), state=None, memory=None)
        self.add_tool(
            replace(
                self.python,
                description=PYTHON_TOOL_DESCRIPTION,
                _input_schema=dict(PYTHON_TOOL_SCHEMA),
            )
        )

    def bind_gate(self, gate: _ToolGate | None) -> None:
        """Bind or clear the active per-turn ``_ToolGate``."""
        with self._gate_lock:
            self._gate = gate

    def bind_state(self, state: Any | None) -> None:
        """Bind or clear the active ``EnvState`` for MCP capture."""
        with self._gate_lock:
            self._state = state

    def _register_common_tools(self) -> None:
        return None

    def list_tools(self) -> tuple[Any, ...]:
        """Return the ``python`` tool exposed by this bridge."""
        return (self._tools[PYTHON_TOOL_NAME],)

    @tool(readonly=True)
    def python(self, code: str) -> ToolResult:
        """Submit one Python cell for host validation and queued execution."""
        return self.execute_tool(PYTHON_TOOL_NAME, {"code": code})

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Route an incoming MCP tool call through the bound ``_ToolGate``."""
        with self._gate_lock:
            gate = self._gate
        if gate is None:
            return ToolResult(
                data={
                    "accepted": False,
                    "error": "submission closed; no active turn",
                    "motion_attempted": False,
                }
            )

        call = ToolCallPart(
            call_id=f"mcp_{uuid.uuid4().hex}",
            name=name,
            arguments=dict(input_dict or {}),
        )
        cap_handle = current_tool_call.get()
        result_part, _ = gate.handle(call)
        content = result_part.content
        accepted = (
            name == PYTHON_TOOL_NAME
            and isinstance(content, dict)
            and content.get("accepted") is True
        )
        if accepted:
            if cap_handle is not None:
                cap_handle.defer()
            gate.accepted_tool_capture = cap_handle
        elif cap_handle is not None and not cap_handle.finished:
            raw_err = (
                content.get("error")
                if isinstance(content, dict) and result_part.is_error
                else None
            )
            cap_handle.finish(
                "failed" if result_part.is_error else "completed",
                str(raw_err) if raw_err is not None else "",
            )
        return ToolResult(data=content)


class _McpBridge:
    """Lifecycle manager for the local ``HttpMcpServer`` backing Codex turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._toolkit = _BridgeToolkit()
        self._server: Any = None
        self._start_cancelled = False
        self._start_done: threading.Event | None = None
        self._next_start_id = 0
        self._pending_starts: set[int] = set()
        self._cancelled_starts: set[int] = set()

    @property
    def url(self) -> str | None:
        """Return the bound MCP server URL, if started."""
        server = self._server
        return server.url if server is not None else None

    @property
    def is_running(self) -> bool:
        """Return True when an ``HttpMcpServer`` instance is active."""
        return self._server is not None

    def bind_gate(self, gate: _ToolGate | None) -> None:
        """Bind or clear the active ``_ToolGate`` for incoming MCP calls."""
        self._toolkit.bind_gate(gate)

    def bind_state(self, state: Any | None) -> None:
        """Bind or clear the active ``EnvState`` for MCP capture."""
        self._toolkit.bind_state(state)

    def prepare_start(self) -> int:
        """Reserve a start token before dispatching ``start()`` to a thread."""
        with self._lock:
            self._next_start_id += 1
            start_id = self._next_start_id
            self._pending_starts.add(start_id)
            return start_id

    def cancel_start(self, start_id: int | None = None) -> None:
        """Cancel a pending or in-flight ``start()`` invocation."""
        with self._lock:
            if start_id is not None:
                self._pending_starts.discard(start_id)
                self._cancelled_starts.add(start_id)
            if self._server is not None and self._start_done is not None:
                self._start_cancelled = True

    def start(self, start_id: int | None = None) -> None:
        """Start an ``HttpMcpServer`` if none is active, honoring cancellation."""
        from rpent.planner.utils.http_mcp_server import HttpMcpServer

        with self._lock:
            if start_id is not None:
                self._pending_starts.discard(start_id)
                if start_id in self._cancelled_starts:
                    self._cancelled_starts.discard(start_id)
                    return
            if self._server is not None:
                return
            server = HttpMcpServer(self._toolkit)
            self._server = server
            self._start_cancelled = False
            start_done = threading.Event()
            self._start_done = start_done

        start_failed = False
        try:
            server.start()
        except BaseException:
            start_failed = True
            raise
        finally:
            with self._lock:
                start_cancelled = self._start_cancelled
                should_stop = (start_failed or start_cancelled) and (
                    self._server is server
                )
            stopped = False
            if should_stop:
                try:
                    stopped = server.stop()
                except Exception as exc:
                    logger.warning(
                        "Codex MCP server stop() after %s failed: %s",
                        "start error" if start_failed else "cancelled start",
                        exc,
                    )
                else:
                    if not stopped:
                        logger.warning(
                            "Codex MCP server stop() after %s did not complete",
                            "start error" if start_failed else "cancelled start",
                        )
            with self._lock:
                if stopped and self._server is server:
                    self._server = None
                if self._start_done is start_done:
                    self._start_done = None
                start_done.set()

    def stop(self, *, wait_s: float) -> None:
        """Wait up to ``wait_s`` for any in-flight startup and stop the server."""
        deadline = time.monotonic() + wait_s
        with self._lock:
            if self._pending_starts:
                self._cancelled_starts.update(self._pending_starts)
                self._pending_starts.clear()
            server = self._server
            if server is None:
                return
            self._start_cancelled = True
            start_done = self._start_done

        if start_done is not None and not start_done.wait(timeout=wait_s):
            raise TimeoutError(
                f"Codex MCP server start() still running after {wait_s:.1f}s"
            )

        with self._lock:
            still_ours = self._server is server
        if not still_ours:
            return
        if not server.stop(timeout_s=max(0.0, deadline - time.monotonic())):
            raise TimeoutError("Codex MCP server thread did not exit")
        with self._lock:
            if self._server is server:
                self._server = None


class _TurnCancelledError(Exception):
    """Internal signal raised when cancel_event interrupts an async wait."""


class _ResetCleanupError(RuntimeError):
    """Non-retryable host error raised when runtime reset teardown fails."""


@dataclass
class _CodexTurnState:
    """Mutable per-turn telemetry and stream outcome collected from Codex events."""

    usage: tuple[int, int, int, int] = (0, 0, 0, 0)
    seen_usage: set[tuple[int, int, int, int]] = field(default_factory=set)
    agent_texts: list[str] = field(default_factory=list)
    stream_error: str | None = None
    stream_error_payload: Any = None
    turn_failed_msg: str | None = None
    turn_failed_payload: Any = None
    last_retry_error: str | None = None
    retry_count: int = 0
    terminal_status: str | None = None
    thread_id: str | None = None
    interrupt_sent: bool = False
    interrupted_after_accept: bool = False
    accepted_confirmed: bool = False
    capacity_fast_aborted: bool = False
    turn_finished: bool = False
    timed_out: bool = False
    cleanup_incomplete: bool = False

    def _update_usage(self, usage: Any) -> None:
        if usage is None:
            return
        key = _extract_usage_tuple(usage)
        if any(key) and key not in self.seen_usage:
            self.seen_usage.add(key)
            self.usage = key

    def _apply_turn_completed(self, payload: Any, *, capture_error: bool) -> None:
        self.turn_finished = True
        turn_obj = get_field(payload, "turn")
        self.terminal_status = status_field(turn_obj)
        self._update_usage(
            get_field(turn_obj, "token_usage") or get_field(turn_obj, "usage")
        )
        if capture_error and self.terminal_status == "failed":
            err_obj = get_field(turn_obj, "error")
            self.turn_failed_payload = err_obj
            msg = str(get_field(err_obj, "message", err_obj or "Codex turn failed"))
            details = get_field(err_obj, "additional_details")
            self.turn_failed_msg = (
                f"{msg}: {details}" if details and str(details) not in msg else msg
            )

    def _build_result(
        self,
        elapsed_s: float,
        *,
        code: str | None = None,
        include_assistant_text: bool = False,
        **kwargs: Any,
    ) -> BackendTurnResult:
        metadata: dict[str, Any] = {
            "thread_id": self.thread_id,
            "terminal_status": self.terminal_status,
            "retries": self.retry_count,
            "usage_observed": bool(self.seen_usage),
            **({"cleanup_incomplete": True} if self.cleanup_incomplete else {}),
        }
        inp, cached, out, reasoning = self.usage
        text = (
            "\n".join(self.agent_texts)
            if include_assistant_text and self.agent_texts
            else None
        )
        return BackendTurnResult(
            code=code,
            input_tokens=inp,
            cached_input_tokens=cached,
            output_tokens=out,
            reasoning_output_tokens=reasoning,
            requests=len(self.seen_usage),
            assistant_text=text,
            elapsed_s=elapsed_s,
            metadata=metadata,
            **kwargs,
        )


def _classify_turn_failure(
    state: _CodexTurnState, turn_error: str
) -> tuple[bool, bool]:
    """Classify a terminal stream/turn error into ``(retryable, is_capacity)``."""
    payload = (
        state.turn_failed_payload
        if state.turn_failed_payload is not None
        else state.stream_error_payload
    )
    raw_code = get_field(payload, "code") if payload is not None else None
    kind, capacity = classify_error(
        payload if payload is not None else turn_error,
        code=str(raw_code) if raw_code is not None else None,
    )
    if kind == "non_retryable":
        return False, False
    retryable = capacity or kind == "transient" or state.retry_count > 0
    return retryable, capacity


def handle_completed_item(
    item: Any, state: _CodexTurnState, tools: _ToolGate
) -> str | None:
    """Record a completed Codex stream item and signal ``interrupt`` if accepted."""
    item = unwrap(item)
    item_type = str(get_field(item, "type", ""))
    if item_type == "agentMessage":
        if text := str(get_field(item, "text", "")).strip():
            state.agent_texts.append(text)
    elif (
        item_type == "mcpToolCall"
        and not state.accepted_confirmed
        and str(get_field(item, "server", "")) == "rpent"
        and status_field(item) == "completed"
        and not get_field(item, "error")
        and (
            (
                str(get_field(item, "tool", "")) == PYTHON_TOOL_NAME
                and tools.accepted_cell is not None
                and tools.accepted_code is not None
                and json_object(jsonable(get_field(item, "arguments")))
                == {"code": tools.accepted_code}
            )
            or (
                tools.accepted_cell is None
                and tools.end_turn_requested
                and (
                    tools.accepted_call_id is None
                    or str(get_field(item, "id", "")) == tools.accepted_call_id
                )
            )
        )
    ):
        state.accepted_confirmed = True
        if item_id := str(get_field(item, "id", "")) or None:
            tools.accepted_call_id = item_id
        return "interrupt"
    return None


def handle_stream_error(payload: Any, state: _CodexTurnState, tools: _ToolGate) -> bool:
    """Update ``state`` for a stream error; return True on capacity fast-abort."""
    summary = json.dumps(jsonable(payload), ensure_ascii=False, default=str)[:500]
    if not bool(get_field(payload, "will_retry", False)):
        state.stream_error, state.stream_error_payload = summary, payload
        logger.warning("Codex turn stream error: %s", summary)
        return False
    state.retry_count += 1
    state.last_retry_error = summary
    logger.warning("Codex turn retrying (%d): %s", state.retry_count, summary)
    if (
        not state.accepted_confirmed
        and tools.accepted_cell is None
        and classify_error(payload)[1]
    ):
        tools.close()
        if tools.accepted_cell is None:
            state.capacity_fast_aborted = True
        logger.warning("Codex turn aborting immediately on capacity retry")
        return True
    return False


def dispatch_stream_event(
    event: Any, state: _CodexTurnState, tools: _ToolGate
) -> str | None:
    """Process one Codex stream event; return action (``break``/``interrupt``/``abort_capacity``)."""
    method = str(get_field(event, "method", ""))
    payload = get_field(event, "payload")
    if method == "thread/tokenUsage/updated":
        state._update_usage(
            get_field(payload, "token_usage") or get_field(payload, "tokenUsage")
        )
    elif method == "item/completed":
        return handle_completed_item(get_field(payload, "item"), state, tools)
    elif method in {"error", "fatal"}:
        if handle_stream_error(payload, state, tools):
            return "abort_capacity"
    elif method == "turn/completed":
        state._apply_turn_completed(payload, capture_error=True)
        return "break"
    return None


def apply_drain_event(event: Any, state: _CodexTurnState) -> None:
    """Update usage or completion status while draining a cancelled stream."""
    method = str(get_field(event, "method", ""))
    payload = get_field(event, "payload")
    if method == "thread/tokenUsage/updated":
        state._update_usage(
            get_field(payload, "token_usage") or get_field(payload, "tokenUsage")
        )
    elif method == "turn/completed":
        state._apply_turn_completed(payload, capture_error=False)


def build_exception_result(
    state: _CodexTurnState,
    exc: BaseException,
    *,
    elapsed_s: float,
    timeout_s: float,
) -> tuple[BackendTurnResult, bool]:
    """Build a classified error/cancelled ``BackendTurnResult`` and ``needs_reset``."""
    if isinstance(exc, (_TurnCancelledError, asyncio.CancelledError)):
        return (
            state._build_result(elapsed_s, status="cancelled", error="cancelled"),
            True,
        )
    if isinstance(exc, _ResetCleanupError):
        return (
            state._build_result(
                elapsed_s, status="error", error=str(exc), retryable=False
            ),
            False,
        )
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error=f"TimeoutError: Codex turn timed out after {timeout_s:g}s",
                retryable=True,
            ),
            True,
        )
    if is_context_window_error(exc):
        return (
            state._build_result(
                elapsed_s,
                status="token_window_exceeded",
                error=f"{type(exc).__name__}: {exc}",
            ),
            True,
        )
    kind, cap = classify_error(exc)
    return (
        state._build_result(
            elapsed_s,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            retryable=(kind == "transient" or cap),
            is_capacity=cap,
        ),
        True,
    )


def resolve_turn_result(
    state: _CodexTurnState,
    tools: _ToolGate,
    *,
    elapsed_s: float,
    timeout_s: float,
    cancelled: bool,
) -> tuple[BackendTurnResult, bool]:
    """Resolve the terminal ``BackendTurnResult`` and ``needs_reset`` flag."""
    accepted, code = tools.accepted_cell, tools.accepted_code

    if state.capacity_fast_aborted:
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error=state.last_retry_error or "Codex capacity limit",
                retryable=True,
                is_capacity=True,
            ),
            False,
        )

    if cancelled:
        return (
            state._build_result(elapsed_s, status="cancelled", error="cancelled"),
            False,
        )

    if accepted is not None and code is not None:
        return (
            state._build_result(
                elapsed_s,
                code=code,
                status="completed",
                include_assistant_text=True,
            ),
            False,
        )

    if state.timed_out:
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error=f"TimeoutError: Codex turn timed out after {timeout_s:g}s",
                retryable=True,
            ),
            False,
        )

    turn_error = state.turn_failed_msg or state.stream_error
    if turn_error is not None:
        payload = (
            state.turn_failed_payload
            if state.turn_failed_payload is not None
            else state.stream_error_payload
        )
        raw_code = get_field(payload, "code") if payload is not None else None
        if is_context_window_error(
            payload if payload is not None else turn_error,
            code=str(raw_code) if raw_code is not None else None,
        ):
            return (
                state._build_result(
                    elapsed_s,
                    status="token_window_exceeded",
                    error=turn_error,
                ),
                not state.turn_finished,
            )
        retryable, is_cap = _classify_turn_failure(state, turn_error)
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error=turn_error,
                retryable=retryable,
                is_capacity=is_cap,
            ),
            not state.turn_finished,
        )

    if not state.turn_finished:
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error="Codex turn stream ended before turn/completed",
                retryable=True,
            ),
            True,
        )

    if state.terminal_status not in {None, "", "completed", "interrupted"}:
        return (
            state._build_result(
                elapsed_s,
                status="error",
                error=f"Codex turn ended with unexpected status: {state.terminal_status}",
                retryable=False,
            ),
            False,
        )

    if tools.end_turn_requested:
        return (
            state._build_result(
                elapsed_s, status="completed", include_assistant_text=True
            ),
            False,
        )

    return (
        state._build_result(elapsed_s, status="no_code", include_assistant_text=True),
        False,
    )
