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
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner._codex_shared import (
    PROVIDER_ID,
    _extract_usage_tuple,
    build_codex_config,
)
from rpent.planner.base import strip_mcp_prefix
from rpent.planner.context.types import PYTHON_TOOL_NAME, ThinkingPart, ToolCallPart
from rpent.planner.stateless._types import BackendTurnResult
from rpent.planner.stateless.gate import PYTHON_TOOL_DESCRIPTION, PYTHON_TOOL_SCHEMA
from rpent.planner.stateless.retry import (
    classify_error,
    is_context_window_error,
    is_non_retryable_error,
)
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
    from rpent.planner.stateless.gate import _ToolGate

logger = get_logger("stateless.codex_runtime")

_MAX_CODEX_SUBMISSION_RETRIES = 3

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
    # Codex requires its local host for MCP tools; shell/browser/file tools stay off.
    "features.code_mode_host=true",
    "memories.use_memories=false",
    "memories.generate_memories=false",
    'developer_instructions=""',
    "tools.view_image=false",
    'web_search="disabled"',
)


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")).expanduser()


def _validate_mcp_servers_table(
    servers: Any, *, path: Path, section: str, hint: str
) -> None:
    if servers is None:
        return
    if not isinstance(servers, dict):
        raise RuntimeError(f"Unexpected {section} entry in {path}; {hint}")
    if "rpent" in servers:
        raise RuntimeError(
            f"Codex stateless mode refuses to start: {path} declares "
            f"[{section}.rpent]; {hint}"
        )
    active = sorted(
        str(k)
        for k, v in servers.items()
        if not (isinstance(v, dict) and v.get("enabled") is False)
    )
    if active:
        raise RuntimeError(
            f"Codex stateless mode refuses to start: {path} configures extra "
            f"{section} ({', '.join(active)}); {hint}"
        )


_SYSTEM_CODEX_CONFIG_PATHS: tuple[Path, ...] = (
    Path("/etc/codex/config.toml"),
    Path("/etc/codex/managed_config.toml"),
)


def _reject_host_mcp_servers(cwd: str) -> None:
    """Reject host or project Codex configs that declare active ``mcp_servers``."""
    cwd_path = Path(cwd).resolve()
    candidates = (
        _codex_home() / "config.toml",
        *(p / ".codex/config.toml" for p in (cwd_path, *cwd_path.parents)),
        *_SYSTEM_CODEX_CONFIG_PATHS,
    )
    hint = "remove conflicting entries or use a separate CODEX_HOME."
    for path in dict.fromkeys(candidates):
        try:
            if not path.is_file():
                continue
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise RuntimeError(
                f"Cannot verify Codex MCP isolation in {path}: {exc}; {hint}"
            ) from exc
        _validate_mcp_servers_table(
            data.get("mcp_servers"), path=path, section="mcp_servers", hint=hint
        )
        profiles = data.get("profiles")
        if isinstance(profiles, dict):
            for profile_name, profile_cfg in profiles.items():
                if isinstance(profile_cfg, dict):
                    _validate_mcp_servers_table(
                        profile_cfg.get("mcp_servers"),
                        path=path,
                        section=f"profiles.{profile_name}.mcp_servers",
                        hint=hint,
                    )


def _codex_mcp_isolation_override(
    mcp_url: str, *, submission_tool: str = PYTHON_TOOL_NAME
) -> str:
    """Register RPent's ``rpent`` MCP server override."""
    return (
        f"mcp_servers={{rpent={{url={json.dumps(mcp_url)},"
        f"enabled_tools=[{json.dumps(submission_tool)}],"
        f'required=true,default_tools_approval_mode="approve",'
        f'tools={{{submission_tool}={{approval_mode="approve",output_token_limit=30000}}}}}}}}'
    )


def build_stateless_codex_config(
    *,
    mcp_url: str,
    base_url: str | None,
    api_key: str | None,
    cwd: str,
    sandbox: str = "read-only",
    trace_root: Path | None = None,
    validate_host_mcp: bool = True,
) -> Any:
    """Build an isolated ``openai_codex.CodexConfig`` for stateless turns."""
    if validate_host_mcp:
        _reject_host_mcp_servers(cwd)
    base_cfg = build_codex_config(
        mcp_url=None,
        base_url=base_url,
        api_key=api_key,
        cwd=cwd,
        sandbox=sandbox,
        trace_root=trace_root,
    )
    extra = [*_CODEX_STATELESS_OVERRIDES, _codex_mcp_isolation_override(mcp_url)]
    if base_url:
        extra.extend(
            (
                f"model_providers.{PROVIDER_ID}.stream_max_retries=0",
                f"model_providers.{PROVIDER_ID}.request_max_retries=0",
            )
        )
    existing = tuple(base_cfg.config_overrides or ())
    return replace(base_cfg, config_overrides=(*existing, *extra))


class _BridgeToolkit(Toolkit):
    """MCP bridge toolkit exposing ``python(code)``."""

    def __init__(self) -> None:
        self._gate_lock = threading.Lock()
        self._gate: _ToolGate | None = None
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=None,
            memory=None,
            include_common_tools=False,
        )
        self.add_tool(
            self.python.wrap(
                input_schema=PYTHON_TOOL_SCHEMA, description=PYTHON_TOOL_DESCRIPTION
            )
        )

    def bind_gate(self, gate: _ToolGate | None) -> None:
        with self._gate_lock:
            self._gate = gate

    def bind_state(self, state: Any | None) -> None:
        with self._gate_lock:
            self._state = state

    def list_tools(self) -> tuple[Any, ...]:
        return (self._tools[PYTHON_TOOL_NAME],)

    @tool(readonly=True)
    def python(self, code: str) -> ToolResult:
        """Submit one Python cell for host validation and queued execution."""
        return self.execute_tool(PYTHON_TOOL_NAME, {"code": code})

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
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
            gate.attach_accepted_capture(
                cap_handle,
                expected_turn=int(content["planner_turn"])
                if isinstance(content.get("planner_turn"), int)
                else None,
            )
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
    """Lifecycle wrapper for the local ``HttpMcpServer`` backing Codex turns."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._toolkit = _BridgeToolkit()
        self._server: Any = None
        self._starting: Any = None
        self._stop_requested = False

    @property
    def url(self) -> str | None:
        with self._cond:
            server = self._server
        return server.url if server is not None else None

    @property
    def is_running(self) -> bool:
        with self._cond:
            return self._server is not None or self._starting is not None

    def bind_gate(self, gate: _ToolGate | None) -> None:
        self._toolkit.bind_gate(gate)

    def bind_state(self, state: Any | None) -> None:
        self._toolkit.bind_state(state)

    def start(self) -> None:
        from rpent.planner.utils.http_mcp_server import HttpMcpServer

        with self._cond:
            if self._server is not None:
                return
            if self._starting is not None:
                raise RuntimeError("Codex MCP server startup already in progress")
            self._stop_requested = False
            server = HttpMcpServer(self._toolkit)
            self._starting = server
        try:
            server.start()
        except BaseException:
            server.stop()
            with self._cond:
                if self._starting is server:
                    self._starting = None
                    self._cond.notify_all()
            raise
        with self._cond:
            if self._starting is server:
                self._starting = None
            stop_now = self._stop_requested
            self._server = server
            self._cond.notify_all()
        if stop_now:
            raise RuntimeError("Codex MCP server stopped during startup")

    def stop(self, *, wait_s: float = 5.0) -> None:
        with self._cond:
            self._stop_requested = True
            if self._starting is not None:
                if not self._cond.wait_for(
                    lambda: self._starting is None, timeout=wait_s
                ):
                    raise TimeoutError("Codex MCP server startup did not settle")
            server = self._server
            self._server = None
        if server is None:
            return
        if not server.stop(timeout_s=wait_s):
            with self._cond:
                self._server = server
            raise TimeoutError("Codex MCP server thread did not exit")


@dataclass
class _ReasoningEntry:
    """Internal per-item reasoning buffer preserving summary/raw_content separation."""

    id: str | None
    summary: tuple[str, ...]
    raw_content: tuple[str, ...]
    signature: str | None
    provider_name: str | None = "codex"


def _merge_reasoning_field(
    prev: tuple[str, ...], new: tuple[str, ...]
) -> tuple[str, ...]:
    """Merge same-ID reasoning text tuples without dropping distinct text."""
    if not prev:
        return new
    if not new:
        return prev
    if prev == new:
        return prev
    if len(new) > len(prev) and new[: len(prev)] == prev:
        return new
    if len(prev) > len(new) and prev[: len(new)] == new:
        return prev
    prev_joined = "\n".join(prev)
    new_joined = "\n".join(new)
    if len(new_joined) > len(prev_joined) and new_joined.startswith(prev_joined):
        return new
    if len(prev_joined) > len(new_joined) and prev_joined.startswith(new_joined):
        return prev
    return (*prev, *new)


def _entry_to_thinking_part(entry: _ReasoningEntry) -> ThinkingPart:
    """Convert an internal ``_ReasoningEntry`` into a neutral ``ThinkingPart``."""
    text = "\n".join((*entry.summary, *entry.raw_content))
    provider_details: dict[str, list[str]] | None
    if entry.raw_content:
        provider_details = {
            "summary": list(entry.summary),
            "raw_content": list(entry.raw_content),
        }
    elif len(entry.summary) > 1:
        provider_details = {"summary": list(entry.summary)}
    else:
        provider_details = None
    return ThinkingPart(
        text=text,
        signature=entry.signature,
        id=entry.id,
        provider_name=entry.provider_name,
        provider_details=provider_details,
    )


@dataclass
class _CodexTurnState:
    """Mutable per-turn telemetry and stream outcome collected from Codex events."""

    usage: tuple[int, int, int, int] = (0, 0, 0, 0)
    seen_usage: set[tuple[int, int, int, int]] = field(default_factory=set)
    agent_texts: list[str] = field(default_factory=list)
    thinking_parts: list[ThinkingPart] = field(default_factory=list)
    _thinking_entries: list[_ReasoningEntry] = field(default_factory=list)
    _thinking_index_by_id: dict[str, int] = field(default_factory=dict)
    stream_error: str | None = None
    stream_error_payload: Any = None
    turn_failed_msg: str | None = None
    turn_failed_payload: Any = None
    retry_count: int = 0
    terminal_status: str | None = None
    thread_id: str | None = None
    interrupt_sent: bool = False
    accepted_confirmed: bool = False
    turn_finished: bool = False
    cleanup_incomplete: bool = False

    def _sync_thinking_parts(self) -> None:
        self.thinking_parts[:] = [
            _entry_to_thinking_part(entry) for entry in self._thinking_entries
        ]

    def clear_thinking(self) -> None:
        """Clear accumulated reasoning entries and synchronized ``thinking_parts``."""
        self._thinking_entries.clear()
        self._thinking_index_by_id.clear()
        self.thinking_parts.clear()

    def record_thinking(
        self,
        *,
        text: str = "",
        summary: tuple[str, ...] = (),
        raw_content: tuple[str, ...] = (),
        signature: str | None = None,
        item_id: str | None = None,
        provider_name: str = "codex",
    ) -> None:
        """Record or merge a reasoning item by ID without cross-block heuristics."""
        if not summary and not raw_content and text:
            summary = (text,)
        if not (summary or raw_content or signature):
            return
        norm_id = str(item_id) if item_id else None
        if norm_id is not None and norm_id in self._thinking_index_by_id:
            match_idx = self._thinking_index_by_id[norm_id]
            prev = self._thinking_entries[match_idx]
            if prev.signature and signature and prev.signature != signature:
                # Conflicting signatures for the same ID: do not overwrite.
                self._thinking_entries.append(
                    _ReasoningEntry(
                        id=norm_id,
                        summary=summary,
                        raw_content=raw_content,
                        signature=signature,
                        provider_name=provider_name,
                    )
                )
                self._sync_thinking_parts()
                return
            self._thinking_entries[match_idx] = _ReasoningEntry(
                id=prev.id,
                summary=_merge_reasoning_field(prev.summary, summary),
                raw_content=_merge_reasoning_field(prev.raw_content, raw_content),
                signature=prev.signature or signature,
                provider_name=prev.provider_name or provider_name,
            )
            self._sync_thinking_parts()
            return
        if norm_id is None and self._thinking_entries:
            prev = self._thinking_entries[-1]
            if (
                prev.id is None
                and prev.summary == summary
                and prev.raw_content == raw_content
                and prev.signature == signature
                and prev.provider_name == provider_name
            ):
                return
        entry = _ReasoningEntry(
            id=norm_id,
            summary=summary,
            raw_content=raw_content,
            signature=signature,
            provider_name=provider_name,
        )
        if norm_id is not None:
            self._thinking_index_by_id[norm_id] = len(self._thinking_entries)
        self._thinking_entries.append(entry)
        self._sync_thinking_parts()

    def update_usage(self, usage: Any) -> None:
        if usage is None:
            return
        key = _extract_usage_tuple(usage)
        if any(key) and key not in self.seen_usage:
            self.seen_usage.add(key)
            self.usage = key

    def apply_turn_completed(self, payload: Any, *, capture_error: bool = True) -> None:
        self.turn_finished = True
        turn_obj = get_field(payload, "turn")
        self.terminal_status = status_field(turn_obj)
        self.update_usage(
            get_field(turn_obj, "token_usage") or get_field(turn_obj, "usage")
        )
        if capture_error and self.terminal_status == "failed":
            err_obj = get_field(turn_obj, "error")
            if err_obj is not None:
                self.turn_failed_payload = err_obj
                msg = str(get_field(err_obj, "message", err_obj))
                details = get_field(err_obj, "additional_details")
                self.turn_failed_msg = (
                    f"{msg}: {details}" if details and str(details) not in msg else msg
                )

    def build_result(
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
            thinking_parts=tuple(self.thinking_parts),
            elapsed_s=elapsed_s,
            metadata=metadata,
            **kwargs,
        )


def _extract_reasoning_field(item: Any, field_name: str) -> tuple[str, ...]:
    raw = unwrap(get_field(item, field_name))
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    if isinstance(raw, (list, tuple)):
        chunks: list[str] = []
        for entry in raw:
            entry = unwrap(entry)
            if isinstance(entry, str):
                text = entry.strip()
            else:
                raw_text = get_field(entry, "text")
                text = raw_text.strip() if isinstance(raw_text, str) else ""
            if text:
                chunks.append(text)
        return tuple(chunks)
    return ()


def _extract_reasoning_blocks(
    item: Any,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract ``(summary, raw_content)`` blocks without value-based deduplication."""
    return (
        _extract_reasoning_field(item, "summary"),
        _extract_reasoning_field(item, "content"),
    )


def _extract_reasoning_text(item: Any) -> str:
    """Extract non-empty reasoning text from ``summary`` and ``content`` fields."""
    summary, raw_content = _extract_reasoning_blocks(item)
    return "\n".join((*summary, *raw_content))


def _record_reasoning_item(state: _CodexTurnState, item: Any) -> None:
    item_id = get_field(item, "id")
    encrypted = get_field(item, "encrypted_content")
    sig = str(encrypted) if isinstance(encrypted, str) and encrypted else None
    summary, raw_content = _extract_reasoning_blocks(item)
    state.record_thinking(
        summary=summary,
        raw_content=raw_content,
        signature=sig,
        item_id=str(item_id) if item_id else None,
        provider_name="codex",
    )


def dispatch_stream_event(
    event: Any, state: _CodexTurnState, tools: _ToolGate
) -> str | None:
    """Process one Codex stream event; return ``'break'`` or ``'interrupt'``."""
    method = str(get_field(event, "method", ""))
    payload = get_field(event, "payload")
    if method == "thread/tokenUsage/updated":
        state.update_usage(
            get_field(payload, "token_usage") or get_field(payload, "tokenUsage")
        )
    elif method == "item/completed":
        item = unwrap(get_field(payload, "item"))
        item_type = str(get_field(item, "type", ""))
        if item_type == "agentMessage":
            if text := str(get_field(item, "text", "")).strip():
                state.agent_texts.append(text)
        elif item_type == "reasoning":
            _record_reasoning_item(state, item)
        elif (
            item_type == "mcpToolCall"
            and not state.accepted_confirmed
            and str(get_field(item, "server", "")) == "rpent"
            and strip_mcp_prefix(str(get_field(item, "tool", ""))) == PYTHON_TOOL_NAME
        ):
            if (
                status_field(item) == "completed"
                and not get_field(item, "error")
                and tools.accepted_cell is not None
                and tools.accepted_code is not None
                and json_object(jsonable(get_field(item, "arguments")))
                == {"code": tools.accepted_code}
            ):
                state.accepted_confirmed = True
                return "interrupt"
            if tools.accepted_cell is None:
                state.clear_thinking()
                if tools.rejected_submissions >= _MAX_CODEX_SUBMISSION_RETRIES:
                    return "interrupt"
    elif method == "rawResponseItem/completed":
        item = unwrap(get_field(payload, "item"))
        if str(get_field(item, "type", "")) == "reasoning":
            _record_reasoning_item(state, item)
    elif method in {"error", "fatal"}:
        summary = json.dumps(jsonable(payload), ensure_ascii=False, default=str)[:500]
        if bool(get_field(payload, "will_retry", False)):
            state.retry_count += 1
            logger.warning("Codex turn retrying (%d): %s", state.retry_count, summary)
        else:
            state.stream_error, state.stream_error_payload = summary, payload
            logger.warning("Codex turn stream error: %s", summary)
    elif method == "turn/completed":
        state.apply_turn_completed(payload, capture_error=True)
        return "break"
    return None


def build_exception_result(
    state: _CodexTurnState,
    exc: BaseException,
    *,
    elapsed_s: float,
    timeout_s: float,
    is_turn_timeout: bool = False,
) -> tuple[BackendTurnResult, bool]:
    """Build a classified error/cancelled ``BackendTurnResult`` and ``needs_reset``."""
    if isinstance(exc, asyncio.CancelledError):
        return (
            state.build_result(elapsed_s, status="cancelled", error="cancelled"),
            True,
        )
    if is_turn_timeout and isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return (
            state.build_result(
                elapsed_s,
                status="error",
                error=f"TimeoutError: Codex turn timed out after {timeout_s:g}s",
                retryable=True,
            ),
            True,
        )
    if is_context_window_error(exc):
        return (
            state.build_result(
                elapsed_s,
                status="token_window_exceeded",
                error=f"{type(exc).__name__}: {exc}",
            ),
            True,
        )
    retryable = False if state.cleanup_incomplete else classify_error(exc)
    return (
        state.build_result(
            elapsed_s,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            retryable=retryable,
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
    if cancelled:
        return (
            state.build_result(elapsed_s, status="cancelled", error="cancelled"),
            False,
        )
    if tools.accepted_cell is not None and tools.accepted_code is not None:
        return (
            state.build_result(
                elapsed_s,
                code=tools.accepted_code,
                status="completed",
                include_assistant_text=True,
            ),
            not state.turn_finished or state.cleanup_incomplete,
        )
    if tools.finish_result is not None:
        return (
            state.build_result(
                elapsed_s, status="completed", include_assistant_text=True
            ),
            not state.turn_finished or state.cleanup_incomplete,
        )
    if tools.rejected_submissions >= _MAX_CODEX_SUBMISSION_RETRIES:
        return (
            state.build_result(
                elapsed_s,
                status="invalid_submission",
                error=(
                    f"python submission failed validation after "
                    f"{tools.rejected_submissions} attempts"
                ),
                include_assistant_text=True,
            ),
            not state.turn_finished or state.cleanup_incomplete,
        )

    turn_error = state.turn_failed_msg or state.stream_error
    if turn_error is None and state.terminal_status == "failed":
        turn_error = "Codex turn failed"
    if turn_error is not None:
        payload = (
            state.turn_failed_payload
            if state.turn_failed_payload is not None
            else state.stream_error_payload
        )
        err_source = jsonable(payload) if payload is not None else turn_error
        if is_context_window_error(err_source):
            return (
                state.build_result(
                    elapsed_s, status="token_window_exceeded", error=turn_error
                ),
                not state.turn_finished,
            )
        retryable = classify_error(err_source) or (
            state.retry_count > 0 and not is_non_retryable_error(err_source)
        )
        return (
            state.build_result(
                elapsed_s, status="error", error=turn_error, retryable=retryable
            ),
            not state.turn_finished,
        )

    if not state.turn_finished:
        return (
            state.build_result(
                elapsed_s,
                status="error",
                error="Codex turn stream ended before turn/completed",
                retryable=True,
            ),
            True,
        )
    if state.terminal_status not in {None, "", "completed", "interrupted"}:
        return (
            state.build_result(
                elapsed_s,
                status="error",
                error=f"Codex turn ended with unexpected status: {state.terminal_status}",
                retryable=False,
            ),
            False,
        )
    return (
        state.build_result(elapsed_s, status="no_code", include_assistant_text=True),
        False,
    )
