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

"""Ephemeral Codex SDK runtime, config isolation, MCP bridge, and stream dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import tempfile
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

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner._codex_shared import (
    PROVIDER_ID,
    _extract_usage_tuple,
    build_codex_config,
)
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    _wait_for_cleanup,
    strip_mcp_prefix,
)
from rpent.planner.cancel import InternalCancelError, PlannerCancelController
from rpent.planner.codex_lento.gate import (
    DEFAULT_MAX_SUBMISSION_RETRIES,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_SCHEMA,
)
from rpent.planner.codex_lento.history import PYTHON_TOOL_NAME
from rpent.planner.codex_lento.retry import (
    CodexTurnResult,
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
    from rpent.planner.codex_lento.gate import _ToolGate

logger = get_logger("codex_lento.runtime")

DEFAULT_CODEX_LENTO_EFFORT = "high"
DEFAULT_CODEX_TURN_TIMEOUT_S = 300.0
SUBMISSION_TOOL_NAME = f"tools.mcp__rpent__{PYTHON_TOOL_NAME}"
_POST_INTERRUPT_TIMEOUT_S = 15.0
_CLEANUP_TIMEOUT_S = 5.0

# Client-side Codex capabilities disabled in Codex Lento mode so only the
# single-cell MCP submission tool is available to the model.
CODEX_LENTO_DISABLED_FEATURES: tuple[str, ...] = (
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

_CODEX_LENTO_OVERRIDES: tuple[str, ...] = (
    *(f"features.{feature}=false" for feature in CODEX_LENTO_DISABLED_FEATURES),
    "features.skip_host_skill_discovery=true",
    # Codex requires its local host for MCP tools; shell/browser/file tools stay off.
    "features.code_mode_host=true",
    "memories.use_memories=false",
    "memories.generate_memories=false",
    'developer_instructions=""',
    "tools.view_image=false",
    'web_search="disabled"',
)

_SYSTEM_CODEX_CONFIG_PATHS: tuple[Path, ...] = (
    Path("/etc/codex/config.toml"),
    Path("/etc/codex/managed_config.toml"),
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
            f"Codex Lento mode refuses to start: {path} declares "
            f"[{section}.rpent]; {hint}"
        )
    active = sorted(
        str(k)
        for k, v in servers.items()
        if not (isinstance(v, dict) and v.get("enabled") is False)
    )
    if active:
        raise RuntimeError(
            f"Codex Lento mode refuses to start: {path} configures extra "
            f"{section} ({', '.join(active)}); {hint}"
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


def build_codex_lento_config(
    *,
    mcp_url: str,
    base_url: str | None,
    api_key: str | None,
    cwd: str,
    sandbox: str = "read-only",
    trace_root: Path | None = None,
    validate_host_mcp: bool = True,
) -> Any:
    """Build an isolated ``openai_codex.CodexConfig`` for Codex Lento turns."""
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
    extra = [*_CODEX_LENTO_OVERRIDES, _codex_mcp_isolation_override(mcp_url)]
    if base_url:
        extra.extend(
            (
                f"model_providers.{PROVIDER_ID}.stream_max_retries=0",
                f"model_providers.{PROVIDER_ID}.request_max_retries=0",
            )
        )
    existing = tuple(base_cfg.config_overrides or ())
    return replace(base_cfg, config_overrides=(*existing, *extra))


def _to_codex_sdk_input(entries: list[dict[str, Any]], openai_codex: Any) -> list[Any]:
    """Convert rendered turn entries to ``openai_codex`` SDK input objects."""
    sdk_items: list[Any] = []
    for entry in entries:
        entry_type = entry.get("type")
        if entry_type == "image":
            sdk_items.append(openai_codex.ImageInput(entry["url"]))
        elif entry_type in {"local_image", "localImage"}:
            sdk_items.append(openai_codex.LocalImageInput(entry["path"]))
        else:
            sdk_items.append(openai_codex.TextInput(entry["text"]))
    return sdk_items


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

    @tool(readonly=False, lock_group=None, observation_mode="none")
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
        cap_handle = current_tool_call.get()
        content, is_error, _ = gate.submit_call(name, dict(input_dict or {}))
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
                content.get("error") if isinstance(content, dict) and is_error else None
            )
            cap_handle.finish(
                "failed" if is_error else "completed",
                str(raw_err) if raw_err is not None else "",
            )
        return ToolResult(data=content)


class _McpBridge:
    """Lifecycle wrapper for the local ``HttpMcpServer`` backing Codex Lento turns."""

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
class _CodexTurnState:
    """Mutable per-turn telemetry and stream outcome collected from Codex events."""

    usage: tuple[int, int, int, int] = (0, 0, 0, 0)
    seen_usage: set[tuple[int, int, int, int]] = field(default_factory=set)
    agent_texts: list[str] = field(default_factory=list)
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
    ) -> CodexTurnResult:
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
        return CodexTurnResult(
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
            if (
                tools.accepted_cell is None
                and tools.rejected_submissions >= DEFAULT_MAX_SUBMISSION_RETRIES
            ):
                return "interrupt"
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
) -> tuple[CodexTurnResult, bool]:
    """Build a classified error/cancelled ``CodexTurnResult`` and ``needs_reset``."""
    if isinstance(exc, (asyncio.CancelledError, InternalCancelError)):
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
) -> tuple[CodexTurnResult, bool]:
    """Resolve the terminal ``CodexTurnResult`` and ``needs_reset`` flag."""
    del timeout_s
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
    if tools.rejected_submissions >= DEFAULT_MAX_SUBMISSION_RETRIES:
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


class CodexLentoRuntime:
    """Ephemeral Codex SDK thread runtime backing ``CodexLentoPlanner``."""

    submission_tool_name = SUBMISSION_TOOL_NAME

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_CODEX_LENTO_EFFORT,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_CODEX_TURN_TIMEOUT_S,
        sandbox: str = "read-only",
        no_images: bool = False,
        cwd: str | Path | None = None,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if sandbox not in CODEX_SANDBOX_CHOICES:
            raise ValueError(f"unsupported sandbox: {sandbox}")
        if (
            isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")

        self.model = model or os.environ.get("CODEX_MODEL") or None
        self.model_name = self.model or ""
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url or os.environ.get("CODEX_BASE_URL") or None
        self.api_key = api_key or os.environ.get("CODEX_API_KEY") or None
        self.service_tier = os.environ.get("CODEX_SERVICE_TIER") or None
        self.timeout_s = float(timeout_s)
        self.sandbox = sandbox
        self.no_images = no_images
        self._explicit_cwd = str(Path(cwd).resolve()) if cwd is not None else None
        self._turn_lock = threading.Lock()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._mcp = _McpBridge()
        self._codex: Any = None
        self._codex_started = False
        self._needs_reset = False
        self._closed = False
        self._cancel_controller = PlannerCancelController()
        self._capture_state: Any = None
        self._trace_root: Path | None = None
        self._trace_stats: dict[str, Any] | None = None

    def extra_stats(self) -> dict[str, Any]:
        """Return finalized Codex rollout trace stats when captured."""
        return (
            {"codex_trace": self._trace_stats} if self._trace_stats is not None else {}
        )

    def attach_capture(self, state: Any | None, conversation_id: str = "") -> None:
        del conversation_id
        self._trace_stats = None
        self._mcp.bind_state(state)
        if state is None or state.get_task() is None:
            self._capture_state = None
            self._trace_root = None
            return
        self._capture_state = state
        self._trace_root = state.trajectory_dir / "codex" / uuid.uuid4().hex

    def resolve_cwd(self) -> str:
        if self._explicit_cwd is not None:
            return self._explicit_cwd
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="rpent_codex_lento_")
        return self._temp_dir.name

    def cancel(self) -> None:
        """Request cancellation of the active Codex turn from any thread."""
        self._cancel_controller.cancel_internal("cancelled")

    @staticmethod
    async def _safe_interrupt(turn: Any) -> bool:
        try:
            await asyncio.wait_for(turn.interrupt(), timeout=_CLEANUP_TIMEOUT_S)
            return True
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning("Codex turn.interrupt() timed out")
            return False
        except Exception as exc:
            if getattr(exc, "message", None) == "no active turn to interrupt":
                return True
            logger.warning("Codex turn.interrupt() failed: %s", exc)
            return False

    async def _teardown_runtime(self, *, raise_errors: bool = False) -> None:
        first_error: Exception | None = None
        if (codex := self._codex) is not None:
            try:
                await asyncio.wait_for(codex.close(), timeout=_CLEANUP_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Codex close() failed: %s", exc)
                first_error = first_error or exc
            else:
                self._codex = None
        if self._mcp.is_running:
            try:
                await asyncio.to_thread(self._mcp.stop, wait_s=_CLEANUP_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Codex MCP server stop() failed: %s", exc)
                first_error = first_error or exc
        if raise_errors and first_error is not None:
            raise first_error

    async def _ensure_runtime(self) -> Any:
        import openai_codex

        if self._needs_reset:
            self._mcp.bind_gate(None)
            await self._teardown_runtime(raise_errors=True)
            self._needs_reset = False

        cwd = self.resolve_cwd()
        if self._codex is None:
            # Validate host MCP isolation before binding a local HTTP server.
            _reject_host_mcp_servers(cwd)

        started_mcp = False
        if self._mcp.url is None:
            await asyncio.to_thread(self._mcp.start)
            started_mcp = True

        if self._codex is None:
            mcp_url = self._mcp.url
            if mcp_url is None:
                raise RuntimeError("Codex MCP server did not expose a URL")
            try:
                cfg = build_codex_lento_config(
                    mcp_url=mcp_url,
                    base_url=self.base_url,
                    api_key=self.api_key,
                    cwd=cwd,
                    sandbox=self.sandbox,
                    trace_root=self._trace_root,
                    validate_host_mcp=False,
                )
                self._codex = openai_codex.AsyncCodex(cfg)
                self._codex_started = True
            except BaseException:
                if started_mcp and self._mcp.is_running:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            self._mcp.stop, wait_s=_CLEANUP_TIMEOUT_S
                        )
                raise
        return self._codex

    async def aclose(self) -> None:
        with self._turn_lock:
            self._closed = True
        active_loop, active_task = self._cancel_controller.active_child_task()
        self.cancel()
        if (
            active_task is not None
            and active_loop is asyncio.get_running_loop()
            and not active_task.done()
        ):
            with contextlib.suppress(BaseException):
                await _wait_for_cleanup(active_task)
        first_error: Exception | None = None
        try:
            if self._codex is not None or self._mcp.is_running:
                await self._teardown_runtime(raise_errors=True)
        except Exception as exc:
            first_error = exc
        finally:
            capture_state, self._capture_state = self._capture_state, None
            trace_root, self._trace_root = self._trace_root, None
            codex_started, self._codex_started = self._codex_started, False
            if codex_started and capture_state is not None and trace_root is not None:
                try:
                    import openai_codex

                    from rpent.session.codex_capture import finalize_codex_capture

                    skip_reason = (
                        f"codex close failed: {type(first_error).__name__}: {first_error}"
                        if first_error is not None
                        else None
                    )
                    capture_stats = finalize_codex_capture(
                        capture_state,
                        trace_root,
                        skip_reason=skip_reason,
                        backend="codex_lento",
                    )
                    self._trace_stats = {
                        "sdk_version": getattr(openai_codex, "__version__", "unknown"),
                        **capture_stats,
                    }
                except Exception as exc:
                    logger.warning("Codex trace capture finalization failed: %s", exc)
            temp_dir, self._temp_dir = self._temp_dir, None
            if temp_dir is not None:
                with contextlib.suppress(Exception):
                    temp_dir.cleanup()
        if first_error is not None:
            raise first_error

    async def _stream_turn(
        self, active_turn: Any, state: _CodexTurnState, tools: _ToolGate
    ) -> None:
        stream_iter = aiter(active_turn.stream())
        post_interrupt_deadline: float | None = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                if post_interrupt_deadline is not None:
                    rem = post_interrupt_deadline - loop.time()
                    if rem <= 0:
                        self._needs_reset = True
                        state.cleanup_incomplete = True
                        break
                    try:
                        event = await asyncio.wait_for(anext(stream_iter), timeout=rem)
                    except StopAsyncIteration:
                        break
                    except (asyncio.TimeoutError, TimeoutError):
                        self._needs_reset = True
                        state.cleanup_incomplete = True
                        break
                else:
                    try:
                        event = await anext(stream_iter)
                    except StopAsyncIteration:
                        break

                action = dispatch_stream_event(event, state, tools)
                if action == "break":
                    break
                if action == "interrupt" and not state.interrupt_sent:
                    state.interrupt_sent = True
                    if not await self._safe_interrupt(active_turn):
                        state.cleanup_incomplete = True
                    post_interrupt_deadline = loop.time() + _POST_INTERRUPT_TIMEOUT_S
        except asyncio.CancelledError:
            if not state.interrupt_sent:
                state.interrupt_sent = True
                with contextlib.suppress(BaseException):
                    await asyncio.shield(self._safe_interrupt(active_turn))
            self._needs_reset = True
            raise
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(aclose(), timeout=0.5)

    async def _run_turn_inner(
        self,
        *,
        base_instructions: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        state: _CodexTurnState,
    ) -> Exception | None:
        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        from rpent.planner._codex_shared import _resolve_sandbox

        try:
            try:
                codex = await self._ensure_runtime()
            except Exception as exc:
                if self._needs_reset:
                    state.cleanup_incomplete = True
                return exc
            self._mcp.bind_gate(tools)
            common_kwargs: dict[str, Any] = {
                "approval_mode": openai_codex.ApprovalMode.deny_all,
                "cwd": self.resolve_cwd(),
                "model": self.model,
                "sandbox": _resolve_sandbox(self.sandbox),
                **({"service_tier": self.service_tier} if self.service_tier else {}),
            }
            thread = await codex.thread_start(
                **common_kwargs,
                ephemeral=True,
                base_instructions=base_instructions or None,
            )
            state.thread_id = str(get_field(thread, "id", "") or "") or None
            active_turn = await thread.turn(
                _to_codex_sdk_input(turn_input, openai_codex),
                **common_kwargs,
                effort=getattr(ReasoningEffort, self.reasoning_effort),
            )
            await self._stream_turn(active_turn, state, tools)
        except Exception as exc:
            return exc
        return None

    async def submit_turn(
        self,
        *,
        system_prompt: str | None,
        turn_input: list[dict[str, Any]],
        tools: _ToolGate,
        timeout_s: float | None = None,
    ) -> CodexTurnResult:
        """Run one ephemeral Codex turn for pre-rendered ``turn_input``."""
        if isinstance(timeout_s, bool):
            raise ValueError("timeout_s must be finite and positive")
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")

        started = time.monotonic()
        state = _CodexTurnState()

        with self._turn_lock:
            if self._closed or self._cancel_controller.is_internally_cancelled:
                return CodexTurnResult(
                    code=None, status="cancelled", error="cancelled", elapsed_s=0.0
                )

        async def _run_turn() -> BaseException | None:
            return await asyncio.wait_for(
                self._run_turn_inner(
                    base_instructions=system_prompt or None,
                    turn_input=turn_input,
                    tools=tools,
                    state=state,
                ),
                timeout=eff_timeout,
            )

        result: CodexTurnResult | None = None
        needs_reset = False
        try:
            inner_exc = await self._cancel_controller.run(_run_turn())
        except InternalCancelError as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        except asyncio.CancelledError:
            needs_reset = True
            raise
        except (asyncio.TimeoutError, TimeoutError) as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
                is_turn_timeout=True,
            )
        except Exception as exc:
            result, needs_reset = build_exception_result(
                state,
                exc,
                elapsed_s=round(time.monotonic() - started, 4),
                timeout_s=eff_timeout,
            )
        else:
            if inner_exc is not None:
                result, needs_reset = build_exception_result(
                    state,
                    inner_exc,
                    elapsed_s=round(time.monotonic() - started, 4),
                    timeout_s=eff_timeout,
                )
            else:
                result, needs_reset = resolve_turn_result(
                    state,
                    tools,
                    elapsed_s=round(time.monotonic() - started, 4),
                    timeout_s=eff_timeout,
                    cancelled=self._cancel_controller.is_internally_cancelled,
                )
        finally:
            if (
                result is None
                or result.status != "completed"
                or tools.accepted_code is None
            ):
                tools.abort_accepted_capture()
            tools.close()
            self._mcp.bind_gate(None)
            if needs_reset:
                self._needs_reset = True
        return result


__all__ = [
    "CODEX_LENTO_DISABLED_FEATURES",
    "CodexLentoRuntime",
    "CodexTurnResult",
    "DEFAULT_CODEX_LENTO_EFFORT",
    "DEFAULT_CODEX_TURN_TIMEOUT_S",
    "SUBMISSION_TOOL_NAME",
    "build_codex_lento_config",
    "build_exception_result",
    "dispatch_stream_event",
    "resolve_turn_result",
]
