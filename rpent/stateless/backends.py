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

"""Stateless code-submission backends (Codex SDK and OpenAI-compatible API)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import CODEX_SANDBOX_CHOICES, REASONING_EFFORTS
from rpent.planner.capabilities import (
    InputTokenBudgetExceeded,
    ModelRequestOverrides,
    build_model_settings,
    estimate_request_input_tokens,
)
from rpent.stateless.contracts import (
    CAPACITY_FAST_RETRY_PATTERNS,
    DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S,
    DEFAULT_CODEX_REQUEST_MAX_RETRIES,
    DEFAULT_CODEX_STREAM_MAX_RETRIES,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_SUBMISSION_RETRIES,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    CodeSubmission,
    TurnImage,
    is_capacity_retry_error,
    is_non_retryable_error,
    is_transient_error,
    is_transient_error_text,
)
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from rpent.inference.config import RoleEndpointConfig
    from rpent.inference.discovery import InferenceContext
    from rpent.session import EnvState

logger = get_logger("stateless.backends")

DEFAULT_CODEX_STATELESS_MODEL = "gpt-6-astra"
DEFAULT_CODEX_STATELESS_EFFORT = "high"
_POST_INTERRUPT_TIMEOUT_S = 15.0
_CLEANUP_TIMEOUT_S = 5.0


class _TurnCancelledError(Exception):
    """Internal signal raised when cancel_event interrupts an async startup/RPC wait."""


async def _await_with_cancel_and_deadline(
    coro: Any,
    *,
    cancel_event: asyncio.Event | None,
    deadline: float | None,
    loop: asyncio.AbstractEventLoop,
) -> Any:
    """Await ``coro`` bounded by both ``cancel_event`` and ``deadline``."""
    if cancel_event is not None and cancel_event.is_set():
        if hasattr(coro, "close"):
            coro.close()
        raise _TurnCancelledError
    remaining: float | None = None
    if deadline is not None:
        remaining = deadline - loop.time()
        if remaining <= 0:
            if hasattr(coro, "close"):
                coro.close()
            raise asyncio.TimeoutError

    op_task: asyncio.Task[Any] = asyncio.create_task(coro)
    cancel_task: asyncio.Task[Any] | None = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )
    wait_set = (op_task, cancel_task) if cancel_task is not None else (op_task,)
    try:
        done, _ = await asyncio.wait(
            wait_set,
            timeout=remaining,
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        if cancel_task is not None:
            if not cancel_task.done():
                cancel_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await cancel_task

    if op_task in done:
        return op_task.result()

    op_task.cancel()
    with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
        await asyncio.wait_for(op_task, timeout=min(0.2, _CLEANUP_TIMEOUT_S))
    if cancel_event is not None and cancel_event.is_set():
        raise _TurnCancelledError
    raise asyncio.TimeoutError


_CODEX_STATELESS_PROVIDER_ID = "rpent_openai"

# Client-side capabilities disabled in stateless mode to match lento's input
# isolation surface.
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
    # Current Codex needs its local host even for direct MCP tools; disabling it
    # hides the rpent python tool as well. Shell/browser/file tools remain off.
    "features.code_mode_host=true",
    "memories.use_memories=false",
    "memories.generate_memories=false",
    "project_doc_max_bytes=0",
    'developer_instructions=""',
    "tools.view_image=false",
    'web_search="disabled"',
)


def _codex_mcp_isolation_override(
    mcp_url: str,
    *,
    submission_tool: str = PYTHON_TOOL_NAME,
) -> str:
    """Replace the entire ``mcp_servers`` table so only ``rpent`` is exposed.

    Using a full inline table literal prevents any extra ``[mcp_servers.*]``
    entries in ``~/.codex/config.toml`` from leaking into stateless turns.
    """
    return (
        "mcp_servers={rpent={url="
        + json.dumps(mcp_url)
        + ",enabled_tools=["
        + json.dumps(submission_tool)
        + '],required=true,default_tools_approval_mode="approve",'
        + f'tools={{{submission_tool}={{approval_mode="approve",output_token_limit=30000}}}}}}}}'
    )


def _discover_host_skill_files(cwd: str) -> list[Path]:
    """Return resolved ``SKILL.md`` files under host Codex/agent skill roots."""
    codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    roots = (
        codex_home / "skills",
        Path.home() / ".agents" / "skills",
        Path(cwd) / ".agents" / "skills",
    )
    seen: set[Path] = set()
    discovered: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        # Walk explicitly so symlinked skill directories (e.g. ~/.codex/skills/*)
        # and nested .system skills are both discovered and disabled.
        for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
            if "SKILL.md" in filenames:
                resolved = (Path(dirpath) / "SKILL.md").resolve()
                if resolved not in seen and resolved.is_file():
                    seen.add(resolved)
                    discovered.append(resolved)
    discovered.sort()
    return discovered


def _codex_disabled_host_skills_override(cwd: str) -> str | None:
    """Build a ``skills.config=[...]`` override disabling all host ``SKILL.md`` files."""
    entries = [
        f"{{ path = {json.dumps(str(path), ensure_ascii=False)}, enabled = false }}"
        for path in _discover_host_skill_files(cwd)
    ]
    if not entries:
        return None
    return f"skills.config=[{', '.join(entries)}]"


def pin_model_catalog(
    output_dir: Path,
    model: str,
    *,
    source: str | Path | None = None,
    codex_bin: str | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """Snapshot credential-free local Codex model metadata for fixed-model runs.

    Mirrors lento's ``pin_model_catalog`` so Codex does not block on remote model
    catalog discovery during thread startup when ``$CODEX_HOME/models_cache.json``
    already contains the selected model.
    """
    explicit_source = source is not None
    resolved_source: Path | None
    if source is not None:
        resolved_source = Path(source)
    else:
        homes = [Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))]
        if codex_bin:
            homes.append(Path(codex_bin).parent.parent)
        resolved_source = next(
            (
                home / "models_cache.json"
                for home in homes
                if (home / "models_cache.json").is_file()
            ),
            None,
        )
    if resolved_source is None or not resolved_source.is_file():
        return None, {
            "status": "unavailable",
            "scope": "no local catalog; normal runtime discovery remains enabled",
        }
    try:
        data = json.loads(resolved_source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if explicit_source:
            raise ValueError(
                f"failed to read model catalog {resolved_source}: {exc}"
            ) from exc
        return None, {
            "status": "skipped",
            "source": str(resolved_source),
            "model": model,
            "reason": f"unreadable local catalog: {exc}",
        }
    models = data.get("models") if isinstance(data, dict) else None
    has_model = isinstance(models, list) and any(
        isinstance(row, dict) and row.get("slug") == model for row in models
    )
    if not has_model:
        if explicit_source:
            raise ValueError("model catalog does not contain the selected model")
        return None, {
            "status": "skipped",
            "source": str(resolved_source),
            "model": model,
            "reason": "selected model not present in local catalog",
        }
    # Copy only public model metadata; exclude account/cache identity fields.
    body = json.dumps({"models": models}, ensure_ascii=False, separators=(",", ":"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "model-catalog.json"
    target.write_text(body, encoding="utf-8")
    return target, {
        "status": "pinned",
        "source": str(resolved_source),
        "model": model,
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "metadata_modified": False,
    }


async def _audit_codex_input_surface(
    codex: Any,
    *,
    cwd: str,
    submission_tool: str = PYTHON_TOOL_NAME,
    output_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Verify effective Codex config & MCP surface via raw JSON-RPC when available.

    Runs once per freshly spawned real ``AsyncCodex`` instance (no-op for test
    fakes that do not expose ``_client._sync._request_raw``). Raises
    ``RuntimeError`` if any required isolation invariant is violated.
    """
    ensure_init = getattr(codex, "_ensure_initialized", None)
    client = getattr(codex, "_client", None)
    call_sync = getattr(client, "_call_sync", None)
    sync_client = getattr(client, "_sync", None)
    raw_req = getattr(sync_client, "_request_raw", None)
    if not (callable(ensure_init) and callable(call_sync) and callable(raw_req)):
        return None

    await ensure_init()
    cfg_resp = await call_sync(
        raw_req, "config/read", {"includeLayers": False, "cwd": cwd}
    )
    config = cfg_resp.get("config", {}) if isinstance(cfg_resp, dict) else {}
    features = config.get("features") or {}
    missing_disabled = [
        key
        for key in CODEX_STATELESS_DISABLED_FEATURES
        if features.get(key) is not False
    ]
    if missing_disabled:
        raise RuntimeError(
            "Codex input isolation audit failed: features not disabled: "
            + ", ".join(missing_disabled)
        )
    if features.get("skip_host_skill_discovery") is not True:
        raise RuntimeError(
            "Codex input isolation audit failed: skip_host_skill_discovery is not true"
        )
    if features.get("code_mode_host") is not True:
        raise RuntimeError(
            "Codex input isolation audit failed: code_mode_host is not true"
        )
    memories = config.get("memories") or {}
    if (
        memories.get("use_memories") is not False
        or memories.get("generate_memories") is not False
    ):
        raise RuntimeError("Codex input isolation audit failed: memories not disabled")
    if config.get("web_search") != "disabled":
        raise RuntimeError(
            "Codex input isolation audit failed: web_search is not disabled"
        )
    if config.get("project_doc_max_bytes") != 0:
        raise RuntimeError(
            "Codex input isolation audit failed: project_doc_max_bytes is not 0"
        )

    mcp_resp = await call_sync(raw_req, "mcpServerStatus/list", {})
    servers = mcp_resp.get("data", []) if isinstance(mcp_resp, dict) else []
    if len(servers) != 1 or servers[0].get("name") != "rpent":
        names = [s.get("name") for s in servers if isinstance(s, dict)]
        raise RuntimeError(
            f"Codex input isolation audit failed: unexpected MCP servers: {names!r}"
        )
    server = servers[0]
    exposed_tools = set((server.get("tools") or {}).keys())
    if exposed_tools != {submission_tool}:
        raise RuntimeError(
            f"Codex input isolation audit failed: unexpected MCP tools: {sorted(exposed_tools)!r}"
        )
    if server.get("resources") or server.get("resourceTemplates"):
        raise RuntimeError(
            "Codex input isolation audit failed: unexpected MCP resources exposed"
        )

    report: dict[str, Any] = {
        "format": "rpent.codex_input_audit.v1",
        "client_surface_verified": True,
        "effective_features": {
            key: features.get(key) for key in CODEX_STATELESS_DISABLED_FEATURES
        },
        "skip_host_skill_discovery": True,
        "code_mode_host": True,
        "memories": {"use_memories": False, "generate_memories": False},
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "developer_instructions": config.get("developer_instructions", ""),
        "model_catalog_json": config.get("model_catalog_json"),
        "mcp_servers": [
            {
                "name": "rpent",
                "tools": sorted(exposed_tools),
                "resource_count": 0,
                "template_count": 0,
            }
        ],
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "codex_input_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report


def _codex_retry_overrides(
    *,
    base_url: str | None,
    custom_provider_id: str,
    stream_max_retries: int | None,
    request_max_retries: int | None,
) -> tuple[str, ...]:
    """Build provider-level Codex retry overrides without modifying config.toml.

    Codex 0.172 rejects overriding the reserved built-in ``openai`` provider ID,
    so when using ChatGPT OAuth (``base_url is None``) we register a custom
    ``rpent_openai`` provider with ``requires_openai_auth=true`` and
    ``supports_websockets=false`` (avoiding WebSocket->HTTP fallback stalls).
    When ``base_url`` is set, ``build_codex_config`` already defines
    ``custom_provider_id``, so we attach retry keys to that provider directly.
    """
    if stream_max_retries is None and request_max_retries is None:
        return ()
    overrides: list[str] = []
    if base_url:
        provider_id = custom_provider_id
    else:
        provider_id = _CODEX_STATELESS_PROVIDER_ID
        overrides.extend(
            [
                f'model_provider="{provider_id}"',
                f'model_providers.{provider_id}.name="OpenAI"',
                f"model_providers.{provider_id}.requires_openai_auth=true",
                f"model_providers.{provider_id}.supports_websockets=false",
            ]
        )
    if stream_max_retries is not None:
        overrides.append(
            f"model_providers.{provider_id}.stream_max_retries={stream_max_retries}"
        )
    if request_max_retries is not None:
        overrides.append(
            f"model_providers.{provider_id}.request_max_retries={request_max_retries}"
        )
    return tuple(overrides)


def _image_media_type(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/png"


def _image_extension(data: bytes) -> str:
    return "jpg" if _image_media_type(data) == "image/jpeg" else "png"


def _safe_camera_slug(meta: dict[str, Any], index: int) -> str:
    raw = str(meta.get("camera") or f"img{index}")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return slug or f"img{index}"


def _persist_turn_images(
    input_images_dir: Path | None,
    output_dir: Path | None,
    turn: int,
    images: Sequence[TurnImage],
) -> list[dict[str, Any]]:
    """Save turn input images to ``input-images/turn_NNNN_*.png`` and return metadata."""
    records: list[dict[str, Any]] = []
    if input_images_dir is not None and images:
        input_images_dir.mkdir(parents=True, exist_ok=True)
    for idx, img in enumerate(images):
        entry: dict[str, Any] = {"label": img.label, **img.meta}
        if input_images_dir is not None:
            slug = _safe_camera_slug(img.meta, idx)
            ext = _image_extension(img.png_bytes)
            path = input_images_dir / f"turn_{turn:04d}_{idx:02d}_{slug}.{ext}"
            path.write_bytes(img.png_bytes)
            entry["path"] = (
                str(path.relative_to(output_dir))
                if output_dir is not None
                else str(path)
            )
        records.append(entry)
    return records


def _extract_reasoning_text(value: Any) -> str:
    """Flatten Codex reasoning summary/content items into readable text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [_extract_reasoning_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        for key in ("summary", "content"):
            nested = _extract_reasoning_text(value.get(key))
            if nested:
                return nested
    return ""


def _read_int_any(mapping: Any, *keys: str) -> int:
    from rpent.planner.utils.sdk import get_field

    for key in keys:
        val = get_field(mapping, key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return 0


def _extract_usage_tuple(usage: Any) -> tuple[int, int, int, int]:
    """Extract ``(input, cached_input, output, reasoning_output)`` from token usage."""
    from rpent.planner.utils.sdk import get_field

    if usage is None:
        return (0, 0, 0, 0)
    total = (
        get_field(usage, "total")
        or get_field(usage, "total_token_usage")
        or get_field(usage, "totalTokenUsage")
    )
    last = (
        get_field(usage, "last")
        or get_field(usage, "last_token_usage")
        or get_field(usage, "lastTokenUsage")
    )
    candidates = [c for c in (total, last) if c is not None]
    if not candidates:
        candidates = [usage]
    for candidate in candidates:
        tup = (
            _read_int_any(candidate, "input_tokens", "inputTokens"),
            _read_int_any(candidate, "cached_input_tokens", "cachedInputTokens"),
            _read_int_any(candidate, "output_tokens", "outputTokens"),
            _read_int_any(
                candidate, "reasoning_output_tokens", "reasoningOutputTokens"
            ),
        )
        if any(tup):
            return tup
    return (0, 0, 0, 0)


def _merge_codex_overrides(cfg: Any, extra: Sequence[str]) -> Any:
    existing = tuple(getattr(cfg, "config_overrides", ()) or ())
    merged = (*existing, *extra)
    if is_dataclass(cfg):
        return replace(cfg, config_overrides=merged)
    if hasattr(cfg, "model_copy"):
        return cfg.model_copy(update={"config_overrides": merged})
    cfg.config_overrides = merged
    return cfg


class _SubmissionBridgeToolkit(Toolkit):
    """Single-tool MCP bridge exposing only ``python(code)`` for validation."""

    def __init__(self, submission: CodeSubmission) -> None:
        self._submission = submission
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=None,
            memory=SimpleNamespace(),  # type: ignore[arg-type]
        )
        decl = self.python
        self.add_tool(
            replace(
                decl,
                description=PYTHON_TOOL_DESCRIPTION,
                _input_schema=dict(PYTHON_TOOL_SCHEMA),
            )
        )

    def _register_common_tools(self) -> None:
        return None

    def list_tools(self):
        return tuple(self._tools.values())

    @tool(readonly=True)
    def python(self, code: str) -> ToolResult:
        """Submit one Python cell for host validation and queued execution."""
        return ToolResult(
            data=self._submission.submit(PYTHON_TOOL_NAME, {"code": code})
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        return ToolResult(data=self._submission.submit(name, input_dict))


class CodexStatelessBackend:
    """Stateless submission backend using ephemeral Codex SDK threads and MCP."""

    transport_name = "codex"

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = DEFAULT_CODEX_STATELESS_EFFORT,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 1800.0,
        sandbox: str = "read-only",
        no_images: bool = False,
        cwd: str | Path | None = None,
        output_dir: str | Path | None = None,
        capacity_retry_patterns: Sequence[str] = CAPACITY_FAST_RETRY_PATTERNS,
        stream_max_retries: int | None = DEFAULT_CODEX_STREAM_MAX_RETRIES,
        request_max_retries: int | None = DEFAULT_CODEX_REQUEST_MAX_RETRIES,
        post_accept_usage_wait_s: float = DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if sandbox not in CODEX_SANDBOX_CHOICES:
            raise ValueError(f"unsupported sandbox: {sandbox}")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if (
            isinstance(post_accept_usage_wait_s, bool)
            or not math.isfinite(post_accept_usage_wait_s)
            or post_accept_usage_wait_s < 0
        ):
            raise ValueError("post_accept_usage_wait_s must be finite and non-negative")
        if stream_max_retries is not None and (
            type(stream_max_retries) is not int or stream_max_retries < 0
        ):
            raise ValueError(
                "stream_max_retries must be a non-negative integer or None"
            )
        if request_max_retries is not None and (
            type(request_max_retries) is not int or request_max_retries < 0
        ):
            raise ValueError(
                "request_max_retries must be a non-negative integer or None"
            )

        self.model = (
            model or os.environ.get("CODEX_MODEL") or DEFAULT_CODEX_STATELESS_MODEL
        )
        self.model_name = self.model
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url or os.environ.get("CODEX_BASE_URL") or None
        self.api_key = api_key or os.environ.get("CODEX_API_KEY") or None
        self.service_tier = os.environ.get("CODEX_SERVICE_TIER") or None
        self.timeout_s = float(timeout_s)
        self.sandbox = sandbox
        self.no_images = no_images
        self.capacity_retry_patterns = tuple(capacity_retry_patterns)
        self.stream_max_retries = stream_max_retries
        self.request_max_retries = request_max_retries
        self.post_accept_usage_wait_s = float(post_accept_usage_wait_s)
        self._explicit_cwd = str(Path(cwd).resolve()) if cwd is not None else None
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._input_images_dir = (
            self._output_dir / "input-images" if self._output_dir is not None else None
        )
        self._submission_dir = (
            self._output_dir / "submissions" if self._output_dir is not None else None
        )
        self._submission = CodeSubmission(self._submission_dir)

        self._lifecycle_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._mcp_server: Any = None
        self._codex: Any = None
        self._input_audit: dict[str, Any] | None = None
        self._model_catalog_info: dict[str, Any] | None = None
        self._needs_reset = False

        self._turn_lock = threading.Lock()
        self._in_turn = False
        self._cancelled = False
        self._active_turn: Any = None
        self._cancel_event: asyncio.Event | None = None

    def _resolve_cwd(self) -> str:
        if self._explicit_cwd is not None:
            return self._explicit_cwd
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="rpent_stateless_codex_"
            )
        return self._temp_dir.name

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lifecycle_lock:
            if self._loop is not None and self._loop_thread is not None:
                if self._loop_thread.is_alive() and not self._loop.is_closed():
                    return self._loop
            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            thread = threading.Thread(
                target=_run_loop, name="stateless-codex-backend", daemon=True
            )
            thread.start()
            ready.wait()
            self._loop = holder["loop"]
            self._loop_thread = thread
            return self._loop

    def cancel(self) -> None:
        with self._turn_lock:
            self._cancelled = True
            in_turn = self._in_turn
            loop = self._loop
        self._submission.close()
        if in_turn and loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._cancel_active_on_loop)

    def _cancel_active_on_loop(self) -> None:
        with self._turn_lock:
            cancel_event = self._cancel_event
        if cancel_event is not None:
            cancel_event.set()

    @staticmethod
    async def _safe_interrupt(turn: Any, *, timeout_s: float | None = None) -> None:
        effective_timeout = _CLEANUP_TIMEOUT_S if timeout_s is None else timeout_s
        try:
            import openai_codex

            json_rpc_error: tuple[type[BaseException], ...] = (
                openai_codex.JsonRpcError,
            )
        except Exception:
            json_rpc_error = ()

        try:
            await asyncio.wait_for(turn.interrupt(), timeout=effective_timeout)
        except json_rpc_error as exc:
            if getattr(exc, "message", None) != "no active turn to interrupt":
                logger.warning("Codex turn.interrupt() RPC error: %s", exc)
        except asyncio.TimeoutError:
            logger.warning(
                "Codex turn.interrupt() timed out after %.1fs", effective_timeout
            )
        except Exception as exc:
            logger.warning("Codex turn.interrupt() failed: %s", exc)

    async def _teardown_codex_async(self, *, timeout_s: float | None = None) -> None:
        codex = self._codex
        self._codex = None
        if codex is not None:
            effective = (
                _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
            )
            try:
                await asyncio.wait_for(codex.close(), timeout=effective)
            except asyncio.TimeoutError:
                logger.warning("Codex close() timed out after %.1fs", effective)
            except Exception as exc:
                logger.warning("Codex close() failed: %s", exc)

    async def _teardown_runtime_async(self, *, timeout_s: float | None = None) -> None:
        effective = _CLEANUP_TIMEOUT_S if timeout_s is None else max(0.01, timeout_s)
        loop = asyncio.get_running_loop()
        teardown_deadline = loop.time() + effective
        await self._teardown_codex_async(timeout_s=effective)
        server = self._mcp_server
        self._mcp_server = None
        if server is not None:
            remaining = max(0.01, teardown_deadline - loop.time())
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    asyncio.to_thread(server.stop), timeout=remaining
                )

    async def _ensure_runtime_async(
        self,
        *,
        cancel_event: asyncio.Event | None = None,
        deadline: float | None = None,
    ) -> Any:
        import openai_codex

        from rpent.planner.codex import PROVIDER_ID, build_codex_config
        from rpent.planner.utils.http_mcp_server import HttpMcpServer

        loop = asyncio.get_running_loop()

        def _check_cancel_or_deadline() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise _TurnCancelledError
            if deadline is not None and loop.time() >= deadline:
                raise asyncio.TimeoutError

        _check_cancel_or_deadline()

        if self._needs_reset:
            # Tear down both Codex and the MCP server and allocate a fresh
            # CodeSubmission so any late call from an abandoned turn cannot
            # pollute or accept into the retried turn.
            self._submission.close()
            if self._codex is not None or self._mcp_server is not None:
                teardown_budget = (
                    min(_CLEANUP_TIMEOUT_S, max(0.01, deadline - loop.time()))
                    if deadline is not None
                    else _CLEANUP_TIMEOUT_S
                )
                await _await_with_cancel_and_deadline(
                    self._teardown_runtime_async(timeout_s=teardown_budget),
                    cancel_event=cancel_event,
                    deadline=deadline,
                    loop=loop,
                )
            self._submission = CodeSubmission(self._submission_dir)

        if self._mcp_server is None:
            _check_cancel_or_deadline()
            bridge = _SubmissionBridgeToolkit(self._submission)
            server = HttpMcpServer(bridge)
            try:
                await _await_with_cancel_and_deadline(
                    asyncio.to_thread(server.start),
                    cancel_event=cancel_event,
                    deadline=deadline,
                    loop=loop,
                )
            except BaseException:
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(
                        asyncio.to_thread(server.stop), timeout=_CLEANUP_TIMEOUT_S
                    )
                raise
            self._mcp_server = server
            self._needs_reset = True

        if self._needs_reset or self._codex is None:
            _check_cancel_or_deadline()
            teardown_budget = (
                min(_CLEANUP_TIMEOUT_S, max(0.01, deadline - loop.time()))
                if deadline is not None
                else _CLEANUP_TIMEOUT_S
            )
            await _await_with_cancel_and_deadline(
                self._teardown_codex_async(timeout_s=teardown_budget),
                cancel_event=cancel_event,
                deadline=deadline,
                loop=loop,
            )
            step_cwd = self._resolve_cwd()
            base_cfg = build_codex_config(
                mcp_url=self._mcp_server.url,
                base_url=self.base_url,
                api_key=self.api_key,
                cwd=step_cwd,
                sandbox=self.sandbox,
                trace_root=None,
            )
            skills_override = _codex_disabled_host_skills_override(step_cwd)
            catalog_override: tuple[str, ...] = ()
            if self.base_url is None and self.model:
                catalog_path, catalog_info = pin_model_catalog(
                    self._output_dir or Path(step_cwd),
                    self.model,
                    codex_bin=getattr(base_cfg, "codex_bin", None),
                )
                self._model_catalog_info = catalog_info
                if catalog_path is not None:
                    catalog_override = (
                        f"model_catalog_json={json.dumps(str(catalog_path))}",
                    )
            else:
                self._model_catalog_info = None
            extra_overrides = (
                *_CODEX_STATELESS_OVERRIDES,
                _codex_mcp_isolation_override(self._mcp_server.url),
                *((skills_override,) if skills_override is not None else ()),
                *catalog_override,
                *_codex_retry_overrides(
                    base_url=self.base_url,
                    custom_provider_id=PROVIDER_ID,
                    stream_max_retries=self.stream_max_retries,
                    request_max_retries=self.request_max_retries,
                ),
            )
            # Drop earlier per-server mcp_servers.* and skills.config overrides
            # from base_cfg so our full-table isolation overrides are authoritative.
            filtered_existing = tuple(
                item
                for item in (getattr(base_cfg, "config_overrides", ()) or ())
                if not item.startswith(("mcp_servers.", "skills.config="))
            )
            if is_dataclass(base_cfg):
                base_cfg = replace(base_cfg, config_overrides=filtered_existing)
            elif hasattr(base_cfg, "model_copy"):
                base_cfg = base_cfg.model_copy(
                    update={"config_overrides": filtered_existing}
                )
            else:
                base_cfg.config_overrides = filtered_existing
            cfg = _merge_codex_overrides(base_cfg, extra_overrides)
            _check_cancel_or_deadline()
            self._codex = openai_codex.AsyncCodex(cfg)
            self._input_audit = await _await_with_cancel_and_deadline(
                _audit_codex_input_surface(
                    self._codex,
                    cwd=step_cwd,
                    output_dir=self._output_dir,
                ),
                cancel_event=cancel_event,
                deadline=deadline,
                loop=loop,
            )
            self._needs_reset = False

        return self._codex

    def close(self) -> None:
        self.cancel()
        with self._lifecycle_lock:
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None

        if loop is not None and not loop.is_closed():
            if thread is not None and thread.is_alive():
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        self._teardown_runtime_async(), loop
                    )
                    fut.result(timeout=10.0)
                except Exception:
                    pass
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=5.0)
            else:
                with contextlib.suppress(Exception):
                    loop.close()

        with self._lifecycle_lock:
            temp_dir = self._temp_dir
            self._temp_dir = None
        if temp_dir is not None:
            with contextlib.suppress(Exception):
                temp_dir.cleanup()

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        with self._turn_lock:
            if self._cancelled:
                return BackendTurnResult(
                    code=None,
                    status="cancelled",
                    error="cancelled",
                    elapsed_s=0.0,
                )
            self._in_turn = True
            self._active_turn = None
            self._cancel_event = None
        try:
            loop = self._ensure_loop()
            future = asyncio.run_coroutine_threadsafe(
                self._submit_turn_async(
                    turn=turn,
                    next_cell_index=next_cell_index,
                    system_prompt=system_prompt,
                    user_text=user_text,
                    images=images,
                    timeout_s=self.timeout_s if timeout_s is None else float(timeout_s),
                ),
                loop,
            )
            return future.result()
        finally:
            self._submission.close()
            with self._turn_lock:
                self._in_turn = False
                self._active_turn = None
                self._cancel_event = None

    async def _submit_turn_async(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float,
    ) -> BackendTurnResult:
        import openai_codex
        from openai_codex.generated.v2_all import ReasoningEffort

        from rpent.planner.codex import _SANDBOX_MODES, _status
        from rpent.planner.utils.sdk import get_field, jsonable, unwrap

        started = time.monotonic()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        cancel_event = asyncio.Event()
        with self._turn_lock:
            if self._cancelled:
                cancel_event.set()
            self._cancel_event = cancel_event

        input_tokens = 0
        cached_input_tokens = 0
        output_tokens = 0
        reasoning_output_tokens = 0
        requests = 0
        seen_usage: set[tuple[int, int, int, int]] = set()
        usage_detail: dict[str, Any] | None = None
        reasoning_items: list[dict[str, Any]] = []
        reasoning_deltas: dict[str, list[str]] = {}
        agent_texts: list[str] = []
        stream_error: str | None = None
        stream_error_payload: Any = None
        turn_failed_msg: str | None = None
        turn_failed_payload: Any = None
        last_retry_error: str | None = None
        retry_count = 0
        terminal_status: str | None = None
        accepted_tool_call_id: str | None = None

        def _update_usage(usage: Any) -> bool:
            nonlocal input_tokens, cached_input_tokens, output_tokens
            nonlocal reasoning_output_tokens, requests, usage_detail
            if usage is None:
                return False
            dumped = jsonable(usage)
            if isinstance(dumped, dict) and dumped:
                usage_detail = dumped
            key = _extract_usage_tuple(usage)
            if not any(key) or key in seen_usage:
                return False
            seen_usage.add(key)
            (
                input_tokens,
                cached_input_tokens,
                output_tokens,
                reasoning_output_tokens,
            ) = key
            requests += 1
            return True

        saved_images: list[dict[str, Any]] = []
        turn_inputs: list[Any] = [openai_codex.TextInput(user_text)]
        if images and not self.no_images:
            saved_images = _persist_turn_images(
                self._input_images_dir,
                self._output_dir,
                turn,
                images,
            )
            # Keep ImageInput(data URL) rather than LocalImageInput so the model
            # always receives exact in-memory PNG bytes independent of Codex
            # read-only sandbox / cwd path handling, while still persisting every
            # turn's input images to stateless/input-images/turn_NNNN_*.png.
            for img in images:
                if img.label:
                    turn_inputs.append(openai_codex.TextInput(img.label))
                turn_inputs.append(
                    openai_codex.ImageInput(
                        f"data:{_image_media_type(img.png_bytes)};base64,"
                        + base64.b64encode(img.png_bytes).decode("ascii")
                    )
                )

        step_cwd = self._resolve_cwd()
        thread_options: dict[str, Any] = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": step_cwd,
            "sandbox": _SANDBOX_MODES[self.sandbox],
            "ephemeral": True,
            "base_instructions": system_prompt,
            "developer_instructions": "",
        }
        if self.model:
            thread_options["model"] = self.model
        if self.service_tier:
            thread_options["service_tier"] = self.service_tier

        turn_options: dict[str, Any] = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": step_cwd,
            "sandbox": _SANDBOX_MODES[self.sandbox],
            "effort": getattr(ReasoningEffort, self.reasoning_effort),
        }
        if self.model:
            turn_options["model"] = self.model
        if self.service_tier:
            turn_options["service_tier"] = self.service_tier

        active_turn: Any = None
        interrupt_sent = False
        interrupted_after_accept = False
        capacity_fast_aborted = False
        turn_finished = False
        timed_out = False
        isolate_abandoned_runtime = False
        thread_id: str | None = None
        turn_id: str | None = None
        pending_next: asyncio.Task[Any] | None = None

        async def _interrupt_once(
            turn_obj: Any, *, timeout_override: float | None = None
        ) -> None:
            nonlocal interrupt_sent
            if interrupt_sent or turn_obj is None:
                return
            interrupt_sent = True
            await self._safe_interrupt(turn_obj, timeout_s=timeout_override)

        async def _next_with_cancel(
            stream_iter: Any, wait_deadline: float
        ) -> tuple[bool, Any]:
            nonlocal pending_next
            remaining = wait_deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            if cancel_event.is_set():
                return False, None
            if pending_next is None:
                pending_next = asyncio.create_task(stream_iter.__anext__())
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                done, _ = await asyncio.wait(
                    (pending_next, cancel_task),
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not cancel_task.done():
                    cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await cancel_task
            if not done:
                raise asyncio.TimeoutError
            if pending_next in done:
                task = pending_next
                pending_next = None
                return True, task.result()
            return False, None

        async def _drain_next(stream_iter: Any, drain_deadline: float) -> Any:
            nonlocal pending_next
            remaining = drain_deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            if pending_next is None:
                pending_next = asyncio.create_task(stream_iter.__anext__())
            done, _ = await asyncio.wait((pending_next,), timeout=remaining)
            if not done:
                raise asyncio.TimeoutError
            task = pending_next
            pending_next = None
            return task.result()

        try:
            if cancel_event.is_set():
                raise _TurnCancelledError

            codex = await self._ensure_runtime_async(
                cancel_event=cancel_event, deadline=deadline
            )
            self._submission.begin(turn=turn, next_cell_index=next_cell_index)

            thread = await _await_with_cancel_and_deadline(
                codex.thread_start(**thread_options),
                cancel_event=cancel_event,
                deadline=deadline,
                loop=loop,
            )
            thread_id = getattr(thread, "id", None)
            if cancel_event.is_set():
                raise _TurnCancelledError

            active_turn = await _await_with_cancel_and_deadline(
                thread.turn(turn_inputs, **turn_options),
                cancel_event=cancel_event,
                deadline=deadline,
                loop=loop,
            )
            turn_id = getattr(active_turn, "id", None)
            with self._turn_lock:
                self._active_turn = active_turn
                already_cancelled = self._cancelled
            if already_cancelled:
                cancel_event.set()
                await _interrupt_once(active_turn)

            stream_iter = aiter(active_turn.stream())
            accepted_confirmed = False
            pending_interrupt_deadline: float | None = None
            post_interrupt_deadline: float | None = None

            async def _trigger_post_accept_interrupt() -> None:
                nonlocal interrupted_after_accept, pending_interrupt_deadline
                nonlocal post_interrupt_deadline
                if interrupted_after_accept:
                    return
                pending_interrupt_deadline = None
                await _interrupt_once(active_turn)
                interrupted_after_accept = True
                post_interrupt_deadline = min(
                    deadline, loop.time() + _POST_INTERRUPT_TIMEOUT_S
                )

            while True:
                if cancel_event.is_set():
                    await _interrupt_once(active_turn)
                    drain_deadline = min(
                        deadline, loop.time() + min(1.0, _CLEANUP_TIMEOUT_S)
                    )
                    while not turn_finished and loop.time() < drain_deadline:
                        try:
                            event = await _drain_next(stream_iter, drain_deadline)
                        except (StopAsyncIteration, asyncio.TimeoutError, Exception):
                            self._needs_reset = True
                            isolate_abandoned_runtime = True
                            break
                        method = str(get_field(event, "method", ""))
                        payload = get_field(event, "payload")
                        if method == "thread/tokenUsage/updated":
                            _update_usage(
                                get_field(payload, "token_usage")
                                or get_field(payload, "tokenUsage")
                            )
                        elif method == "turn/completed":
                            turn_finished = True
                            turn_obj = get_field(payload, "turn")
                            terminal_status = _status(turn_obj)
                            _update_usage(
                                get_field(turn_obj, "token_usage")
                                or get_field(turn_obj, "usage")
                            )
                            break
                    if not turn_finished:
                        self._needs_reset = True
                        isolate_abandoned_runtime = True
                    break

                if interrupted_after_accept and post_interrupt_deadline is not None:
                    wait_deadline = post_interrupt_deadline
                elif (
                    accepted_confirmed
                    and not interrupted_after_accept
                    and pending_interrupt_deadline is not None
                ):
                    wait_deadline = pending_interrupt_deadline
                else:
                    wait_deadline = deadline

                try:
                    ok, event = await _next_with_cancel(stream_iter, wait_deadline)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    if (
                        accepted_confirmed
                        and not interrupted_after_accept
                        and pending_interrupt_deadline is not None
                        and loop.time() < deadline
                    ):
                        await _trigger_post_accept_interrupt()
                        continue
                    timed_out = True
                    self._needs_reset = True
                    if not interrupted_after_accept:
                        await _interrupt_once(active_turn)
                    break

                if not ok:
                    continue

                method = str(get_field(event, "method", ""))
                payload = get_field(event, "payload")

                if method == "thread/tokenUsage/updated":
                    _update_usage(
                        get_field(payload, "token_usage")
                        or get_field(payload, "tokenUsage")
                    )
                    if (
                        accepted_confirmed
                        and not interrupted_after_accept
                        and seen_usage
                    ):
                        await _trigger_post_accept_interrupt()
                    continue

                if method in {
                    "item/reasoning/summaryTextDelta",
                    "item/reasoning/textDelta",
                }:
                    delta = get_field(payload, "delta")
                    if isinstance(delta, str) and delta:
                        item_key = str(
                            get_field(payload, "item_id")
                            or get_field(payload, "itemId")
                            or "_default"
                        )
                        reasoning_deltas.setdefault(item_key, []).append(delta)
                    continue

                if method == "item/started":
                    if accepted_confirmed and not interrupted_after_accept:
                        await _trigger_post_accept_interrupt()
                    continue

                if method == "item/completed":
                    item = unwrap(get_field(payload, "item"))
                    item_type = str(get_field(item, "type", ""))
                    if item_type == "agentMessage":
                        text = str(get_field(item, "text", "")).strip()
                        if text:
                            agent_texts.append(text)
                    elif item_type == "reasoning":
                        item_id = get_field(item, "id")
                        raw_summary = jsonable(get_field(item, "summary"))
                        raw_content = jsonable(get_field(item, "content"))
                        delta_text = "".join(
                            reasoning_deltas.pop(str(item_id), [])
                            if item_id is not None
                            else []
                        ).strip()
                        text = (
                            _extract_reasoning_text(raw_summary)
                            or _extract_reasoning_text(raw_content)
                            or delta_text
                        )
                        entry: dict[str, Any] = {}
                        if item_id is not None:
                            entry["id"] = str(item_id)
                        if text:
                            entry["text"] = text
                        if raw_summary:
                            entry["summary"] = raw_summary
                        if raw_content:
                            entry["content"] = raw_content
                        if entry:
                            reasoning_items.append(entry)
                    elif (
                        item_type == "mcpToolCall"
                        and str(get_field(item, "server", "")) == "rpent"
                        and str(get_field(item, "tool", "")) == PYTHON_TOOL_NAME
                        and _status(item) == "completed"
                        and not get_field(item, "error")
                        and self._submission.accepted is not None
                        and self._submission.value is not None
                        and jsonable(get_field(item, "arguments"))
                        == self._submission.value
                        and not accepted_confirmed
                    ):
                        accepted_confirmed = True
                        accepted_tool_call_id = str(get_field(item, "id", "")) or None
                        if seen_usage or self.post_accept_usage_wait_s <= 0:
                            await _trigger_post_accept_interrupt()
                        else:
                            pending_interrupt_deadline = min(
                                deadline,
                                loop.time() + self.post_accept_usage_wait_s,
                            )
                    continue

                if method in {"error", "fatal"}:
                    retrying = bool(get_field(payload, "will_retry", False))
                    summary = json.dumps(
                        jsonable(payload), ensure_ascii=False, default=str
                    )[:500]
                    if retrying:
                        retry_count += 1
                        last_retry_error = summary
                        logger.warning(
                            "Codex turn %d retrying (%d): %s",
                            turn,
                            retry_count,
                            summary,
                        )
                        if (
                            not accepted_confirmed
                            and self._submission.accepted is None
                            and is_capacity_retry_error(
                                payload, patterns=self.capacity_retry_patterns
                            )
                        ):
                            capacity_fast_aborted = True
                            self._needs_reset = True
                            logger.warning(
                                "Codex turn %d aborting immediately on capacity retry "
                                "event (discarding thread for fast resubmit)",
                                turn,
                            )
                            await _interrupt_once(active_turn)
                            break
                    else:
                        stream_error = summary
                        stream_error_payload = payload
                        logger.warning("Codex turn %d stream error: %s", turn, summary)
                    continue

                if method == "turn/completed":
                    turn_finished = True
                    turn_obj = get_field(payload, "turn")
                    terminal_status = _status(turn_obj)
                    _update_usage(
                        get_field(turn_obj, "token_usage")
                        or get_field(turn_obj, "usage")
                    )
                    if terminal_status == "failed":
                        err_obj = get_field(turn_obj, "error")
                        turn_failed_payload = err_obj
                        err_msg = str(
                            get_field(
                                err_obj, "message", err_obj or "Codex turn failed"
                            )
                        )
                        err_details = get_field(err_obj, "additional_details")
                        if err_details and str(err_details) not in err_msg:
                            turn_failed_msg = f"{err_msg}: {err_details}"
                        else:
                            turn_failed_msg = err_msg
                    break

        except _TurnCancelledError:
            cancel_event.set()
            self._needs_reset = True
            isolate_abandoned_runtime = True
        except asyncio.TimeoutError:
            timed_out = True
            self._needs_reset = True
            if active_turn is not None and not interrupted_after_accept:
                await _interrupt_once(active_turn)
            else:
                isolate_abandoned_runtime = True
        except Exception as exc:
            self._needs_reset = True
            err_text = f"{type(exc).__name__}: {exc}"
            is_non_retryable = is_non_retryable_error(exc, err_text)
            is_retryable = (
                self._submission.accepted is None
                and not is_non_retryable
                and (
                    isinstance(exc, (TimeoutError, ConnectionError))
                    or is_transient_error(exc, err_text)
                )
            )
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=err_text,
                retryable=is_retryable,
                elapsed_s=time.monotonic() - started,
                metadata={
                    "thread_id": thread_id,
                    "turn_id": turn_id,
                    "retries": retry_count,
                    "non_retryable": not is_retryable,
                },
            )
        finally:
            if pending_next is not None:
                if not pending_next.done():
                    pending_next.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending_next
            self._submission.close()
            if isolate_abandoned_runtime and (
                self._codex is not None or self._mcp_server is not None
            ):
                await self._teardown_runtime_async(timeout_s=_CLEANUP_TIMEOUT_S)
            with self._turn_lock:
                self._active_turn = None
                self._cancel_event = None

        for item_key, parts in reasoning_deltas.items():
            text = "".join(parts).strip()
            if text:
                entry = {"text": text, "partial": True}
                if item_key != "_default":
                    entry["id"] = item_key
                reasoning_items.append(entry)

        elapsed = time.monotonic() - started
        meta: dict[str, Any] = {
            "thread_id": thread_id,
            "turn_id": turn_id,
            "terminal_status": terminal_status,
            "retries": retry_count,
            "usage_observed": bool(seen_usage),
        }
        if saved_images:
            meta["input_images"] = saved_images
        if reasoning_items:
            meta["reasoning"] = reasoning_items
        if usage_detail:
            meta["usage_detail"] = usage_detail
        if cancel_event.is_set():
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="cancelled",
                error="cancelled",
                elapsed_s=elapsed,
                metadata=meta,
            )

        if capacity_fast_aborted:
            fast_abort_detail = (
                f"Codex turn {turn} aborted on upstream retry event "
                f"(retries={retry_count}, last_retry={last_retry_error})"
            )
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=fast_abort_detail,
                retryable=True,
                elapsed_s=elapsed,
                metadata={
                    **meta,
                    "retry_kind": "capacity_fast_retry",
                    "fast_retry_abort": True,
                    "non_retryable": False,
                },
            )

        if timed_out:
            is_retryable = (
                not interrupted_after_accept and self._submission.accepted is None
            )
            timeout_detail = (
                f"Codex submission timed out after {timeout_s:g}s"
                if not interrupted_after_accept
                else f"Codex post-accept interrupt timed out after {_POST_INTERRUPT_TIMEOUT_S:g}s"
            )
            if last_retry_error:
                timeout_detail += (
                    f" (retries={retry_count}, last_retry={last_retry_error})"
                )
            logger.warning("Codex turn %d timed out: %s", turn, timeout_detail)
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=timeout_detail,
                retryable=is_retryable,
                elapsed_s=elapsed,
                metadata={**meta, "non_retryable": not is_retryable},
            )

        if self._submission.accepted is not None and self._submission.value is not None:
            if (
                accepted_confirmed
                and turn_finished
                and terminal_status in {"completed", "interrupted"}
                and not turn_failed_msg
                and not stream_error
            ):
                return BackendTurnResult(
                    code=self._submission.value["code"],
                    accepted_cell=dict(self._submission.accepted),
                    tool_call_id=accepted_tool_call_id,
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_input_tokens,
                    output_tokens=output_tokens,
                    reasoning_output_tokens=reasoning_output_tokens,
                    requests=requests,
                    submission_attempts=tuple(self._submission.attempts),
                    status="completed",
                    assistant_text="\n".join(agent_texts) if agent_texts else None,
                    elapsed_s=elapsed,
                    metadata=meta,
                )
            self._needs_reset = True
            unconfirmed_err = (
                turn_failed_msg
                or stream_error
                or (
                    "Codex accepted code lacked confirmed terminal state "
                    f"(accepted_confirmed={accepted_confirmed}, "
                    f"turn_finished={turn_finished}, "
                    f"terminal_status={terminal_status!r})"
                )
            )
            logger.warning(
                "Codex turn %d rejected unconfirmed accept: %s", turn, unconfirmed_err
            )
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=unconfirmed_err,
                retryable=False,
                assistant_text="\n".join(agent_texts) if agent_texts else None,
                elapsed_s=elapsed,
                metadata={**meta, "non_retryable": True},
            )

        turn_error = turn_failed_msg or stream_error
        if turn_error is not None:
            self._needs_reset = True
            is_non_retryable = is_non_retryable_error(
                turn_failed_payload,
                stream_error_payload,
                turn_error,
                stream_error,
            )
            if is_non_retryable:
                is_capacity = False
                is_retryable = False
            else:
                is_capacity = (
                    is_capacity_retry_error(
                        turn_failed_payload, patterns=self.capacity_retry_patterns
                    )
                    or is_capacity_retry_error(
                        stream_error_payload, patterns=self.capacity_retry_patterns
                    )
                    or is_capacity_retry_error(
                        turn_error, patterns=self.capacity_retry_patterns
                    )
                )
                is_transient = is_transient_error(
                    turn_failed_payload,
                    stream_error_payload,
                    turn_error,
                    stream_error,
                )
                is_retryable = is_capacity or is_transient or retry_count > 0
            retry_kind = (
                "capacity_fast_retry"
                if is_capacity
                else ("timeout_or_other" if is_retryable else None)
            )
            error_meta = {**meta, "non_retryable": not is_retryable}
            if retry_kind is not None:
                error_meta["retry_kind"] = retry_kind
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=turn_error,
                retryable=is_retryable,
                assistant_text="\n".join(agent_texts) if agent_texts else None,
                elapsed_s=elapsed,
                metadata=error_meta,
            )

        if turn_finished and terminal_status not in {"completed", "interrupted"}:
            self._needs_reset = True
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=f"Codex turn ended with unexpected status {terminal_status!r}",
                retryable=False,
                assistant_text="\n".join(agent_texts) if agent_texts else None,
                elapsed_s=elapsed,
                metadata={**meta, "non_retryable": True},
            )

        return BackendTurnResult(
            code=None,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            reasoning_output_tokens=reasoning_output_tokens,
            requests=requests,
            submission_attempts=tuple(self._submission.attempts),
            status="no_code",
            assistant_text="\n".join(agent_texts) if agent_texts else None,
            elapsed_s=elapsed,
            metadata=meta,
        )


_CONTEXT_LEN_LIMIT_RE = re.compile(
    r"(?:maximum context length of\s*|context_length_exceeded[^\d]*|max_model_len[^\d]*)(\d+)\s*tokens?",
    re.IGNORECASE,
)
_CONTEXT_INPUT_TOKENS_RE = re.compile(
    r"(\d+)\s*tokens?\s*from the input", re.IGNORECASE
)
_CONTEXT_COMPLETION_TOKENS_RE = re.compile(
    r"(\d+)\s*tokens?\s*for the completion", re.IGNORECASE
)


def _parse_context_length_error(err_text: str) -> dict[str, Any] | None:
    """Extract server context-limit metadata from an HTTP 400 context overflow message."""
    lower = err_text.lower()
    if not (
        "maximum context length" in lower
        or "context_length_exceeded" in lower
        or "prompt is too long" in lower
        or "too many tokens" in lower
    ):
        return None
    meta: dict[str, Any] = {"context_length_exceeded": True}
    m_max = _CONTEXT_LEN_LIMIT_RE.search(err_text)
    if m_max:
        meta["server_max_context_tokens"] = int(m_max.group(1))
    m_in = _CONTEXT_INPUT_TOKENS_RE.search(err_text)
    if m_in:
        meta["server_input_tokens"] = int(m_in.group(1))
    m_comp = _CONTEXT_COMPLETION_TOKENS_RE.search(err_text)
    if m_comp:
        meta["server_completion_tokens"] = int(m_comp.group(1))
    return meta


def _build_model_from_planner_endpoint(endpoint: RoleEndpointConfig) -> Model:
    """Build a Pydantic AI model from a resolved ``planner`` endpoint config."""
    if not endpoint.model_id:
        raise ValueError("planner endpoint must specify model_id")
    model_id = endpoint.model_id
    if ":" not in model_id and endpoint.url:
        model_id = f"openai-chat:{model_id}"
    if endpoint.api_key and model_id.startswith(
        ("openai:", "openai-chat:", "openai-responses:")
    ):
        from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(base_url=endpoint.url, api_key=endpoint.api_key)
        if model_id.startswith("openai-responses:") or model_id.startswith("openai:"):
            raw_name = model_id.split(":", 1)[1]
            return OpenAIResponsesModel(raw_name, provider=provider)
        raw_name = model_id.split(":", 1)[1]
        return OpenAIChatModel(raw_name, provider=provider)

    from rpent.planner.base import build_api_model

    return build_api_model(model_id, endpoint.url)


class ApiStatelessBackend:
    """Stateless submission backend over any Pydantic AI / OpenAI-compatible model."""

    transport_name = "api"

    def __init__(
        self,
        *,
        model: Model | None = None,
        inference_context: InferenceContext | None = None,
        planner_endpoint: RoleEndpointConfig | None = None,
        max_tokens: int = 8192,
        reasoning_effort: str = "none",
        tool_choice: str | None = None,
        model_overrides: ModelRequestOverrides | None = None,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        max_repair_attempts: int = DEFAULT_MAX_SUBMISSION_RETRIES,
        no_images: bool = False,
        timeout_s: float = 600.0,
        output_dir: str | Path | None = None,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if max_tokens < 1 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive")
        if tool_choice is not None and tool_choice not in {
            "auto",
            "required",
            "python",
        }:
            raise ValueError(
                f"unsupported tool_choice {tool_choice!r}; expected 'auto', 'required', or 'python'"
            )
        if type(max_repair_attempts) is not int or max_repair_attempts < 1:
            raise ValueError("max_repair_attempts must be a positive integer")

        resolved_endpoint = planner_endpoint or (
            inference_context.planner if inference_context is not None else None
        )
        if model is None:
            if resolved_endpoint is None:
                raise ValueError(
                    "ApiStatelessBackend requires model, planner_endpoint, or "
                    "inference_context with a planner endpoint"
                )
            model = _build_model_from_planner_endpoint(resolved_endpoint)
        self.planner_endpoint = resolved_endpoint
        self._inference_context = inference_context
        self._session_id: str | None = None
        self.model = model
        self.model_name = str(getattr(model, "model_name", "") or "")
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.tool_choice = tool_choice
        self.model_overrides = model_overrides
        self.max_input_tokens = max_input_tokens
        self.max_repair_attempts = max_repair_attempts
        self.no_images = no_images
        self.timeout_s = float(timeout_s)
        self._submission_dir = (
            Path(output_dir) / "submissions" if output_dir is not None else None
        )
        self._submission = CodeSubmission(self._submission_dir)
        self._capture: Any = None
        self._cancel_event = threading.Event()
        self._turn_cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._turn_in_progress = False
        self._run_lock = threading.Lock()
        self._submission_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._compaction_run_seq = 0

    def summarize_visual_diff(
        self,
        *,
        system_prompt: str,
        user_text: str,
        before_png_bytes: bytes | None = None,
        after_png_bytes: bytes | None = None,
        image_camera: str = "overview",
        timeout_s: float | None = None,
    ) -> tuple[str | None, str | None]:
        """Run visual-diff compaction through the backend's model client and capture layer."""
        if self._cancel_event.is_set() or self._closed:
            return None, "cancelled"
        if timeout_s is None:
            effective_timeout_s = min(60.0, float(self.timeout_s))
        else:
            raw_timeout = float(timeout_s)
            if not math.isfinite(raw_timeout) or raw_timeout <= 0.0:
                return None, "timeout"
            effective_timeout_s = min(60.0, float(self.timeout_s), raw_timeout)
        if self.no_images or not after_png_bytes:
            return None, "no_images"
        with self._run_lock:
            if self._cancel_event.is_set() or self._closed:
                return None, "cancelled"
            try:
                if self._submission_loop is None:
                    self._submission_loop = asyncio.new_event_loop()
                return self._submission_loop.run_until_complete(
                    self._summarize_visual_diff_async(
                        system_prompt=system_prompt,
                        user_text=user_text,
                        before_png_bytes=before_png_bytes,
                        after_png_bytes=after_png_bytes,
                        image_camera=image_camera,
                        timeout_s=effective_timeout_s,
                    )
                )
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}"

    async def _summarize_visual_diff_async(
        self,
        *,
        system_prompt: str,
        user_text: str,
        before_png_bytes: bytes | None,
        after_png_bytes: bytes | None,
        image_camera: str,
        timeout_s: float,
    ) -> tuple[str | None, str | None]:
        from pydantic_ai import BinaryContent, ModelRequest, TextPart
        from pydantic_ai.messages import ModelMessage, SystemPromptPart, UserPromptPart
        from pydantic_ai.models import ModelRequestParameters

        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()
        with self._active_lock:
            self._active_loop = loop
            self._active_task = current_task

        self._compaction_run_seq += 1
        run_id = f"stateless_compaction_{self._compaction_run_seq:04d}"
        user_content: list[Any] = [user_text]
        if before_png_bytes and after_png_bytes and not self.no_images:
            user_content.append(f"Image 1 — BEFORE (start of epoch, {image_camera}):")
            user_content.append(
                BinaryContent(
                    data=before_png_bytes,
                    media_type=_image_media_type(before_png_bytes),
                )
            )
            user_content.append(
                f"Image 2 — AFTER (current live scene, {image_camera}):"
            )
            user_content.append(
                BinaryContent(
                    data=after_png_bytes,
                    media_type=_image_media_type(after_png_bytes),
                )
            )
        elif after_png_bytes and not self.no_images:
            user_content.append(f"Current live scene ({image_camera}):")
            user_content.append(
                BinaryContent(
                    data=after_png_bytes,
                    media_type=_image_media_type(after_png_bytes),
                )
            )

        messages: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    SystemPromptPart(content=system_prompt),
                    UserPromptPart(
                        content=user_content if len(user_content) > 1 else user_text
                    ),
                ]
            )
        ]
        effective_overrides = self.model_overrides
        effective_reasoning_effort: str | None = None
        if "qwen" in self.model_name.lower():
            base_extra = (
                dict(effective_overrides.extra_body)
                if effective_overrides is not None
                and isinstance(effective_overrides.extra_body, dict)
                else {}
            )
            base_extra["chat_template_kwargs"] = {"enable_thinking": False}
            if effective_overrides is None:
                effective_overrides = ModelRequestOverrides(
                    extra_body=base_extra,
                    omit_reasoning_effort=True,
                )
            else:
                effective_overrides = replace(
                    effective_overrides,
                    extra_body=base_extra,
                    omit_reasoning_effort=True,
                )
        model_settings = build_model_settings(
            self.model,
            160,
            effective_reasoning_effort,
            parallel_tool_calls=False,
            overrides=effective_overrides,
        )
        if (
            self._session_id
            and self._inference_context is not None
            and getattr(self._inference_context, "supports_session_control", False)
        ):
            existing_headers = dict(model_settings.get("extra_headers") or {})
            existing_headers.setdefault("X-RUAInfer-Session-Id", self._session_id)
            model_settings["extra_headers"] = existing_headers
        model_settings["timeout"] = timeout_s
        request_params = ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
        )
        active_model = self._capture if self._capture is not None else self.model
        try:
            if self._cancel_event.is_set() or self._closed:
                return None, "cancelled"
            if self._capture is not None:
                self._capture.run_key = (run_id, 1)
            response = await asyncio.wait_for(
                active_model.request(messages, model_settings, request_params),
                timeout=timeout_s,
            )
        except asyncio.CancelledError:
            return None, "cancelled"
        except asyncio.TimeoutError:
            return None, "timeout"
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        finally:
            if self._capture is not None:
                self._capture.settle(
                    run_id, "Working-memory visual-diff compaction ended."
                )
            with self._active_lock:
                self._active_loop = None
                self._active_task = None

        texts = [
            part.content
            for part in getattr(response, "parts", ())
            if isinstance(part, TextPart) and isinstance(part.content, str)
        ]
        if not texts:
            return None, "empty_response"
        return "\n".join(texts), None

    def attach_capture(self, state: EnvState | None, conversation_id: str) -> None:
        """Wrap the underlying model in ``CapturingModel`` for ``planners.jsonl``."""
        if state is None or state.get_task() is None:
            self._capture = None
            return
        from rpent.session.planner_capture import CapturingModel

        self._capture = CapturingModel(self.model, state, conversation_id)

    def _resolved_tool_choice(self) -> str:
        if self.tool_choice is not None:
            return self.tool_choice
        if "qwen" in self.model_name.lower():
            return "auto"
        return "python"

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._active_lock:
            loop = self._active_loop
            task = self._active_task
        if loop is not None and task is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def set_session_id(self, session_id: str | None) -> None:
        """Bind current episode/session ID for upstream RUAInfer abort propagation."""
        self._session_id = session_id

    def cancel_turn(self) -> bool:
        """Cancel only the active submission turn, leaving future turns usable."""
        with self._active_lock:
            loop = self._active_loop
            task = self._active_task
            if not self._turn_in_progress and (
                loop is None or task is None or loop.is_closed()
            ):
                return False
            self._turn_cancel_event.set()
            if loop is not None and task is not None and not loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(task.cancel)
            ctx = self._inference_context
            sid = self._session_id
            if (
                ctx is not None
                and sid
                and getattr(ctx, "supports_session_control", False)
            ):
                ctx.abort_session(sid, role="planner", reason="cancel_turn")
            return True

    def close(self) -> None:
        self._closed = True
        self.cancel()
        self._submission.close()
        with self._run_lock:
            loop = self._submission_loop
            self._submission_loop = None
            if loop is not None:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:

                        async def drain_tasks() -> None:
                            await asyncio.gather(*pending, return_exceptions=True)

                        loop.run_until_complete(drain_tasks())
                    loop.run_until_complete(loop.shutdown_asyncgens())
                    loop.run_until_complete(loop.shutdown_default_executor())
                finally:
                    loop.close()

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        effective_timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(effective_timeout_s):
            raise ValueError("timeout_s must be finite")
        if self._cancel_event.is_set() or self._closed:
            return BackendTurnResult(
                code=None,
                status="cancelled",
                error="cancelled",
                elapsed_s=0.0,
            )
        with self._run_lock:
            if self._cancel_event.is_set() or self._closed:
                return BackendTurnResult(
                    code=None,
                    status="cancelled",
                    error="cancelled",
                    elapsed_s=0.0,
                )
            with self._active_lock:
                self._turn_cancel_event.clear()
                self._turn_in_progress = True
            try:
                if self._submission_loop is None:
                    self._submission_loop = asyncio.new_event_loop()
                return self._submission_loop.run_until_complete(
                    self._submit_turn_async(
                        turn=turn,
                        next_cell_index=next_cell_index,
                        system_prompt=system_prompt,
                        user_text=user_text,
                        images=images,
                        timeout_s=effective_timeout_s,
                    )
                )
            finally:
                with self._active_lock:
                    self._turn_in_progress = False

    async def _submit_turn_async(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float,
    ) -> BackendTurnResult:
        from pydantic_ai import (
            BinaryContent,
            ModelRequest,
            TextPart,
            ToolCallPart,
            ToolReturnPart,
        )
        from pydantic_ai.messages import ModelMessage, SystemPromptPart, UserPromptPart
        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.tools import ToolDefinition

        started = time.monotonic()
        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()
        with self._active_lock:
            self._active_loop = loop
            self._active_task = current_task
        self._submission.begin(turn=turn, next_cell_index=next_cell_index)

        user_content: list[Any] = [user_text]
        if images and not self.no_images:
            for img in images:
                if img.label:
                    user_content.append(img.label)
                user_content.append(
                    BinaryContent(
                        data=img.png_bytes,
                        media_type=_image_media_type(img.png_bytes),
                    )
                )

        messages: list[ModelMessage] = [
            ModelRequest(
                parts=[
                    SystemPromptPart(content=system_prompt),
                    UserPromptPart(
                        content=user_content if len(user_content) > 1 else user_text
                    ),
                ]
            )
        ]

        tool_choice_mode = self._resolved_tool_choice()
        effective_reasoning_effort: str | None = self.reasoning_effort
        effective_overrides = self.model_overrides
        if "qwen" in self.model_name.lower():
            base_extra = (
                dict(effective_overrides.extra_body)
                if effective_overrides is not None
                and isinstance(effective_overrides.extra_body, dict)
                else {}
            )
            if "chat_template_kwargs" not in base_extra:
                base_extra["chat_template_kwargs"] = {"enable_thinking": False}
            ctk = base_extra.get("chat_template_kwargs")
            thinking_enabled = (
                isinstance(ctk, dict) and ctk.get("enable_thinking") is True
            )
            if not thinking_enabled:
                effective_reasoning_effort = None
            if effective_overrides is None:
                effective_overrides = ModelRequestOverrides(
                    extra_body=base_extra,
                    omit_reasoning_effort=not thinking_enabled,
                )
            else:
                effective_overrides = replace(
                    effective_overrides,
                    extra_body=base_extra,
                    omit_reasoning_effort=(
                        effective_overrides.omit_reasoning_effort
                        or not thinking_enabled
                    ),
                )
        model_settings = build_model_settings(
            self.model,
            self.max_tokens,
            effective_reasoning_effort,
            parallel_tool_calls=False,
            overrides=effective_overrides,
        )
        if (
            self._session_id
            and self._inference_context is not None
            and getattr(self._inference_context, "supports_session_control", False)
        ):
            existing_headers = dict(model_settings.get("extra_headers") or {})
            existing_headers.setdefault("X-RUAInfer-Session-Id", self._session_id)
            model_settings["extra_headers"] = existing_headers
        if tool_choice_mode == "auto":
            model_settings["tool_choice"] = "auto"
        elif tool_choice_mode == "required":
            model_settings["tool_choice"] = "required"
        else:
            model_settings["tool_choice"] = [PYTHON_TOOL_NAME]

        request_params = ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name=PYTHON_TOOL_NAME,
                    description=PYTHON_TOOL_DESCRIPTION,
                    parameters_json_schema=dict(PYTHON_TOOL_SCHEMA),
                )
            ],
            allow_text_output=(tool_choice_mode == "auto"),
        )

        active_model = self._capture if self._capture is not None else self.model
        input_tokens = 0
        cached_input_tokens = 0
        output_tokens = 0
        requests = 0
        assistant_texts: list[str] = []
        run_id = f"stateless_turn_{turn:04d}"

        try:
            for attempt in range(1, self.max_repair_attempts + 1):
                if self._cancel_event.is_set():
                    return BackendTurnResult(
                        code=None,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="cancelled",
                        error="cancelled",
                        elapsed_s=time.monotonic() - started,
                    )
                if self._turn_cancel_event.is_set():
                    self._turn_cancel_event.clear()
                    return BackendTurnResult(
                        code=None,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="cancelled",
                        error="interrupted by async environment observer",
                        elapsed_s=time.monotonic() - started,
                        metadata={"observer_interrupted": True},
                    )

                estimated = estimate_request_input_tokens(
                    messages, model_request_parameters=request_params
                )
                if estimated > self.max_input_tokens:
                    raise InputTokenBudgetExceeded(
                        estimated_tokens=estimated, limit=self.max_input_tokens
                    )

                remaining = timeout_s - (time.monotonic() - started)
                if remaining <= 0:
                    return BackendTurnResult(
                        code=None,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="error",
                        error=f"API submission timed out after {timeout_s:g}s",
                        retryable=True,
                        elapsed_s=time.monotonic() - started,
                    )

                if self._capture is not None:
                    self._capture.run_key = (run_id, attempt)

                attempt_settings = model_settings.copy()
                attempt_settings["timeout"] = min(remaining, timeout_s)

                response = await asyncio.wait_for(
                    active_model.request(messages, attempt_settings, request_params),
                    timeout=remaining,
                )
                requests += 1
                usage = getattr(response, "usage", None)
                if usage is not None:
                    input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
                    cached_input_tokens += int(
                        getattr(usage, "cache_read_tokens", 0) or 0
                    )
                    output_tokens += int(getattr(usage, "output_tokens", 0) or 0)

                for part in response.parts:
                    if isinstance(part, TextPart) and part.content:
                        assistant_texts.append(part.content)

                finish_reason = getattr(response, "finish_reason", None)
                if finish_reason not in {"tool_call", "tool_calls", "stop", None}:
                    is_truncated = finish_reason == "length"
                    err_msg = (
                        "model response truncated (finish_reason=length)"
                        if is_truncated
                        else f"unexpected model finish_reason={finish_reason!r}"
                    )
                    return BackendTurnResult(
                        code=None,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="no_code",
                        error=err_msg,
                        assistant_text="\n".join(assistant_texts)
                        if assistant_texts
                        else None,
                        elapsed_s=time.monotonic() - started,
                        metadata={
                            "finish_reason": finish_reason,
                            "no_code_reason": (
                                "response_truncated"
                                if is_truncated
                                else "unexpected_finish_reason"
                            ),
                        },
                    )

                tool_calls = [
                    part for part in response.parts if isinstance(part, ToolCallPart)
                ]
                if len(tool_calls) != 1 or tool_calls[0].tool_name != PYTHON_TOOL_NAME:
                    return BackendTurnResult(
                        code=None,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="no_code",
                        error=(
                            "expected exactly one python tool call; "
                            f"got {[c.tool_name for c in tool_calls]}"
                        ),
                        assistant_text="\n".join(assistant_texts)
                        if assistant_texts
                        else None,
                        elapsed_s=time.monotonic() - started,
                    )

                call = tool_calls[0]
                raw_args = call.args
                if isinstance(raw_args, str):
                    try:
                        parsed_args: Any = json.loads(raw_args)
                    except json.JSONDecodeError:
                        receipt = {
                            "accepted": False,
                            "error": "arguments must be a valid JSON object",
                            "motion_attempted": False,
                        }
                        self._submission.attempts.append(
                            {"arguments": raw_args, "result": dict(receipt)}
                        )
                    else:
                        receipt = self._submission.submit(PYTHON_TOOL_NAME, parsed_args)
                elif isinstance(raw_args, dict):
                    receipt = self._submission.submit(PYTHON_TOOL_NAME, raw_args)
                else:
                    receipt = {
                        "accepted": False,
                        "error": "arguments must be a JSON object",
                        "motion_attempted": False,
                    }
                    self._submission.attempts.append(
                        {"arguments": raw_args, "result": dict(receipt)}
                    )

                if self._capture is not None:
                    cap_key = (run_id, attempt, call.tool_call_id)
                    cap_call = self._capture.calls.get(cap_key)
                    if cap_call is not None:
                        cap_call.start()
                        cap_call.finish(
                            "completed" if receipt.get("accepted") else "failed",
                            str(receipt.get("error", "")),
                        )
                        from rpent.session.planner_capture import sdk_payload

                        self._capture.state.update_tool_call(
                            cap_call.tool_call_id,
                            feedback=sdk_payload("rpent.submission_receipt", receipt),
                            missing={"feedback": None},
                        )

                if receipt.get("accepted") and self._submission.value is not None:
                    return BackendTurnResult(
                        code=self._submission.value["code"],
                        accepted_cell=dict(self._submission.accepted or {}),
                        tool_call_id=call.tool_call_id,
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        output_tokens=output_tokens,
                        requests=requests,
                        submission_attempts=tuple(self._submission.attempts),
                        status="completed",
                        assistant_text="\n".join(assistant_texts)
                        if assistant_texts
                        else None,
                        elapsed_s=time.monotonic() - started,
                    )

                messages.append(response)
                messages.append(
                    ModelRequest(
                        parts=[
                            ToolReturnPart(
                                tool_name=PYTHON_TOOL_NAME,
                                content=json.dumps(receipt, ensure_ascii=False),
                                tool_call_id=call.tool_call_id,
                            )
                        ]
                    )
                )

            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="no_code",
                error=(
                    f"model did not submit valid source after "
                    f"{self.max_repair_attempts} attempt(s)"
                ),
                assistant_text="\n".join(assistant_texts) if assistant_texts else None,
                elapsed_s=time.monotonic() - started,
            )
        except InputTokenBudgetExceeded:
            raise
        except asyncio.CancelledError:
            if self._turn_cancel_event.is_set() and not self._cancel_event.is_set():
                self._turn_cancel_event.clear()
                return BackendTurnResult(
                    code=None,
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_input_tokens,
                    output_tokens=output_tokens,
                    requests=requests,
                    submission_attempts=tuple(self._submission.attempts),
                    status="cancelled",
                    error="interrupted by async environment observer",
                    elapsed_s=time.monotonic() - started,
                    metadata={"observer_interrupted": True},
                )
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="cancelled",
                error="cancelled",
                elapsed_s=time.monotonic() - started,
            )
        except asyncio.TimeoutError:
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=f"API submission timed out after {timeout_s:g}s",
                retryable=True,
                elapsed_s=time.monotonic() - started,
            )
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                status_code = getattr(
                    getattr(exc, "response", None), "status_code", None
                )
            if isinstance(status_code, int):
                is_retryable = status_code == 429 or 500 <= status_code < 600
            else:
                is_retryable = isinstance(
                    exc, (TimeoutError, ConnectionError)
                ) or is_transient_error_text(err_text)
            err_meta: dict[str, Any] = {
                "status_code": status_code,
                "non_retryable": not is_retryable,
            }
            if status_code == 400:
                ctx_meta = _parse_context_length_error(err_text)
                if ctx_meta is not None:
                    err_meta.update(ctx_meta)
            return BackendTurnResult(
                code=None,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                requests=requests,
                submission_attempts=tuple(self._submission.attempts),
                status="error",
                error=err_text,
                retryable=is_retryable,
                elapsed_s=time.monotonic() - started,
                metadata=err_meta,
            )
        finally:
            if self._capture is not None:
                self._capture.settle(run_id, "Stateless submission turn ended.")
            self._submission.close()
            self._turn_cancel_event.clear()
            with self._active_lock:
                self._active_loop = None
                self._active_task = None
