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

"""Bridge external streamable-HTTP MCP servers onto :class:`Toolkit`.

Every external MCP tool is registered under ``<server>__<tool>``, so all online
planners (``api``, ``claude_code``, ``codex``, and ``gemini_cli``) share one
transport, timeout, cancellation, filtering, and capture path.

By default (``sync_with_robot=False``), remote tools register with
``lock_group=None``, ``observation_mode="none"``, and
``uncertain_on_error=False`` so they execute in parallel with robot actions
without blocking the ``"robot"`` lock, triggering camera captures, or marking
robot episode state uncertain on remote transport errors. Remote
``ToolAnnotations`` are imported onto :class:`ToolSpec` cleanly. Setting
``sync_with_robot=True`` registers them with ``readonly=False``,
``exclusive=True``, ``lock_group="robot"``, ``observation_mode="auto"``,
``preserve_result=True``, and ``uncertain_on_error=True``.
"""

from __future__ import annotations

import asyncio
import base64
import builtins
import contextlib
import json
import math
import os
import threading
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, create_model, model_validator

from rpent.tools.base import MAX_TOOL_TEXT_BYTES, Tool, ToolResult, ToolSpec
from rpent.tools.execution import ToolCancelled, _ToolOperation, current_tool_operation
from rpent.tools.media import CameraMetadata
from rpent.tools.protocol import BaseToolProvider
from rpent.utils.image import infer_image_media_type, png_shape, read_image_shape
from rpent.utils.logging import get_logger
from rpent.utils.mcp_servers import ALL_TOOLS, McpServerSpec

if TYPE_CHECKING:
    from mcp.types import CallToolResult, ImageContent

    from rpent.tools.toolkit import Toolkit

logger = get_logger("mcp_tools")

#: Marks an optional argument the model did not send, so it is not forwarded
#: to the remote server as an explicit ``null``.
_OMITTED = object()

#: Default response deadline for one MCP request. The environment variable
#: ``MCP_CALL_TIMEOUT_S`` overrides it.
DEFAULT_CALL_TIMEOUT_S = 60.0

_BASE_MODEL_ATTRS = frozenset(dir(BaseModel))

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}

__all__ = [
    "DEFAULT_CALL_TIMEOUT_S",
    "McpToolProvider",
    "call_timeout_s",
    "cap_result_text",
    "list_remote_tools",
    "mcp_tool_name",
    "register_mcp_servers",
    "register_mcp_tools",
    "run_remote",
]


def mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Build the injective ``<server>__<tool>`` Toolkit name for a remote tool."""
    return f"{server_name}__{tool_name}"


class McpToolProvider(BaseToolProvider):
    """Composable :class:`ToolProvider` mounting tools from external MCP servers."""

    def __init__(
        self,
        servers: Sequence[McpServerSpec],
        *,
        selected_tools: Mapping[str, Sequence[str]] | None = None,
        sync_with_robot: bool | None = None,
        name: str = "mcp",
    ) -> None:
        super().__init__(name)
        seen: set[str] = set()
        for spec in servers:
            if spec.name in seen:
                raise ValueError(f"Duplicate MCP server name: {spec.name!r}")
            seen.add(spec.name)
        self._servers = tuple(servers)
        self._selected_tools = (
            {k: tuple(dict.fromkeys(v)) for k, v in selected_tools.items()}
            if selected_tools is not None
            else None
        )
        self._sync_override = sync_with_robot
        self._discovery_lock = threading.Lock()
        self._cached_tools: tuple[Tool, ...] | None = None
        self._empty_servers: frozenset[str] = frozenset()

    @property
    def server_names(self) -> tuple[str, ...]:
        """Return the server names managed by this provider."""
        if self._selected_tools is not None:
            return tuple(self._selected_tools)
        return tuple(spec.name for spec in self._servers)

    def attached_server_names(self, mounted_orig_names: Collection[str]) -> set[str]:
        """Return server names whose tools were mounted (or explicitly empty)."""
        attached: set[str] = set()
        for server_name in self.server_names:
            prefix = f"{server_name}__"
            if any(name.startswith(prefix) for name in mounted_orig_names):
                attached.add(server_name)
            elif server_name in self._empty_servers:
                attached.add(server_name)
        return attached

    def close(self) -> None:
        """Clear cached tool declarations on teardown."""
        with self._discovery_lock:
            self._cached_tools = None
            self._empty_servers = frozenset()

    def tools(self) -> Sequence[Tool]:
        """Discover (once) and return bound :class:`Tool` declarations for all servers."""
        with self._discovery_lock:
            if self._cached_tools is not None:
                return self._cached_tools

            if self._selected_tools is not None:
                by_name = {server.name: server for server in self._servers}
                unknown_servers = sorted(set(self._selected_tools) - set(by_name))
                if unknown_servers:
                    declared = sorted(by_name) or "none"
                    raise ValueError(
                        f"cannot register MCP tools from undeclared server(s) "
                        f"{unknown_servers}; declared servers: {declared}"
                    )
                entries: list[tuple[McpServerSpec, Sequence[str] | None, bool]] = []
                for server_name, names in self._selected_tools.items():
                    spec = by_name[server_name]
                    if spec.tools != ALL_TOOLS:
                        allowed = set(spec.tools)
                        disallowed = [item for item in names if item not in allowed]
                        if disallowed:
                            raise ValueError(
                                f"cannot register MCP tool(s) {disallowed} from "
                                f"{server_name!r}: not allowed by "
                                f"mcp_servers.{server_name}.tools "
                                f"(allowed: {list(spec.tools)})"
                            )
                    sync = (
                        spec.sync_with_robot
                        if self._sync_override is None
                        else self._sync_override
                    )
                    entries.append((spec, names, sync))
            else:
                entries = [
                    (
                        spec,
                        None if spec.tools == ALL_TOOLS else spec.tools,
                        spec.sync_with_robot
                        if self._sync_override is None
                        else self._sync_override,
                    )
                    for spec in self._servers
                ]

            declarations: list[Tool] = []
            seen_fold: set[str] = set()
            empty_servers: set[str] = set()
            for spec, selected, sync in entries:
                if selected is not None and not selected:
                    empty_servers.add(spec.name)
                    continue
                discovered = list_remote_tools(spec)
                remote = {item.name: item for item in discovered}
                if selected is None:
                    names = [item.name for item in discovered]
                else:
                    missing = [item for item in selected if item not in remote]
                    if missing:
                        raise ValueError(
                            f"mcp_servers.{spec.name} did not expose tool(s) {missing}; "
                            f"available: {sorted(remote) or 'none'}"
                        )
                    names = list(selected)
                if not names:
                    empty_servers.add(spec.name)

                for remote_name in names:
                    published_name = mcp_tool_name(spec.name, remote_name)
                    if published_name.casefold() in seen_fold:
                        raise ValueError(
                            f"cannot register MCP tool {published_name!r} from "
                            f"{spec.name!r}: duplicate tool name"
                        )
                    seen_fold.add(published_name.casefold())
                    declarations.append(
                        _registered_tool(
                            spec,
                            remote[remote_name],
                            published_name=published_name,
                            sync_with_robot=sync,
                        )
                    )

            self._empty_servers = frozenset(empty_servers)
            self._cached_tools = tuple(declarations)
            return self._cached_tools


def _attached_mcp_servers(toolkit: Toolkit) -> set[str]:
    attached: set[str] = set()
    for provider in toolkit.providers:
        if isinstance(provider, McpToolProvider):
            attached.update(
                provider.attached_server_names(toolkit.provider_mounted_names(provider))
            )
    return attached


def register_mcp_servers(
    toolkit: Toolkit,
    servers: Sequence[McpServerSpec],
) -> tuple[str, ...]:
    """Register every unattached server in ``servers`` onto ``toolkit``.

    Servers already registered via :func:`register_mcp_tools` or a mounted
    :class:`McpToolProvider` are skipped so a robot integration can customize
    one server while still accepting shared servers from ``--mcp-config``.

    Args:
        toolkit: The robot Toolkit receiving the tools.
        servers: Validated server specs, usually ``RunConfig.mcp_servers``.

    Returns:
        The registered ``<server>__<tool>`` names, in declaration order.
    """
    attached = _attached_mcp_servers(toolkit)
    pending = [spec for spec in servers if spec.name not in attached]
    if not pending:
        return ()
    provider = McpToolProvider(pending)
    try:
        return toolkit.mount(provider)
    except BaseException:
        with contextlib.suppress(Exception):
            provider.close()
        raise


def register_mcp_tools(
    toolkit: Toolkit,
    servers: Sequence[McpServerSpec],
    *,
    tools: Mapping[str, Sequence[str]],
    sync_with_robot: bool | None = None,
) -> tuple[str, ...]:
    """Register selected remote tools from ``servers`` on ``toolkit``.

    YAML ``spec.tools`` remains the upper-bound allowlist: requesting an unknown
    server, a tool excluded by ``spec.tools`` or missing on the remote server,
    or a name that collides case-insensitively with an existing tool raises
    ``ValueError``. Servers registered here are skipped by
    :func:`register_mcp_servers` so robot code keeps control of their tool
    subset and ``sync_with_robot`` setting.

    Args:
        toolkit: The robot Toolkit receiving the tools.
        servers: Candidate specs, usually ``RunConfig.mcp_servers``.
        tools: Server name to the remote tool names to register. Servers not
            listed are ignored.
        sync_with_robot: Override ``spec.sync_with_robot`` for these tools when
            not ``None``.

    Returns:
        The registered ``<server>__<tool>`` tool names, in the order given.
    """
    provider = McpToolProvider(
        servers,
        selected_tools=tools,
        sync_with_robot=sync_with_robot,
    )
    try:
        return toolkit.mount(provider)
    except BaseException:
        with contextlib.suppress(Exception):
            provider.close()
        raise


def _extract_mcp_annotations(tool: Any) -> dict[str, bool | None]:
    """Safely extract MCP ``ToolAnnotations`` booleans without crashing on slots."""
    raw = getattr(tool, "annotations", None)
    if raw is None:
        return {
            "readOnlyHint": None,
            "destructiveHint": None,
            "idempotentHint": None,
            "openWorldHint": None,
        }
    if isinstance(raw, Mapping):
        mapping: Mapping[str, Any] = raw
    else:
        mapping = {
            key: getattr(raw, key, None)
            for key in (
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            )
        }
    return {
        key: mapping.get(key) if isinstance(mapping.get(key), bool) else None
        for key in (
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        )
    }


def _registered_tool(
    spec: McpServerSpec,
    tool: Any,
    *,
    published_name: str,
    sync_with_robot: bool,
) -> Tool:
    """Wrap one remote tool descriptor as a native Toolkit declaration."""
    schema = tool.inputSchema or {"type": "object", "properties": {}}
    hints = _extract_mcp_annotations(tool)
    remote_readonly = hints["readOnlyHint"]
    if sync_with_robot:
        readonly = False
        exclusive: bool | None = True
        lock_group: Literal["robot", "workspace"] | None = "robot"
        observation_mode: Literal["none", "auto", "full"] = "auto"
        uncertain_on_error: bool | None = True
    else:
        # Keep local scheduling unlocked and never mark robot state uncertain
        # when an external non-synced MCP server fails, while honoring MCP
        # ToolAnnotations defaults.
        readonly = False if remote_readonly is None else remote_readonly
        exclusive = False
        lock_group = None
        observation_mode = "none"
        uncertain_on_error = False
    destructive = (
        False
        if readonly
        else (True if hints["destructiveHint"] is None else hints["destructiveHint"])
    )
    idempotent = (
        (True if readonly else False)
        if hints["idempotentHint"] is None
        else hints["idempotentHint"]
    )
    open_world = True if hints["openWorldHint"] is None else hints["openWorldHint"]

    return ToolSpec(
        name=published_name,
        description=tool.description or "",
        args_schema=_args_model(published_name, schema),
        _input_schema=schema,
        readonly=readonly,
        exclusive=exclusive,
        lock_group=lock_group,
        observation_mode=observation_mode,
        preserve_result=sync_with_robot,
        uncertain_on_error=uncertain_on_error,
        destructive=destructive,
        idempotent=idempotent,
        open_world=open_world,
        # Keep the remote server authoritative for exotic/non-2020-12 schemas.
        _validate_json_schema=False,
    ).bind(_make_handler(spec, tool.name))


def _args_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Build the validator Toolkit applies to the remote tool's arguments.

    The remote ``inputSchema`` stays authoritative: this model only rejects
    what the schema rejects. Additional properties are accepted unless the
    schema sets ``additionalProperties: false``, nullable and multi-type
    properties keep every type the schema allows, and nested shapes stay
    permissive.

    Properties pydantic reserves cannot become model fields; see
    :func:`_can_be_a_field`. They are accepted as extras and forwarded
    unchanged, leaving their type and required checks to the server.
    """
    required = set(schema.get("required") or ())
    properties = schema.get("properties") or {}
    fields = {
        prop: (
            _argument_annotation(prop_schema),
            ... if prop in required else _OMITTED,
        )
        for prop, prop_schema in properties.items()
        if _can_be_a_field(prop)
    }
    declared = frozenset(properties)

    def _reject_undeclared(value: Any) -> Any:
        if schema.get("additionalProperties") is False and isinstance(value, dict):
            undeclared = sorted(set(value) - declared)
            if undeclared:
                raise ValueError(
                    f"undeclared argument(s) {undeclared}: the remote schema "
                    "sets additionalProperties: false"
                )
        return value

    return create_model(
        f"{name}Args",
        __config__=ConfigDict(extra="allow", allow_inf_nan=False),
        __validators__={
            "reject_undeclared": model_validator(mode="before")(_reject_undeclared)
        },
        **fields,
    )


def _can_be_a_field(name: str) -> bool:
    """Whether ``create_model`` can declare ``name`` as a field.

    Pydantic reserves ``BaseModel`` members (``model_dump``, ``model_validate``,
    ``schema``, ``copy``) and leading underscores. Those arguments stay valid
    for the remote server and are forwarded as extras instead.
    """
    return not name.startswith("_") and name not in _BASE_MODEL_ATTRS


def _argument_annotation(schema: Any) -> Any:
    """Map a JSON-Schema property onto the annotation Toolkit validates."""
    if not isinstance(schema, dict):
        return Any
    enum_values = schema.get("enum")
    if (
        isinstance(enum_values, list)
        and enum_values
        and all(isinstance(item, (str, int, bool, type(None))) for item in enum_values)
    ):
        return Literal[tuple(enum_values)]
    kind = schema.get("type")
    if isinstance(kind, list):
        kinds = [item for item in kind if item != "null"]
        if not kinds:
            return Any
        annotations = tuple(_kind_annotation(item, schema) for item in kinds)
        annotation = annotations[0] if len(annotations) == 1 else Union[annotations]
        return Optional[annotation] if len(kinds) != len(kind) else annotation
    return _kind_annotation(kind, schema)


def _kind_annotation(kind: Any, schema: dict[str, Any]) -> Any:
    """Map one JSON-Schema ``type`` value onto a Python annotation."""
    if kind == "array":
        return list[_argument_annotation(schema.get("items"))]
    if kind == "object":
        return dict[str, Any]
    return _JSON_TYPES.get(kind, Any)


def _make_handler(spec: McpServerSpec, name: str) -> Callable[..., ToolResult]:
    """Build the synchronous Toolkit handler for one remote tool."""

    def handler(**arguments: Any) -> ToolResult:
        sent = {key: value for key, value in arguments.items() if value is not _OMITTED}
        result = _call_remote_tool(spec, name, sent)
        return _tool_result(result)

    return handler


async def _list_tools(session: Any, *, timeout_s: float) -> list[Any]:
    """Fetch every page of ``tools/list`` within one request deadline."""

    async def collect() -> list[Any]:
        tools: list[Any] = []
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            page = await session.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor or cursor in seen:
                return tools
            seen.add(cursor)

    try:
        return await asyncio.wait_for(collect(), timeout=timeout_s)
    except asyncio.TimeoutError:
        raise TimeoutError(f"tools/list did not finish within {timeout_s:g}s") from None


def list_remote_tools(spec: McpServerSpec) -> list[Any]:
    """Fetch every tool descriptor a server exposes, following pagination."""
    deadline = call_timeout_s(spec)
    return _run_remote(spec, lambda session: _list_tools(session, timeout_s=deadline))


def _call_remote_tool(spec: McpServerSpec, name: str, arguments: dict[str, Any]) -> Any:
    """Call one remote tool and return the MCP result object."""

    async def call(session: Any) -> Any:
        return await session.call_tool(name, arguments)

    return _run_remote(spec, call)


def _mcp_client() -> tuple[Any, Any]:
    """Import the MCP client lazily so importing ``rpent`` stays light."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    return ClientSession, streamablehttp_client


def call_timeout_s(spec: McpServerSpec | None = None) -> float:
    """Return the response deadline for one MCP request.

    Precedence: per-server ``spec.timeout_s`` (YAML) > ``MCP_CALL_TIMEOUT_S``
    environment variable > :data:`DEFAULT_CALL_TIMEOUT_S` (60 seconds).
    """
    if spec is not None and spec.timeout_s is not None:
        return spec.timeout_s
    raw = os.environ.get("MCP_CALL_TIMEOUT_S")
    if raw is None:
        return DEFAULT_CALL_TIMEOUT_S
    try:
        timeout_s = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"MCP_CALL_TIMEOUT_S must be a number of seconds, got {raw!r}"
        ) from exc
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(
            f"MCP_CALL_TIMEOUT_S must be a positive finite number, got {raw!r}"
        )
    return timeout_s


def _exception_group_types() -> tuple[type[BaseException], ...]:
    """Return the exception-group types task groups raise on this Python."""
    builtin_group = getattr(builtins, "BaseExceptionGroup", None)
    if builtin_group is not None:
        return (builtin_group,)
    try:  # pragma: no cover - Python 3.10
        from exceptiongroup import BaseExceptionGroup
    except ImportError:  # pragma: no cover - keep the raw group text
        return ()
    return (BaseExceptionGroup,)  # pragma: no cover - Python 3.10


_EXCEPTION_GROUP_TYPES = _exception_group_types()


def _leaf_error(exc: BaseException) -> BaseException:
    """Unwrap nested transport ``ExceptionGroup`` wrappers without hiding fatal exits."""
    if not isinstance(exc, _EXCEPTION_GROUP_TYPES):
        return exc
    leaves: list[BaseException] = []
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if isinstance(current, _EXCEPTION_GROUP_TYPES):
            stack.extend(reversed(current.exceptions))
        else:
            leaves.append(current)
    for leaf in leaves:
        if not isinstance(leaf, (Exception, asyncio.CancelledError)):
            return leaf
    for leaf in leaves:
        if isinstance(leaf, Exception):
            return leaf
    return leaves[0] if leaves else RuntimeError(str(exc))


async def run_remote(
    spec: McpServerSpec,
    action: Callable[[Any], Awaitable[Any]],
    *,
    operation: _ToolOperation | None = None,
) -> Any:
    """Run one action on a fresh MCP session with timeout and cancellation.

    Each call opens its own session and bounds ``initialize``, ``tools/list``,
    and ``tools/call`` by ``spec.timeout_s`` if set, else ``MCP_CALL_TIMEOUT_S``
    (60 seconds by default). The session closes with ``terminate_on_close=False``
    so timed-out or cancelled calls return immediately instead of waiting on a
    remote ``DELETE`` handshake. When ``operation`` is provided,
    ``Toolkit.cancel_active_and_wait`` cancels the active asyncio task immediately.
    """
    if operation is not None and operation.cancel_event.is_set():
        raise ToolCancelled("tool operation interrupted")

    ClientSession, streamablehttp_client = _mcp_client()
    headers = dict(spec.headers) or None
    timeout = timedelta(seconds=call_timeout_s(spec))
    # Keep the HTTP read timeout slightly above ClientSession's deadline so
    # ClientSession raises a single timeout error instead of racing with
    # httpx.ReadTimeout inside anyio's TaskGroup, while allowing
    # MCP_CALL_TIMEOUT_S values above mcp's 300 s default.
    sse_read_timeout = timeout + timedelta(seconds=5)

    loop = asyncio.get_running_loop()
    task = asyncio.current_task(loop)
    unregister: Callable[[], None] | None = None
    if operation is not None and task is not None:

        def _request_cancel() -> None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

        unregister = operation.on_cancel(_request_cancel)

    try:
        async with streamablehttp_client(
            spec.url,
            headers=headers,
            timeout=timeout,
            sse_read_timeout=sse_read_timeout,
            terminate_on_close=False,
        ) as (read, write, _):
            async with ClientSession(
                read, write, read_timeout_seconds=timeout
            ) as session:
                await session.initialize()
                return await action(session)
    except asyncio.CancelledError:
        if operation is not None and operation.cancel_event.is_set():
            raise ToolCancelled("tool operation interrupted") from None
        raise
    except _EXCEPTION_GROUP_TYPES as exc:
        if operation is not None and operation.cancel_event.is_set():
            raise ToolCancelled("tool operation interrupted") from None
        raise _leaf_error(exc) from None
    finally:
        if unregister is not None:
            unregister()


def _run_remote(spec: McpServerSpec, action: Callable[[Any], Awaitable[Any]]) -> Any:
    """Run :func:`run_remote` to completion from synchronous toolkit code.

    Captures the active :class:`_ToolOperation` before running (including when
    marshalled to a helper thread from an already-running event loop) so
    cancellation interrupts in-flight requests cleanly.
    """
    operation = current_tool_operation()

    def run() -> Any:
        return asyncio.run(run_remote(spec, action, operation=operation))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run()

    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = run()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            outcome["error"] = exc

    thread = threading.Thread(target=target, name=f"mcp-{spec.name}", daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _decode_image(block: ImageContent) -> tuple[bytes, CameraMetadata] | None:
    """Only forward images whose encoded header matches the declared media type."""
    if block.mimeType not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        return None
    try:
        raw = base64.b64decode("".join(block.data.split()), validate=True)
    except ValueError as exc:
        logger.warning(
            "MCP tool returned %s with invalid base64: %s", block.mimeType, exc
        )
        return None
    if block.mimeType == "image/png":
        shape = png_shape(raw)
    elif infer_image_media_type(raw) == block.mimeType:
        shape = read_image_shape(raw)
    else:
        return None
    if shape is None:
        return None
    return raw, CameraMetadata(
        camera=None,
        step=None,
        image_shape=shape,
        media_type=block.mimeType,
        kind="tool_image",
    )


def cap_result_text(text: str, limit: int = MAX_TOOL_TEXT_BYTES) -> str:
    """Bound an external text payload to ``limit`` UTF-8 bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    suffix = "\n[truncated]"
    budget = limit - len(suffix.encode("utf-8"))
    if budget < 0:
        return encoded[:limit].decode("utf-8", errors="ignore")
    return encoded[:budget].decode("utf-8", errors="ignore") + suffix


def _bounded_json(value: Any) -> Any:
    """Keep a JSON value as data when it fits; otherwise keep capped JSON text."""
    serialized = json.dumps(value)
    if len(serialized.encode("utf-8")) <= MAX_TOOL_TEXT_BYTES:
        return value
    return cap_result_text(serialized)


def _block_metadata(block: Any) -> dict[str, Any]:
    """Describe a non-forwarded result block without its raw payload."""
    metadata = block.model_dump(mode="json", exclude_none=True)
    for mapping in (metadata, metadata.get("resource")):
        if isinstance(mapping, dict):
            for key in ("data", "blob", "text"):
                mapping.pop(key, None)
    metadata["notice"] = "unsupported or invalid content omitted"
    return metadata


def _tool_result(result: CallToolResult) -> ToolResult:
    """Separate images from bounded text and metadata in one pass."""
    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    images: list[tuple[bytes, CameraMetadata]] = []
    for block in result.content:
        if block.type == "text":
            texts.append(block.text)
            continue
        if block.type == "image" and (image := _decode_image(block)) is not None:
            images.append(image)
            continue
        blocks.append(_block_metadata(block))

    payload: dict[str, Any] = {}
    joined_text = cap_result_text("\n".join(texts)) if texts else ""
    if blocks:
        payload["content"] = _bounded_json(blocks)
    if result.structuredContent is not None:
        payload["structured_content"] = _bounded_json(result.structuredContent)
    if result.isError:
        payload["error"] = joined_text or "MCP tool reported an error"
    elif joined_text:
        payload["text"] = joined_text
    return ToolResult.from_images(payload, images)
