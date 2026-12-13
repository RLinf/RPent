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

"""In-process streamable-HTTP MCP server that wraps a :class:`Toolkit`.

Codex and Gemini CLI connect to the same streamable-HTTP MCP bridge through
their respective server configuration. This module builds an MCP
:class:`~mcp.server.lowlevel.Server` and serves it through a
:class:`~mcp.server.streamable_http_manager.StreamableHTTPSessionManager`
on a background uvicorn thread — no separate subprocess, no second
``Toolkit`` instance.

Usage::

    server = HttpMcpServer(toolkit)
    server.start()  # binds 127.0.0.1 on a free port
    mcp_url = server.url  # e.g. "http://127.0.0.1:54321/mcp/"
    ...
    server.stop()
"""

from __future__ import annotations

import asyncio
import base64
import socket
import threading
from collections.abc import Callable
from typing import Any

import httpx
import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from rpent.planner.base import execute_tool
from rpent.session import MissingInfo, Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import ToolResult
from rpent.tools.base import finish_payload
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

logger = get_logger("http_mcp_server")

SERVER_NAME = "rpent"


def mcp_result(result: ToolResult) -> dict[str, Any]:
    """Convert native results to MCP text and PNG blocks at the adapter boundary."""
    return {
        "content": [
            {"type": "text", "text": result.to_text()},
            *[
                {
                    "type": "image",
                    "data": base64.b64encode(data).decode("ascii"),
                    "mimeType": "image/png",
                }
                for data in result.images
            ],
        ],
        "isError": result.is_error,
    }


def _strip_mcp_prefix(name: str) -> str:
    """``mcp__rpent__mcp_list_dir`` -> ``mcp_list_dir`` ; passthrough."""
    prefix = f"mcp__{SERVER_NAME}__"
    if name.startswith(prefix):
        return name[len(prefix) :]
    return name


def build_mcp_server(
    toolkit: Toolkit,
    on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None,
    conditional_session: Any | None = None,
) -> Server:
    """Expose native declarations through MCP, with Toolkit owning validation.

    The optional observer receives actual tool results on the server event loop;
    consumers must marshal updates to their own loop without blocking this one.
    """
    mcp_app: Server = Server(SERVER_NAME, version="0.1.0")
    finished = False

    @mcp_app.list_tools()
    async def _list_tools() -> list[types.Tool]:
        tools: list[types.Tool] = []
        for declaration in toolkit.list_tools():
            tools.append(
                types.Tool(
                    name=declaration.name,
                    description=str(declaration.description),
                    inputSchema=substitute(declaration.input_schema),
                )
            )
        if conditional_session is not None:
            tools.extend(
                types.Tool(name=name, description=description, inputSchema=schema)
                for name, description, schema in conditional_session.list_tools()
            )
        return tools

    @mcp_app.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        nonlocal finished
        lookup = _strip_mcp_prefix(name)
        arguments = arguments or {}
        state = toolkit.optional_state
        if finished:
            tr = ToolResult(data={"error": "The agent session has already finished."})
            result = types.CallToolResult(**mcp_result(tr))
        elif state is None or state.get_task() is None:
            if conditional_session is None:
                tr = await execute_tool(toolkit, lookup, arguments)
            else:
                tr = await _execute_conditional(conditional_session, lookup, arguments)
            result = types.CallToolResult(**mcp_result(tr))
        else:
            meta = mcp_app.request_context.meta
            bridge_id = (
                meta.model_dump().get("codex_bridge_mcp_call_id")
                if meta is not None
                else None
            )
            tool_id = state.register_tool_call(
                planner_id=None,
                origin="unknown",
                name=lookup,
                arguments=Payload("mcp.tool_args", arguments, completeness="complete"),
                source_ids={"codex_bridge_mcp_call_id": bridge_id}
                if isinstance(bridge_id, str)
                else {},
                missing={
                    "planner_id": MissingInfo(
                        "pending", "Waiting for native trace association."
                    ),
                    "raw_result": MissingInfo("pending", "Waiting for execution."),
                    "feedback": MissingInfo("pending", "Waiting for the MCP adapter."),
                },
            )
            capture = ToolCallCapture(state, tool_id)
            is_control = (
                conditional_session is not None
                and conditional_session.is_control(lookup)
            )
            with capture.bind():
                if is_control:
                    capture.start()
                try:
                    tr = (
                        await _execute_conditional(
                            conditional_session, lookup, arguments
                        )
                        if conditional_session is not None
                        else await execute_tool(toolkit, lookup, arguments)
                    )
                    result = types.CallToolResult(**mcp_result(tr))
                except BaseException as exc:
                    if not capture.finished and not capture.deferred:
                        capture.finish(
                            "cancelled"
                            if isinstance(
                                exc, (asyncio.CancelledError, KeyboardInterrupt)
                            )
                            else "failed",
                            f"{type(exc).__name__}: {exc}",
                        )
                    state.update_tool_call(
                        tool_id,
                        missing={
                            "feedback": MissingInfo(
                                "not_recorded", "MCP adapter did not return feedback."
                            )
                        },
                    )
                    raise
                if not capture.finished and not capture.deferred:
                    if is_control:
                        capture.result(Payload("mcp.conditional_result", tr.to_dict()))
                        capture.finish(
                            "failed" if tr.is_error else "completed",
                            str(tr.data.get("error", "")),
                        )
                    else:
                        capture.finish("failed", str(tr.data.get("error", "")))
                state.update_tool_call(
                    tool_id,
                    feedback=Payload(
                        "mcp.call_tool_result",
                        result.model_dump(
                            mode="json", by_alias=True, exclude_none=True
                        ),
                        completeness="complete",
                        base64_paths={
                            f"/content/{index}/data": ""
                            for index, content in enumerate(result.content)
                            if isinstance(content, types.ImageContent)
                        },
                    ),
                    missing={"feedback": None},
                )
        if finish_payload(lookup, tr.data, is_error=tr.is_error) is not None:
            finished = True
        if on_tool_result is not None:
            on_tool_result(lookup, arguments, tr)
        return result

    return mcp_app


async def _execute_conditional(
    conditional_session: Any, name: str, arguments: dict[str, Any]
) -> ToolResult:
    """Run a conditional-session call and drain it if MCP cancels its request."""
    task = asyncio.create_task(
        asyncio.to_thread(conditional_session.execute_tool, name, arguments)
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await asyncio.to_thread(conditional_session.cancel_active_and_wait)
        finally:
            await asyncio.gather(task, return_exceptions=True)
        raise


def _build_asgi_app(
    toolkit: Toolkit,
    on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None,
    conditional_session: Any | None = None,
) -> Any:
    """Build a raw ASGI3 app wrapping an MCP ``Server`` + streamable HTTP."""
    session_manager = StreamableHTTPSessionManager(
        app=build_mcp_server(toolkit, on_tool_result, conditional_session),
        stateless=True,
        json_response=True,
    )

    # minimal ASGI wrapper
    async def asgi_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    async with session_manager.run():
                        await send({"type": "lifespan.startup.complete"})
                        shutdown_event = await receive()
                        # Use an explicit check rather than ``assert`` —
                        # ``python -O`` strips asserts and would turn a
                        # protocol violation into a silent mis-handle.
                        if shutdown_event["type"] != "lifespan.shutdown":
                            break
                        await send({"type": "lifespan.shutdown.complete"})
                    break
                elif event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    break
            return
        if scope["type"] == "http":
            await session_manager.handle_request(scope, receive, send)

    return asgi_app


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _wait_for_ready(url: str, *, timeout_s: float) -> None:
    """POST an MCP ``initialize`` request, retrying connection failures."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "hc", "version": "0"},
        },
    }
    transport = httpx.HTTPTransport(retries=10)
    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_s, connect=2),
        trust_env=False,
    ) as c:
        resp = c.post(url, json=body, headers={"Accept": "application/json"})
        body_preview = resp.text[:200]
        if not (resp.is_success and "result" in resp.json()):
            raise RuntimeError(
                f"HttpMcpServer not ready: code: {resp.status_code}; content: {body_preview}"
            )


class HttpMcpServer:
    """Run an in-process streamable-HTTP MCP server over a Toolkit.

    The server runs on a background daemon thread with its own asyncio loop;
    callers must invoke :meth:`start` before reading :attr:`url` and
    :meth:`stop` to release the port before the process exits.
    """

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        path: str = "/mcp",
        on_tool_result: Callable[[str, dict[str, Any], ToolResult], None] | None = None,
        conditional_session: Any | None = None,
    ) -> None:
        self._toolkit = toolkit
        self._on_tool_result = on_tool_result
        self._conditional_session = conditional_session
        self._host = host
        self._port = port or _pick_free_port(host)
        self._path = path if path.startswith("/") else f"/{path}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}{self._path}/"

    def start(self, *, ready_timeout_s: float = 30.0) -> str:
        """Launch uvicorn in a background thread and block until it's serving."""
        if self._thread is not None:
            return self.url

        app = _build_asgi_app(
            self._toolkit, self._on_tool_result, self._conditional_session
        )

        config = uvicorn.Config(
            app,
            host=self._host,
            port=self._port,
            log_level="warning",
            access_log=False,
            lifespan="on",
        )
        self._server = uvicorn.Server(config)

        self._thread = threading.Thread(
            target=self._server.run, name="mcp-http-server", daemon=True
        )
        self._thread.start()

        _wait_for_ready(self.url, timeout_s=ready_timeout_s)
        logger.info("HttpMcpServer ready at %s", self.url)
        return self.url

    def stop(self, *, timeout_s: float = 5.0) -> bool:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                logger.warning(
                    "HttpMcpServer thread did not exit within %.1fs; "
                    "leaving references intact",
                    timeout_s,
                )
                return False
        self._server = None
        self._thread = None
        return True
