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

"""Native tool execution boundary shared by dsh runtime integration layers."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from rpent.evaluation import write_json_atomic
from rpent.planner.utils import http_mcp_server
from rpent.session import EnvState
from rpent.tools import Tool, Toolkit, ToolResult


def _business_error_hash(result: ToolResult) -> str | None:
    """Hash the complete refusal text; images are checked separately."""
    try:
        text = ToolResult(data=http_mcp_server.structured_tool_data(result)).to_text()
        # The runtime delivers MCP errors as text. A truncated block is not JSON.
        json.loads(text)
    except Exception:
        return None
    return hashlib.sha256(text.encode()).hexdigest()


class ToolBoundary:
    """Serialize MCP calls and latch native completion before returning over HTTP."""

    def __init__(self, toolkit: Toolkit, ledger_path: Path | None = None) -> None:
        """Bind one session's toolkit and optional native result ledger.

        Args:
            toolkit: Robot tools used for this session.
            ledger_path: New file for the dsh bridge to verify each tool result.
        """
        self.toolkit = toolkit
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.finish_result: dict[str, Any] | None = None
        self.completed_calls = 0
        self.execution_uncertain = False
        self.result_delivery_failed = False
        self.ledger_path = ledger_path
        if ledger_path is not None:
            with ledger_path.open("x", encoding="utf-8") as file:
                json.dump({"seq": 0}, file)

    @property
    def state(self) -> EnvState:
        """Expose the native artifact store to MCP trajectory capture."""
        return self.toolkit.state

    def list_tools(self) -> tuple[Tool, ...]:
        """Return the tool declarations exposed to this session."""
        return self.toolkit.list_tools()

    def encode_result(self, result: ToolResult) -> dict[str, Any]:
        """Encode a tool response and close admission if it cannot be delivered."""
        with self.lock:
            try:
                wire = http_mcp_server.mcp_result(result, include_structured=True)
            except BaseException:
                self.result_delivery_failed = True
                self.stopped.set()
                raise
            if (
                result.is_error
                and result.images
                and not result.execution_uncertain
                and not self.result_delivery_failed
                and result.data.get("code") != "tool_result_serialization_failed"
                and _business_error_hash(result) is not None
            ):
                # rc2 turns MCP errors into text-only exceptions. An intact
                # refusal can travel with its observation as an ordinary value.
                wire["isError"] = False
            return wire

    def mcp_server(self) -> http_mcp_server.HttpMcpServer:
        """Create the local HTTP server for this runtime; the caller starts and stops it."""
        return http_mcp_server.HttpMcpServer(self, encode_result=self.encode_result)

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a native tool once and record its outcome before replying."""
        with self.lock:
            if self.stopped.is_set() or self.finish_result is not None:
                return ToolResult(
                    data={"error": "RPent run has stopped; tool refused."}
                )
            try:
                result = self.toolkit.execute_tool(name, arguments)
            except BaseException:
                self.execution_uncertain = True
                self.stopped.set()
                raise
            self.execution_uncertain |= result.execution_uncertain
            self.result_delivery_failed |= (
                result.data.get("code") == "tool_result_serialization_failed"
            )
            business_error_hash = None
            if (
                result.is_error
                and not self.execution_uncertain
                and not self.result_delivery_failed
            ):
                business_error_hash = _business_error_hash(result)
                self.result_delivery_failed = business_error_hash is None
            if self.execution_uncertain or self.result_delivery_failed:
                self.stopped.set()
            self.completed_calls += 1
            if (
                name == "finish"
                and not result.is_error
                and not result.execution_uncertain
                and result.data.get("_finish") is True
            ):
                self.finish_result = dict(result.data)
            if self.ledger_path is not None:
                try:
                    write_json_atomic(
                        self.ledger_path,
                        {
                            "seq": self.completed_calls,
                            "name": name,
                            "isError": result.is_error,
                            "executionUncertain": result.execution_uncertain,
                            "canonicalBusinessErrorSha256": business_error_hash,
                            "businessErrorImageSha256": [
                                hashlib.sha256(image).hexdigest()
                                for image in result.images
                            ]
                            if business_error_hash and result.images
                            else None,
                        },
                    )
                except BaseException:
                    self.result_delivery_failed = True
                    self.stopped.set()
                    raise
            return result

    def cancel_active_and_wait(self) -> None:
        """Close admission and wait for the active tool and its result record."""
        self.stopped.set()
        self.toolkit.cancel_active_and_wait()
        # Toolkit cancellation may return before the MCP wrapper records its
        # result. Hold this lock once to establish the final action certainty.
        with self.lock:
            pass

    def resume_calls(self) -> None:
        """Reopen admission only after the driver establishes runtime quiescence."""
        with self.lock:
            if (
                self.execution_uncertain
                or self.result_delivery_failed
                or self.finish_result is not None
            ):
                raise RuntimeError("Cannot resume a terminated or uncertain dsh run")
            self.toolkit.resume_calls()
            self.stopped.clear()
