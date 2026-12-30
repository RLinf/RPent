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

"""Shared workspace file and finish tools with run-owned memory authorization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from rpent.tools.base import Tool, ToolRefusedError, ToolResult, iter_tools, tool
from rpent.tools.protocol import BaseToolProvider
from rpent.utils.logging import get_output_dir

if TYPE_CHECKING:
    from rpent.memory import MemoryManager


class CommonTools(BaseToolProvider):
    """Bind common workspace file and finish tools to the run's memory policy."""

    def __init__(self, *, memory: MemoryManager | None) -> None:
        super().__init__("common")
        self._memory = memory

    @property
    def _file_memory(self) -> MemoryManager:
        if self._memory is None:
            raise ValueError("File tools require task memory")
        return self._memory

    def tools(self) -> Sequence[Tool]:
        """Return ``finish`` alone when memory is disabled, else all common tools."""
        if self._memory is None:
            return (self.finish,)
        self._memory.check_layout()
        declarations: list[Tool] = []
        for declaration in iter_tools(self):
            if declaration.name in {"read_text_file", "list_dir"}:
                declaration = declaration.wrap(
                    description=declaration.description
                    + self._memory.file_tool_description
                )
            declarations.append(declaration)
        return tuple(declarations)

    @tool(readonly=True, lock_group="workspace", observation_mode="none")
    def read_text_file(self, path: str, max_chars: int = 40000) -> ToolResult:
        """Read a UTF-8 text file. Use for past recipe JSONLs, audit JSONs, and memory files. Large files are truncated. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable.

        Args:
            path: Absolute or repo-relative path
            max_chars: Max chars (default 40000)
        """
        memory = self._file_memory
        resolved = memory.authorize_read(path)
        if not resolved.exists():
            return ToolResult(data={"error": f"file not found: {resolved}"})
        if resolved.is_dir():
            return ToolResult(data={"error": f"is a directory: {resolved}"})
        text = resolved.read_text(encoding="utf-8", errors="replace")
        content = text
        if len(text) > max_chars:
            content = text[:max_chars] + (
                f"\n\n[TRUNCATED — file is {len(text)} chars, showed first {max_chars}]"
            )
        memory.record_read(resolved, content)
        return ToolResult(
            data={"path": str(resolved), "size": len(text), "content": content}
        )

    @tool(
        readonly=False,
        lock_group="workspace",
        observation_mode="none",
        uncertain_on_error=True,
    )
    def write_text_file(self, path: str, content: str) -> ToolResult:
        """Write a UTF-8 text file (creates parent dirs). Use this to save the working recipe JSONL and the final audit JSON at the end of a successful run. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable."""
        try:
            resolved = self._file_memory.authorize_write(path)
        except PermissionError as exc:
            raise ToolRefusedError(str(exc)) from exc
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        return ToolResult(
            data={"path": str(resolved), "bytes_written": len(content.encode("utf-8"))}
        )

    @tool(readonly=True, lock_group="workspace", observation_mode="none")
    def list_dir(self, path: str = "") -> ToolResult:
        """List files in a directory (non-recursive). Default = {{output_dir}}. Use to inspect the working directory or discover existing resource files. Published memory is read-only. During exploration, you may write only to your current memory inbox. Memory for other robots is unavailable.

        Args:
            path: Default: {{output_dir}}
        """
        resolved, files = self._file_memory.list_directory(path or get_output_dir())
        if files is None:
            return ToolResult(data={"error": f"directory not found: {resolved}"})
        return ToolResult(
            data={"path": str(resolved), "count": len(files), "files": files}
        )

    @tool(
        readonly=False,
        exclusive=False,
        lock_group="robot",
        observation_mode="none",
        uncertain_on_error=False,
        destructive=False,
        idempotent=False,
    )
    def finish(self, status: str, summary: str) -> ToolResult:
        """Call when the task is complete or unrecoverable. Halts the agent loop. Save any artifacts (recipe, audit) BEFORE calling finish.

        Args:
            status: Outcome, e.g. 'success', 'failure', or 'stuck'.
            summary: Short natural-language summary of the run.
        """
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})
