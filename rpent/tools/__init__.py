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

"""Agent tool declarations, stateless specs, validation, and execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rpent.tools.base import (
    Tool,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    iter_tools,
    tool,
    tool_error,
)

if TYPE_CHECKING:
    from rpent.tools.toolkit import Toolkit

__all__ = [
    "Tool",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "Toolkit",
    "iter_tools",
    "tool",
    "tool_error",
]


def __getattr__(name: str) -> Any:
    if name == "Toolkit":
        from rpent.tools.toolkit import Toolkit

        return Toolkit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
