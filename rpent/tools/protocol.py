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

"""Composable provider protocol for :class:`Toolkit`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rpent.tools.base import Tool, iter_tools

__all__ = [
    "BaseToolProvider",
    "ToolProvider",
]


@runtime_checkable
class ToolProvider(Protocol):
    """Composable source of bound :class:`Tool` declarations and lifecycle cleanup."""

    @property
    def name(self) -> str:
        """Stable provider name for inspection and diagnostics."""
        ...

    def tools(self) -> Sequence[Tool]:
        """Return the bound tools exposed by this provider."""
        ...

    def close(self) -> None:
        """Release resources owned by this provider when the toolkit closes."""
        ...


class BaseToolProvider:
    """Base helper for stateful :class:`ToolProvider` implementations."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"provider name must be a non-empty string, got {name!r}")
        self._name = name

    @property
    def name(self) -> str:
        """Return the provider name."""
        return self._name

    def tools(self) -> Sequence[Tool]:
        """Collect decorated tools bound to this provider instance."""
        return tuple(iter_tools(self))

    def close(self) -> None:
        """Release provider-owned resources (no-op by default)."""
