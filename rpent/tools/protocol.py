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

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol, runtime_checkable

from rpent.tools.base import Tool, ToolResult, iter_tools

__all__ = [
    "BaseToolProvider",
    "BatchScopeProvider",
    "EpisodeHooks",
    "ToolProvider",
]


@runtime_checkable
class EpisodeHooks(Protocol):
    """Optional episode-lifecycle hooks injected into :class:`Toolkit`."""

    def capture(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Capture and return the observation produced by a stateful tool."""
        ...

    def initial_observation(self) -> ToolResult | None:
        """Return an optional step-0 observation captured before the first turn."""
        ...

    def episode_status(self) -> Mapping[str, Any] | None:
        """Return optional structured native episode status and fault metadata."""
        ...

    def solved(self) -> bool:
        """Return whether the environment has reported the task complete."""
        ...


@runtime_checkable
class BatchScopeProvider(Protocol):
    """Optional hook allowing a :class:`ToolProvider` to coalesce batched readonly calls."""

    def readonly_batch_scope(
        self, calls: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> AbstractContextManager[None]:
        """Return a context manager active while ``Toolkit.execute_readonly_batch`` runs."""
        ...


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
