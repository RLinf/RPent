# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for code-policy lifecycle and toolkit tests."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils.logging import init_output_dir


class BlockingToolkit(Toolkit):
    """Minimal toolkit with a controllable blocking primitive for drain tests."""

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=MemoryManager(root / "memory"),
        )
        self.entered = threading.Event()
        self.release = threading.Event()
        self.stopping = threading.Event()
        self.cancel_count = 0
        self.observations: list[dict[str, Any]] = []
        self.add_tools((self.block, self.move))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def block(self) -> ToolResult:
        """Wait for a simulated blocking RPC to return before checking cancellation."""
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("Test did not release the blocking call")
        self.raise_if_cancelled()
        return ToolResult(data={"ok": True})

    @tool
    def move(self, distance: int) -> ToolResult:
        return ToolResult(data={"distance": distance})

    @tool
    def finish(self) -> ToolResult:
        return ToolResult(data={"_finish": True})

    def get_env_state(self, *, command, result, elapsed_s):
        self.observations.append(command)
        return ToolResult(data=result, images=[b"observation"])

    def cancel_active_and_wait(self) -> None:
        self.cancel_count += 1
        self.stopping.set()
        super().cancel_active_and_wait()


def run_cell(provider: CodePolicyTools, code: str) -> dict[str, Any]:
    return provider.execute_tool("python", {"code": code}).data


@pytest.fixture
def make_policy(
    tmp_path: Path,
) -> Iterator[Callable[..., tuple[CodePolicyTools, BlockingToolkit]]]:
    init_output_dir(tmp_path)
    created: list[tuple[CodePolicyTools, BlockingToolkit]] = []

    def _factory(
        *,
        timeout_s: float = 30.0,
        include_images: bool = True,
        max_calls: int | None = None,
    ) -> tuple[CodePolicyTools, BlockingToolkit]:
        robot = BlockingToolkit(tmp_path / f"robot_{len(created)}")
        provider = CodePolicyTools(
            robot,
            output_dir=tmp_path,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=include_images,
        )
        created.append((provider, robot))
        return provider, robot

    try:
        yield _factory
    finally:
        for provider, robot in reversed(created):
            robot.release.set()
            provider.close()


@pytest.fixture
def policy(make_policy):
    return make_policy()
