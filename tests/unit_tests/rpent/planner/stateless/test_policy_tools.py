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

"""Unit tests for ``StatelessCodePolicyTools`` and cell execution helpers."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from rpent.planner.stateless.policy_tools import (
    _execute_python_cell_safely,
    summarize_cell_tool_result,
)
from rpent.tools.base import ToolResult

from .conftest import DummyRobotToolkit, make_policy_tools


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_stateless_policy_tools_excludes_observe_and_records_cells(
    unsandboxed_worker: Path,
) -> None:
    robot = DummyRobotToolkit()
    tools = make_policy_tools(unsandboxed_worker / "cells", robot, max_calls=2)
    try:
        robot_names = {t.name for t in tools.robot_tools()}
        assert "observe" not in robot_names
        assert "move" in robot_names and "finish" in robot_names
        assert tools.has_readonly_underlying_tool("observe") is True

        # Normal cell execution records CellRecord without leaking locals.
        tools.begin_turn(1)
        res1 = tools.execute_tool("python", {"code": "val = 7\nrobo.move(dx=0.5)"})
        assert not res1.is_error
        rec1 = tools.last_cell_record
        assert rec1 is not None
        assert rec1.cell_id == 1 and rec1.turn == 1 and rec1.stop_reason == "completed"
        assert len(rec1.calls) == 1 and rec1.calls[0]["tool"] == "move"
        assert "cell_1" in summarize_cell_tool_result(
            rec1
        ) or "cell_000001" in summarize_cell_tool_result(rec1)

        # Per-cell primitive call limit triggers act_call_limit.
        tools.begin_turn(2)
        tools.execute_tool(
            "python",
            {"code": "robo.move(dx=0.1)\nrobo.move(dx=0.1)\nrobo.move(dx=0.1)"},
        )
        rec2 = tools.last_cell_record
        assert rec2 is not None and rec2.stop_reason == "act_call_limit"
        assert "Primitive call budget exhausted" in (rec2.error or "")

        # Finish verdict latches and blocks subsequent cells.
        tools.begin_turn(3)
        tools.execute_tool(
            "python", {"code": "robo.finish(status='done', summary='ok')"}
        )
        assert tools.finish_result == {
            "_finish": True,
            "status": "done",
            "summary": "ok",
        }
        blocked = tools.execute_tool("python", {"code": "x = 1"})
        assert blocked.data.get("code") == "already_finished"
    finally:
        tools.close()


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_interrupted_call_rolls_back_memo_and_tracks_uncertain(
    unsandboxed_worker: Path,
) -> None:
    robot = DummyRobotToolkit(
        move_hook=lambda dx: ToolResult(
            data={"error": "interrupted", "code": "tool_cancelled", "interrupted": True}
        )
    )
    tools = make_policy_tools(unsandboxed_worker / "memo_rollback", robot)
    try:
        assert tools.memo == {}
        tools.begin_turn(1)
        tools.execute_tool("python", {"code": "memo['step'] = 1; robo.move(dx=1.0)"})
        assert tools.execution_uncertain is True
        assert tools.memo == {}
    finally:
        tools.close()


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_execute_python_cell_safely_and_summary_fallback(
    unsandboxed_worker: Path,
) -> None:
    robot = DummyRobotToolkit()
    tools = make_policy_tools(unsandboxed_worker / "safe", robot)
    try:
        tools.begin_turn(1)
        res = asyncio.run(_execute_python_cell_safely(tools, "robo.move(dx=0.25)"))
        assert not res.is_error and robot.moves == [0.25]
    finally:
        tools.close()

    assert summarize_cell_tool_result(None, fallback_error="boom") == "error=boom"
    assert summarize_cell_tool_result(None) == "completed"


def test_execute_python_cell_safely_drains_worker_on_cancel_and_hook_error() -> None:
    class _StubCapture:
        def __init__(self) -> None:
            self.finished = False
            self.calls: list[tuple[str, str | None]] = []

        @contextlib.contextmanager
        def bind(self) -> Any:
            yield

        def finish(self, status: str, detail: str | None = None) -> None:
            self.finished = True
            self.calls.append((status, detail))

    class _StubPolicyTools:
        def __init__(self, *, fail_cancel: bool) -> None:
            self.started = threading.Event()
            self.release = threading.Event()
            self.cancel_called = False
            self.drained = False
            self.drain_incomplete = False
            self.fail_cancel = fail_cancel

        def execute_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
            self.started.set()
            assert self.release.wait(timeout=5.0)
            self.drained = True
            return ToolResult(data={"ok": True})

        def cancel_active_and_wait(self, timeout_s: float | None = None) -> None:
            del timeout_s
            self.cancel_called = True
            self.release.set()
            if self.fail_cancel:
                raise RuntimeError("cancel_hook_boom")

        def mark_drain_incomplete(self) -> None:
            self.drain_incomplete = True

    async def _run(fail_cancel: bool) -> tuple[bool, bool, bool, bool]:
        tools = _StubPolicyTools(fail_cancel=fail_cancel)
        capture = _StubCapture()
        task = asyncio.create_task(
            _execute_python_cell_safely(
                tools,  # type: ignore[arg-type]
                "x = 1",
                tool_capture=capture,
            )
        )
        while not tools.started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return (
            tools.cancel_called,
            tools.drained,
            capture.finished,
            tools.drain_incomplete,
        )

    assert asyncio.run(_run(fail_cancel=False)) == (True, True, True, False)
    assert asyncio.run(_run(fail_cancel=True)) == (True, True, True, True)
