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

from __future__ import annotations

import ast
import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.code_policy.runtime import CellOutcome, CellRunner
from rpent.code_policy.streaming import (
    CodeStreamParser,
    IncrementalJsonCodeDecoder,
    IncrementalStatementParser,
    StatementCoalescer,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import build_model_settings, stream_pydantic_ai_events
from rpent.planner.claude_code import _ClaudeSessionDriver, _Recorder
from rpent.planner.stateless.model_backends.api import ApiBackend
from rpent.planner.stateless.planner import StatelessPlanner
from rpent.session import EnvState, Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


@pytest.fixture(autouse=True)
def _init_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)


class _RecordingRobot(Toolkit):
    def __init__(
        self, *, step_delay_s: float = 0.0, state: EnvState | None = None
    ) -> None:
        self.events: list[tuple[str, float, dict[str, Any]]] = []
        self.step_started = threading.Event()
        self.step_delay_s = step_delay_s
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=state, memory=None
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.step)
        self.add_tool(self.observe)
        self.add_tool(self.finish)

    @tool()
    def step(self, label: str, value: int = 0) -> ToolResult:
        """Record a motion step."""
        self.events.append((label, time.monotonic(), {"value": value}))
        self.step_started.set()
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        return ToolResult(data={"label": label, "value": value + 1})

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return a simple state snapshot."""
        return ToolResult(data={"count": len(self.events)})

    @tool(readonly=True)
    def finish(self, success: bool, summary: str = "") -> ToolResult:
        """Finish the task."""
        self.events.append(("finish", time.monotonic(), {"success": success}))
        return ToolResult(
            data={"_finish": True, "success": success, "summary": summary}
        )

    def get_env_state(
        self, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        return ToolResult(data={"count": len(self.events), **result})


class _BlockingCancelRobot(Toolkit):
    """Robot whose step() blocks until cancel_active_and_wait() is invoked."""

    def __init__(self) -> None:
        self.step_started = threading.Event()
        self.release_step = threading.Event()
        self.cancel_called = threading.Event()
        self.calls: list[str] = []
        super().__init__(dashboard_events=NullDashboardEventSink(), memory=None)

    def _register_common_tools(self) -> None:
        self.add_tool(self.step)
        self.add_tool(self.observe)
        self.add_tool(self.finish)

    @tool()
    def step(self, label: str) -> ToolResult:
        self.calls.append(label)
        self.step_started.set()
        released = self.release_step.wait(timeout=5.0)
        if not released:
            return ToolResult(data={"error": "timed out waiting for cancel"})
        return ToolResult(data={"interrupted": True, "code": "tool_cancelled"})

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"calls": len(self.calls)})

    @tool(readonly=True)
    def finish(self, success: bool, summary: str = "") -> ToolResult:
        return ToolResult(
            data={"_finish": True, "success": success, "summary": summary}
        )

    def cancel_active_and_wait(self) -> None:
        self.cancel_called.set()
        self.release_step.set()
        super().cancel_active_and_wait()


def _parse_all(source: str) -> list[Any]:
    parser = IncrementalStatementParser()
    out = parser.feed(source)
    out.extend(parser.flush())
    return out


# ---------------------------------------------------------------------------
# Parser & decoder tests (F1, F2)
# ---------------------------------------------------------------------------


def test_json_code_decoder_handles_escapes_surrogates_and_sibling_keys() -> None:
    payload = json.dumps(
        {
            "meta": {"nested": [1, 2, '{"code": "WRONG"}']},
            "code": 'x = "hi\\n"\ny = "😀"\nrobo.step(label="a", value=1)\n',
            "tail": True,
        }
    )
    decoder = IncrementalJsonCodeDecoder()
    parts = [decoder.feed(payload[i : i + 3]) for i in range(0, len(payload), 3)]
    assert decoder.done
    assert "".join(parts) == 'x = "hi\\n"\ny = "😀"\nrobo.step(label="a", value=1)\n'
    assert decoder.decoded_text == "".join(parts)


def test_statement_parser_and_coalescer_respect_blocks_and_robo_boundaries() -> None:
    parser = IncrementalStatementParser()
    coalescer = StatementCoalescer()

    chunks = [
        "x = 1\n",
        "y = x + 2\n",
        'res = robo.step(label="first", value=y)\n',
        "if res['value'] > 0:\n",
        '    robo.step(label="branch", value=2)\n',
        "\n",
        "else:\n",
        '    robo.step(label="other", value=3)\n',
        "\n",
        "memo['done'] = True\n",
    ]
    batches = []
    for chunk in chunks:
        batches.extend(coalescer.push(parser.feed(chunk)))
    batches.extend(coalescer.push(parser.flush()))
    batches.extend(coalescer.flush())

    assert len(batches) == 3
    assert "x = 1\n" in batches[0].source
    assert "y = x + 2\n" in batches[0].source
    assert 'robo.step(label="first"' in batches[0].source
    assert batches[0].calls_robo
    assert "else:" in batches[1].source
    assert batches[1].calls_robo
    assert batches[2].source.strip() == "memo['done'] = True"
    assert not batches[2].calls_robo


def test_if_followed_by_statement_without_blank_line_preserves_order(
    tmp_path: Path,
) -> None:
    source = (
        'if True:\n    robo.step(label="a")\n'
        'robo.step(label="b")\n'
        'if True:\n    robo.step(label="c")\n'
        'if True:\n    robo.step(label="d")\n\n'
    )
    stmts = _parse_all(source)
    assert len(stmts) == 4
    assert '"a"' in stmts[0].source
    assert '"b"' in stmts[1].source
    assert '"c"' in stmts[2].source
    assert '"d"' in stmts[3].source

    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("order_1")
        tools.feed_code_json_delta("order_1", json.dumps({"code": source}))
        res = tools.execute_tool("python", {"code": source})
        assert res.data["outcome"] == "completed"
        assert [ev[0] for ev in robot.events] == ["a", "b", "c", "d"]
    finally:
        tools.close()


@pytest.mark.parametrize(
    "block",
    [
        'for i in range(2):\n    robo.step(label="a")\n\n    robo.step(label="b")\n',
        'while False:\n    robo.step(label="a")\n\n    robo.step(label="b")\n',
        'def f():\n    x = 1\n\n    robo.step(label="a")\n',
        'with ctx():\n    x = 1\n\n    robo.step(label="a")\n',
        'if True:\n    robo.step(label="a")\n\n    robo.step(label="b")\n',
    ],
)
def test_blank_line_inside_compound_block_does_not_truncate(block: str) -> None:
    stmts = _parse_all(block)
    assert len(stmts) == 1
    assert stmts[0].calls_robo is True
    assert stmts[0].source == block


def test_comment_before_compound_block_stays_intact() -> None:
    source = (
        "# loop comment\n"
        "for i in range(2):\n"
        '    robo.step(label="a")\n'
        '    robo.step(label="b")\n'
    )
    stmts = _parse_all(source)
    assert len(stmts) == 1
    assert stmts[0].calls_robo is True
    assert '"a"' in stmts[0].source and '"b"' in stmts[0].source


def test_triple_backticks_in_docstring_are_preserved(tmp_path: Path) -> None:
    source = 's = """\n```\nexample\n```\n"""\nrobo.step(label="after_fence")\n'
    stmts = _parse_all(source)
    assert len(stmts) == 2
    assert "```" in stmts[0].source
    assert stmts[1].calls_robo is True

    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("fence_1")
        tools.feed_code_json_delta("fence_1", json.dumps({"code": source}))
        res = tools.execute_tool("python", {"code": source})
        assert res.data["outcome"] == "completed"
        assert [ev[0] for ev in robot.events] == ["after_fence"]
    finally:
        tools.close()


def test_trailing_syntax_error_fails_cell_and_rolls_back_memo(tmp_path: Path) -> None:
    source = 'memo["dirty"] = 99\nrobo.step(label="a")\nfoo = = bar\n'
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("syn_1")
        tools.feed_code_json_delta("syn_1", json.dumps({"code": source}))
        assert robot.step_started.wait(timeout=5.0)
        res = tools.execute_tool("python", {"code": source})
        assert res.data["outcome"] == CellOutcome.EXCEPTION.value
        assert res.data["memo"] == {}
    finally:
        tools.close()


def test_nul_byte_does_not_crash_feed_and_fails_cleanly(tmp_path: Path) -> None:
    source = 'x = 1\n\x00robo.step(label="bad")\n'
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("nul_1")
        # Must not raise ValueError on Python 3.10+.
        tools.feed_code_json_delta("nul_1", json.dumps({"code": source}))
        res = tools.execute_tool("python", {"code": source})
        assert res.data["outcome"] == CellOutcome.EXCEPTION.value
        assert robot.events == []
    finally:
        tools.close()


# ---------------------------------------------------------------------------
# Runtime StreamingCell tests (F4, F8)
# ---------------------------------------------------------------------------


def test_streaming_cell_preserves_locals_and_commits_memo(tmp_path: Path) -> None:
    runner = CellRunner(tools=["step"], workspace=tmp_path)
    dispatched: list[tuple[str, dict[str, Any]]] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        dispatched.append((name, args))
        return {"label": args["label"], "value": args["value"] + 10}

    cell = runner.start_stream(
        dispatch=dispatch,
        memo={"start": 1},
        timeout_s=10.0,
        max_calls=10,
    )
    cell.push_statement('base = 5\nr1 = robo.step(label="a", value=base)\n')
    cell.push_statement('r2 = robo.step(label="b", value=r1["value"])\n')
    result = cell.finish(
        'base = 5\nr1 = robo.step(label="a", value=base)\n'
        'r2 = robo.step(label="b", value=r1["value"])\n'
        'memo["final"] = r2["value"]\n',
        trailing_statements=['memo["final"] = r2["value"]\n'],
    )
    assert result.outcome is CellOutcome.COMPLETED
    assert result.memo == {"start": 1, "final": 25}
    assert dispatched == [
        ("step", {"label": "a", "value": 5}),
        ("step", {"label": "b", "value": 15}),
    ]
    assert cell.streamed_statements == 2
    assert (tmp_path / result.source_file).exists()


def test_streaming_cell_rolls_back_memo_on_exception_and_call_limit(
    tmp_path: Path,
) -> None:
    runner = CellRunner(tools=["step"], workspace=tmp_path)

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    cell_err = runner.start_stream(
        dispatch=dispatch, memo={"keep": 42}, timeout_s=10.0, max_calls=5
    )
    cell_err.push_statement('memo["dirty"] = 1\nrobo.step(label="a", value=0)\n')
    cell_err.push_statement('raise RuntimeError("boom")\n')
    res_err = cell_err.finish(
        'memo["dirty"] = 1\nrobo.step(label="a", value=0)\nraise RuntimeError("boom")\n'
    )
    assert res_err.outcome is CellOutcome.EXCEPTION
    assert res_err.memo is None

    cell_lim = runner.start_stream(
        dispatch=dispatch, memo={"keep": 42}, timeout_s=10.0, max_calls=1
    )
    cell_lim.push_statement('robo.step(label="a", value=0)\n')
    cell_lim.push_statement('robo.step(label="b", value=0)\n')
    res_lim = cell_lim.finish(
        'robo.step(label="a", value=0)\nrobo.step(label="b", value=0)\n'
    )
    assert res_lim.outcome is CellOutcome.CALL_LIMIT
    assert res_lim.memo is None


def test_streaming_cell_wakes_promptly_on_idle_timeout(tmp_path: Path) -> None:
    runner = CellRunner(tools=["step"], workspace=tmp_path)
    ran = threading.Event()

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        ran.set()
        return {"ok": True}

    cell = runner.start_stream(dispatch=dispatch, memo={}, timeout_s=0.15, max_calls=5)
    cell.push_statement('robo.step(label="fast", value=0)\n')
    assert ran.wait(timeout=2.0)
    # Do not push EOF; deadline timer must wake _next_statement() and exit worker.
    worker = cell._worker
    assert worker is not None
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    res = cell.finish('robo.step(label="fast", value=0)\n')
    assert res.outcome is CellOutcome.TIMED_OUT


# ---------------------------------------------------------------------------
# CodePolicyTools streaming lifecycle, cancel/close, EnvState, budget (F4, F5, F6)
# ---------------------------------------------------------------------------


def test_code_policy_tools_streams_before_python_call_completes(
    tmp_path: Path,
) -> None:
    robot = _RecordingRobot(step_delay_s=0.05)
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("call_1")
        tools.feed_code_json_delta(
            "call_1", '{"code": "x = 3\\nr1 = robo.step(label=\\"early\\", value=x)\\n'
        )
        assert robot.step_started.wait(timeout=5.0)

        full_code = (
            'x = 3\nr1 = robo.step(label="early", value=x)\n'
            'r2 = robo.step(label="late", value=r1["value"])\n'
            'memo["ans"] = r2["value"]\n'
        )
        result = tools.execute_tool("python", {"code": full_code})
        assert result.data["outcome"] == "completed"
        assert result.data["memo"] == {"ans": 5}
        assert [ev[0] for ev in robot.events] == ["early", "late"]
    finally:
        tools.close()


def test_code_policy_tools_prefix_mismatch_aborts_stale_stream(
    tmp_path: Path,
) -> None:
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        tools.begin_code_stream("call_1")
        tools.feed_code_json_delta("call_1", '{"code": "robo.step(label=\\"old\\")\\n')
        assert robot.step_started.wait(timeout=5.0)
        res = tools.execute_tool("python", {"code": 'memo["fresh"] = 7\n'})
        assert res.data["outcome"] == "completed"
        assert res.data["memo"] == {"fresh": 7}
        assert tools.execution_uncertain is True
    finally:
        tools.close()


def test_cancel_active_and_wait_interrupts_blocked_stream_without_deadlock(
    tmp_path: Path,
) -> None:
    robot = _BlockingCancelRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    tools.begin_code_stream("blk_1")
    tools.feed_code_json_delta("blk_1", json.dumps({"code": 'robo.step(label="b1")\n'}))
    assert robot.step_started.wait(timeout=2.0)

    t0 = time.monotonic()
    tools.cancel_active_and_wait()
    assert time.monotonic() - t0 < 2.0
    assert robot.cancel_called.is_set()
    assert tools.execution_uncertain is True

    # Observable check: a new stream cannot start while paused/cancelled.
    before = len(robot.calls)
    tools.begin_code_stream("blk_2")
    tools.feed_code_json_delta("blk_2", json.dumps({"code": 'robo.step(label="b2")\n'}))
    time.sleep(0.05)
    assert len(robot.calls) == before
    tools.close()


def test_close_interrupts_blocked_stream_without_deadlock(tmp_path: Path) -> None:
    robot = _BlockingCancelRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    tools.begin_code_stream("cls_1")
    tools.feed_code_json_delta("cls_1", json.dumps({"code": 'robo.step(label="c1")\n'}))
    assert robot.step_started.wait(timeout=2.0)

    t0 = time.monotonic()
    tools.close()
    assert time.monotonic() - t0 < 2.0
    assert robot.cancel_called.is_set()


def test_env_state_captures_origin_program_for_non_prestarted_and_prestarted_cells(
    tmp_path: Path,
) -> None:
    # 1. Non-pre-started streamed cell (only setup streamed before python())
    state1 = EnvState(tmp_path / "s1")
    state1.start_task(instruction="Test.", config=Payload("test", {}))
    robot1 = _RecordingRobot(state=state1)
    tools1 = CodePolicyTools(robot1, output_dir=tmp_path / "t1")
    try:
        tools1.begin_code_stream("np_1")
        tools1.feed_code_json_delta("np_1", '{"code": "x = 1\\n')
        parent_id = state1.register_tool_call(
            planner_id=None, name="python", arguments=Payload("test", {})
        )
        cap = ToolCallCapture(state1, parent_id)
        with cap.bind():
            res = tools1.execute_tool(
                "python", {"code": 'x = 1\nrobo.step(label="s1")\n'}
            )
        assert res.data["outcome"] == "completed"
        records = state1.tool_call_records()
        children = [r for r in records if r.origin == "program"]
        assert len(children) == 1
        assert children[0].source_ids["rpent.parent_tool_call_id"] == parent_id
        assert children[0].feedback is not None
    finally:
        tools1.close()

    # 2. Pre-started streamed cell (robot call runs BEFORE python() binds parent)
    state2 = EnvState(tmp_path / "s2")
    state2.start_task(instruction="Test.", config=Payload("test", {}))
    robot2 = _RecordingRobot(state=state2)
    tools2 = CodePolicyTools(robot2, output_dir=tmp_path / "t2")
    try:
        tools2.begin_code_stream("ps_1")
        code2 = 'robo.step(label="early")\nrobo.step(label="late")\n'
        tools2.feed_code_json_delta("ps_1", '{"code": "robo.step(label=\\"early\\")\\n')
        assert robot2.step_started.wait(timeout=5.0)
        parent_id2 = state2.register_tool_call(
            planner_id=None, name="python", arguments=Payload("test", {})
        )
        cap2 = ToolCallCapture(state2, parent_id2)
        with cap2.bind():
            res2 = tools2.execute_tool("python", {"code": code2})
        assert res2.data["outcome"] == "completed"
        records2 = state2.tool_call_records()
        children2 = [r for r in records2 if r.origin == "program"]
        assert len(children2) == 2
        for ch in children2:
            assert ch.source_ids["rpent.parent_tool_call_id"] == parent_id2
            assert ch.feedback is not None
    finally:
        tools2.close()


def test_stream_blocked_when_tool_limit_reached(tmp_path: Path) -> None:
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    tools.set_tool_budget(1)
    try:
        tools.execute_tool("python", {"code": 'memo["used"] = 1\n'})
        assert tools.tool_limit_reached
        tools.begin_code_stream("over_1")
        tools.feed_code_json_delta(
            "over_1", json.dumps({"code": 'robo.step(label="x")\n'})
        )
        time.sleep(0.05)
        assert robot.events == []
    finally:
        tools.close()


def test_feed_code_json_delta_triggers_cell_started_once(tmp_path: Path) -> None:
    started_calls = 0

    class _CountingCodePolicyTools(CodePolicyTools):
        def _on_cell_started(self) -> None:
            nonlocal started_calls
            started_calls += 1

    robot = _RecordingRobot()
    tools = _CountingCodePolicyTools(robot, output_dir=tmp_path)
    tools.begin_code_stream("once_1")
    code = 'robo.step(label="a")\nrobo.step(label="b")\n'
    tools.feed_code_json_delta("once_1", json.dumps({"code": code}))
    res = tools.execute_tool("python", {"code": code})
    assert res.data["outcome"] == "completed"
    assert started_calls == 1
    assert [ev[0] for ev in robot.events] == ["a", "b"]
    tools.close()


# ---------------------------------------------------------------------------
# Planner stream forwarding & parallel-tool guards (F4, F6)
# ---------------------------------------------------------------------------


def test_stream_pydantic_ai_events_forwards_first_python_only(tmp_path: Path) -> None:
    from pydantic_ai.messages import (
        PartDeltaEvent,
        PartStartEvent,
        ToolCallPart,
        ToolCallPartDelta,
    )

    # Parallel python + python: only first streams, second runs synchronously once.
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path / "p1")

    async def parallel_python():
        yield PartStartEvent(
            index=0,
            part=ToolCallPart(tool_name="python", args='{"co', tool_call_id="pa_1"),
        )
        yield PartDeltaEvent(
            index=0,
            delta=ToolCallPartDelta(
                args_delta='de": "robo.step(label=\\"a\\")\\n',
                tool_call_id="pa_1",
            ),
        )
        assert robot.step_started.wait(timeout=5.0)
        yield PartStartEvent(
            index=1,
            part=ToolCallPart(
                tool_name="python",
                args='{"code": "robo.step(label=\\"b\\")\\n"}',
                tool_call_id="pa_2",
            ),
        )

    asyncio.run(stream_pydantic_ai_events(tools, parallel_python()))
    res1 = tools.execute_tool("python", {"code": 'robo.step(label="a")\n'})
    res2 = tools.execute_tool("python", {"code": 'robo.step(label="b")\n'})
    assert res1.data["outcome"] == "completed"
    assert res2.data["outcome"] == "completed"
    assert [ev[0] for ev in robot.events] == ["a", "b"]
    tools.close()

    # Non-python before python: python must NOT stream ahead of earlier tool.
    robot2 = _RecordingRobot()
    tools2 = CodePolicyTools(robot2, output_dir=tmp_path / "p2")

    async def non_python_first():
        yield PartStartEvent(
            index=0,
            part=ToolCallPart(tool_name="read_image", args="{}", tool_call_id="ri_1"),
        )
        yield PartStartEvent(
            index=1,
            part=ToolCallPart(
                tool_name="python",
                args='{"code": "robo.step(label=\\"late\\")\\n"}',
                tool_call_id="pa_3",
            ),
        )

    asyncio.run(stream_pydantic_ai_events(tools2, non_python_first()))
    time.sleep(0.05)
    assert robot2.events == []
    tools2.close()


def test_build_model_settings_respects_parallel_tool_calls_flag() -> None:
    from pydantic_ai.models.test import TestModel

    model = TestModel()
    assert build_model_settings(model, 1024)["parallel_tool_calls"] is True
    assert (
        build_model_settings(model, 1024, parallel_tool_calls=False)[
            "parallel_tool_calls"
        ]
        is False
    )


def test_claude_session_driver_streams_first_python_only_and_aborts_on_result(
    tmp_path: Path,
) -> None:
    class StreamEvent:
        def __init__(self, event: dict[str, Any]) -> None:
            self.event = event

    class ResultMessage:
        subtype = "error_during_execution"
        is_error = True
        result = "boom"

    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)

    class FakeClient:
        async def receive_messages(self):
            yield StreamEvent(
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "tool_use",
                        "id": "cc_1",
                        "name": "mcp__rpent__python",
                    },
                }
            )
            yield StreamEvent(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"code": "robo.step(label=\\"cc1\\")\\n',
                    },
                }
            )
            assert robot.step_started.wait(timeout=5.0)
            # Second tool_use block in the same assistant turn must not stream.
            yield StreamEvent(
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {
                        "type": "tool_use",
                        "id": "cc_2",
                        "name": "mcp__rpent__python",
                    },
                }
            )
            yield StreamEvent(
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"code": "robo.step(label=\\"cc2\\")\\n',
                    },
                }
            )
            # Ending on error ResultMessage without calling python() must abort stream.
            yield ResultMessage()

    driver = _ClaudeSessionDriver(
        sdk=SimpleNamespace(),
        options=SimpleNamespace(),
        recorder=_Recorder(dashboard_events=NullDashboardEventSink()),
        emit=lambda _msg: None,
        toolkit=tools,
    )
    driver._client = FakeClient()
    asyncio.run(driver._consume())
    assert [ev[0] for ev in robot.events] == ["cc1"]
    assert tools.execution_uncertain is True
    tools.close()


# ---------------------------------------------------------------------------
# Stateless / reconstructed_history streaming tests (F3)
# ---------------------------------------------------------------------------


def _run_stateless(
    tmp_path: Path,
    robot: _RecordingRobot,
    model: Any,
    **planner_kwargs: Any,
):
    from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools

    policy_tools = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    backend = ApiBackend(model=model)
    planner = StatelessPlanner(
        backend=backend,
        dashboard_events=NullDashboardEventSink(),
        **planner_kwargs,
    )
    try:
        return planner.solve(
            toolkit=policy_tools,
            system_prompt="You are a robot planner.",
            user_message="Test task.",
            max_turns=5,
        )
    finally:
        policy_tools.close()


def test_stateless_streamed_finish_commits_cell_and_completes_cleanly(
    tmp_path: Path,
) -> None:
    from pydantic_ai.models.function import DeltaToolCall

    finish_code = 'robo.finish(success=True, summary="done")\n'

    async def stream_finish(_messages: Any, _info: Any):
        yield {
            0: DeltaToolCall(
                name="python",
                json_args=json.dumps({"code": finish_code}),
                tool_call_id="fin_1",
            )
        }

    robot = _RecordingRobot()
    from pydantic_ai.models.function import FunctionModel

    result = _run_stateless(
        tmp_path, robot, FunctionModel(stream_function=stream_finish)
    )
    assert result.stop_reason == "finish"
    assert result.finish_result == {"_finish": True, "success": True, "summary": "done"}
    assert result.stop_info is not None
    assert result.stop_info.get("execution_certain") is not False
    assert list(tmp_path.rglob("cell_000001.py"))
    assert list(tmp_path.rglob("cell_000001.json"))
    assert [ev[0] for ev in robot.events] == ["finish"]


def test_stateless_late_syntax_error_after_streamed_step_halts_without_retry(
    tmp_path: Path,
) -> None:
    from pydantic_ai.models.function import DeltaToolCall

    calls_seen = 0

    async def stream_bad(_messages: Any, _info: Any):
        nonlocal calls_seen
        calls_seen += 1
        part1 = '{"code": "robo.step(label=\\"s1\\")\\n'
        part2 = 'foo = = bar\\n"}'
        yield {
            0: DeltaToolCall(
                name="python",
                json_args=part1,
                tool_call_id=f"bad_{calls_seen}",
            )
        }
        assert robot.step_started.wait(timeout=5.0)
        yield {
            0: DeltaToolCall(
                name=None,
                json_args=part2,
                tool_call_id=None,
            )
        }

    robot = _RecordingRobot()
    from pydantic_ai.models.function import FunctionModel

    result = _run_stateless(
        tmp_path,
        robot,
        FunctionModel(stream_function=stream_bad),
        max_no_code_retries=2,
    )
    assert result.stop_reason == "execution_state_unknown"
    assert calls_seen == 1
    assert [ev[0] for ev in robot.events] == ["s1"]


def test_stateless_validation_error_without_streamed_calls_still_retries(
    tmp_path: Path,
) -> None:
    from pydantic_ai.models.function import DeltaToolCall

    attempt = 0

    async def stream_repair(_messages: Any, _info: Any):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            yield {
                0: DeltaToolCall(
                    name="python",
                    json_args=json.dumps({"code": "foo = = bar\n"}),
                    tool_call_id="r_1",
                )
            }
        else:
            yield {
                0: DeltaToolCall(
                    name="python",
                    json_args=json.dumps(
                        {"code": 'robo.finish(success=True, summary="ok")\n'}
                    ),
                    tool_call_id="r_2",
                )
            }

    robot = _RecordingRobot()
    from pydantic_ai.models.function import FunctionModel

    result = _run_stateless(
        tmp_path, robot, FunctionModel(stream_function=stream_repair)
    )
    assert attempt == 2
    assert result.stop_reason == "finish"


def test_stream_blocked_when_scheduler_has_active_call(tmp_path: Path) -> None:
    robot = _RecordingRobot()
    tools = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        with tools.tool_operation(readonly=False):
            tools.begin_code_stream("act_1")
            tools.feed_code_json_delta(
                "act_1", json.dumps({"code": 'robo.step(label="blocked")\n'})
            )
            time.sleep(0.05)
        assert robot.events == []
    finally:
        tools.close()


def test_stateless_truncated_turn_after_streamed_step_halts_without_retry(
    tmp_path: Path,
) -> None:
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone

    from pydantic_ai.messages import (
        ModelResponse,
        TextPart,
    )
    from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse

    calls_seen = 0
    robot = _RecordingRobot()

    class _TruncatingStreamResponse(StreamedResponse):
        def __init__(self) -> None:
            super().__init__(model_request_parameters=ModelRequestParameters())
            self.finish_reason = "length"

        async def _get_event_iterator(self):
            ev1 = self._parts_manager.handle_tool_call_delta(
                vendor_part_id="t0",
                tool_name="python",
                args='{"code": "robo.step(label=\\"trunc_s1\\")\\n',
                tool_call_id="tr_1",
            )
            if ev1 is not None:
                yield ev1
            assert robot.step_started.wait(timeout=5.0)
            ev2 = self._parts_manager.handle_tool_call_delta(
                vendor_part_id="t0",
                args="x = 1",
            )
            if ev2 is not None:
                yield ev2

        @property
        def model_name(self) -> str:
            return "trunc-model"

        @property
        def provider_name(self) -> str:
            return "test"

        @property
        def provider_url(self) -> str:
            return "http://test"

        @property
        def timestamp(self) -> datetime:
            return datetime.now(timezone.utc)

    class _TruncatingModel(Model):
        @property
        def model_name(self) -> str:
            return "trunc-model"

        @property
        def system(self) -> str:
            return "test"

        async def request(self, messages, model_settings, model_request_parameters):
            nonlocal calls_seen
            calls_seen += 1
            return ModelResponse(parts=[TextPart("cut")], finish_reason="length")

        @asynccontextmanager
        async def request_stream(
            self, messages, model_settings, model_request_parameters, run_context=None
        ):
            nonlocal calls_seen
            calls_seen += 1
            yield _TruncatingStreamResponse()

    result = _run_stateless(tmp_path, robot, _TruncatingModel(), max_no_code_retries=2)
    assert result.stop_reason == "execution_state_unknown", (
        result.stop_reason,
        result.error,
    )
    assert calls_seen == 1
    assert [ev[0] for ev in robot.events] == ["trunc_s1"]


def test_code_stream_parser_facade_and_prefix_check() -> None:
    parser = CodeStreamParser()
    batches = parser.feed_json('{"code": "x = 1\\nrobo.step(label=\\"a\\")\\n')
    assert len(batches) == 1
    assert batches[0].calls_robo is True
    assert "x = 1" in batches[0].source
    assert parser.finish("x = 2\n") is None
    tail = parser.finish('x = 1\nrobo.step(label="a")\ny = 2\n')
    assert tail is not None and len(tail) == 1 and tail[0].calls_robo is False


def test_streaming_modules_respect_unidirectional_import_dag() -> None:
    root = Path(__file__).resolve().parents[4]

    def imported_modules(rel: str) -> set[str]:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
            elif isinstance(node, ast.Import):
                mods.update(alias.name for alias in node.names)
        return mods

    streaming_mods = imported_modules("rpent/code_policy/streaming.py")
    assert not any(
        m.startswith(("rpent.", "pydantic_ai", "pydantic_monty"))
        for m in streaming_mods
    )
    runtime_mods = imported_modules("rpent/code_policy/runtime.py")
    assert not any(m.startswith(("rpent.", "pydantic_ai")) for m in runtime_mods)
    for planner_file in (
        "rpent/planner/claude_code.py",
        "rpent/planner/api_loop.py",
        "rpent/planner/stateless/model_backends/api.py",
        "rpent/planner/stateless/planner.py",
    ):
        p_mods = imported_modules(planner_file)
        assert "rpent.code_policy.streaming" not in p_mods
        assert "rpent.code_policy.runtime" not in p_mods
