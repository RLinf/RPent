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

"""Unit tests for StatelessCodePolicyTools and CodeSession.namespace_epoch."""

from __future__ import annotations

import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy import runtime
from rpent.code_policy.runtime import CodeSession
from rpent.code_policy.toolkit import OPERATOR_TOOLS, CodePolicyCallLimitError
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.types import CellRecord
from rpent.planner.driver.backends.codex import CodexTextBackend
from rpent.planner.driver.policy_tools import (
    StatelessCodePolicyTools,
    _derive_stop_reason,
)
from rpent.planner.utils.http_mcp_server import HttpMcpServer
from rpent.prompt.stateless_code import (
    PYTHON_TOOL_FORMAT_GUIDANCE,
    adapt_stateless_system_prompt,
)
from rpent.prompt.stateless_code import (
    system_prompt as stateless_system_prompt,
)
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_MINI_WORKER_SCRIPT = textwrap.dedent(
    """
    import contextlib
    import io
    import json
    import sys

    sys.stdout.write(json.dumps({"kind": "ready"}) + "\\n")
    sys.stdout.flush()

    namespace = {}
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg.get("kind") != "execute":
            continue
        out = io.StringIO()
        err = io.StringIO()
        exc_info = None
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                exec(compile(msg["code"], msg["filename"], "exec"), namespace)
        except Exception as exc:
            exc_info = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "",
            }
        reply = {
            "kind": "result",
            "result": {
                "stdout": out.getvalue(),
                "stderr": err.getvalue(),
                "exception": exc_info,
            },
        }
        sys.stdout.write(json.dumps(reply) + "\\n")
        sys.stdout.flush()
    """
).strip()


class _DemoToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools(
            (
                self.observe,
                self.sense,
                self.move,
                self.secret_tool,
                self.view_env_state,
                self.request_scene_reset,
                self.request_operator_verdict,
            )
        )
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"observed": True})

    @tool(readonly=True)
    def sense(self) -> ToolResult:
        return ToolResult(data={"ok": True})

    @tool
    def move(self, dx: float) -> ToolResult:
        return ToolResult(data={"dx": dx})

    @tool(readonly=True)
    def secret_tool(self) -> ToolResult:
        return ToolResult(data={"secret": 1})

    @tool(readonly=True)
    def view_env_state(self) -> ToolResult:
        return ToolResult(data={"state": {"ee_pos": [0.0, 0.0, 0.5]}})

    @tool
    def request_scene_reset(self, reason: str = "") -> ToolResult:
        return ToolResult(data={"reset": True, "reason": reason})

    @tool
    def request_operator_verdict(self, summary: str = "") -> ToolResult:
        return ToolResult(data={"verdict": "approved", "summary": summary})

    @tool
    def finish(self, success: bool = True) -> ToolResult:
        return ToolResult(data={"_finish": True, "success": success})


def _make_fake_session_execute(
    policy: StatelessCodePolicyTools,
    responses: list[dict[str, Any]],
    *,
    finish_on_calls: set[int] | None = None,
) -> list[str]:
    seen_codes: list[str] = []
    finish_indices = finish_on_calls or set()

    def _fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
        del timeout_s
        idx = len(seen_codes)
        seen_codes.append(code)
        payload = dict(responses[idx])
        payload.setdefault("cell", idx + 1)
        payload.setdefault("namespace_epoch", 0)
        payload.setdefault("stdout", "")
        payload.setdefault("stderr", "")
        payload.setdefault("exception", None)
        payload.setdefault("interrupted", False)
        payload.setdefault("timed_out", False)
        payload.setdefault("namespace_reset", False)
        if idx in finish_indices:
            policy._finish_result = {"_finish": True, "success": True}
        return payload

    policy._session.execute = _fake_execute  # type: ignore[method-assign]
    return seen_codes


def test_excludes_operator_tools_by_default_and_exposes_execution_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=45.0,
        max_calls=12,
        exclude_tools=("secret_tool", "move"),
    )
    try:
        planner_tool_names = {decl.name for decl in policy.list_tools()}
        assert planner_tool_names == {"python"}
        for op_tool in OPERATOR_TOOLS:
            assert op_tool not in planner_tool_names

        robot_tool_names = {decl.name for decl in policy.robot_tools()}
        assert "sense" in robot_tool_names
        assert "finish" in robot_tool_names
        assert "secret_tool" not in robot_tool_names
        assert "move" not in robot_tool_names
        for op_tool in OPERATOR_TOOLS:
            assert op_tool not in robot_tool_names

        assert policy.execution_limits == {"timeout_s": 45.0, "max_act_calls": 12}
        assert policy.namespace_epoch == 0
    finally:
        policy.close()


def test_has_underlying_tool_and_execute_host_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
        exclude_tools=("view_env_state", "secret_tool"),
    )
    try:
        assert policy.has_underlying_tool("view_env_state") is True
        assert policy.has_underlying_tool("secret_tool") is True
        assert policy.has_underlying_tool("nonexistent_tool") is False

        # Host tool can execute even though excluded from planner declarations.
        view_res = policy.execute_host_tool("view_env_state", {})
        assert not view_res.is_error
        assert view_res.data == {"state": {"ee_pos": [0.0, 0.0, 0.5]}}

        unknown_res = policy.execute_host_tool("nonexistent_tool", {})
        assert unknown_res.is_error
        assert "unknown tool" in unknown_res.data["error"]
    finally:
        policy.close()


def _collect_cells(policy: Any, sink: list) -> None:
    """Append each new last_cell_record to sink after python/execute_tool."""

    def _wrap(name: str) -> None:
        inner = getattr(policy, name)

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return inner(*args, **kwargs)
            finally:
                rec = policy.last_cell_record
                if rec is not None and not any(rec is r for r in sink):
                    sink.append(rec)

        setattr(policy, name, _wrapped)

    _wrap("execute_tool")
    _wrap("python")


def test_cell_callback_receives_new_cell_record_fields_and_stop_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    received_init: list[CellRecord] = []

    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
    )
    _collect_cells(policy, received_init)
    try:
        responses = [
            {
                "cell": 7,
                "namespace_epoch": 2,
                "elapsed_s": 1.75,
                "exception": {
                    "type": "RuntimeError",
                    "message": "boom",
                    "traceback": "tb line",
                },
                "interrupted": False,
                "timed_out": False,
                "namespace_reset": False,
            },
            {
                "cell": 8,
                "namespace_epoch": 2,
                "elapsed_s": 120.0,
                "exception": None,
                "interrupted": True,
                "timed_out": True,
                "namespace_reset": True,
            },
        ]
        call_idx = 0

        def _fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
            nonlocal call_idx
            del code, timeout_s
            resp = dict(responses[call_idx])
            call_idx += 1
            policy._calls = 2
            policy._cell_calls = [
                {
                    "cell": resp["cell"],
                    "call": 1,
                    "tool": "sense",
                    "arguments": {},
                    "result": {"ok": True},
                },
                {
                    "cell": resp["cell"],
                    "call": 2,
                    "tool": "move",
                    "arguments": {"dx": 0.2},
                    "result": {"dx": 0.2},
                },
            ]
            return resp

        policy._session.execute = _fake_execute  # type: ignore[method-assign]

        policy.begin_turn(4)
        policy.execute_tool("python", {"code": "x = 1"})

        assert len(received_init) == 1
        rec = received_init[0]
        assert rec.cell_id == 7
        assert rec.turn == 4
        assert rec.epoch == 2
        assert rec.namespace_reset is False
        assert rec.elapsed_s == 1.75
        assert rec.stop_reason == "exception"
        assert rec.error == "RuntimeError: boom\ntb line"
        assert rec.finished is False
        assert len(rec.calls) == 2
        assert rec.calls[0]["tool"] == "sense"
        assert rec.calls[1]["tool"] == "move"
        assert policy.last_cell_record == rec

        policy.begin_turn(5)
        policy.execute_tool("python", {"code": "while True: pass"})
        assert len(received_init) == 2
        rec2 = received_init[1]
        assert rec2.cell_id == 8
        assert rec2.turn == 5
        assert rec2.stop_reason == "timed_out"
        assert rec2.namespace_reset is True
    finally:
        policy.close()


def test_terminal_finish_result_latches_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    records: list[CellRecord] = []
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
    )
    _collect_cells(policy, records)
    try:
        seen = _make_fake_session_execute(
            policy,
            [{"cell": 1, "elapsed_s": 0.42, "namespace_epoch": 0}],
            finish_on_calls={0},
        )

        policy.begin_turn(0)
        res = policy.execute_tool("python", {"code": "robo.finish(success=True)"})
        assert res.data == {"_finish": True, "success": True}
        assert policy.finish_result == {"_finish": True, "success": True}
        assert records[0].cell_id == 1
        assert records[0].finished is True
        assert records[0].stop_reason == "finished"
        assert records[0].elapsed_s == 0.42

        # Even after begin_turn, latched finish rejects further cells.
        policy.begin_turn(1)
        rejected = policy.execute_tool("python", {"code": "print('after finish')"})
        assert rejected.data["code"] == "already_finished"
        assert "already finished" in rejected.data["error"].lower()
        assert len(seen) == 1

        rejected2 = policy.execute_tool(
            "python", {"code": "print('direct after finish')"}
        )
        assert rejected2.data["code"] == "already_finished"
        assert "already finished" in rejected2.data["error"].lower()
        assert len(seen) == 1
    finally:
        policy.close()


def test_cancel_active_and_wait_and_namespace_epoch_increments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    worker_file = tmp_path / "mini_worker.py"
    worker_file.write_text(_MINI_WORKER_SCRIPT, encoding="utf-8")

    monkeypatch.setattr(
        runtime,
        "worker_command",
        lambda scratch: ([sys.executable, "-u", str(worker_file)], {}),
    )

    robot = _DemoToolkit(tmp_path / "robot")
    records: list[CellRecord] = []
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=5.0,
    )
    _collect_cells(policy, records)
    try:
        assert policy.namespace_epoch == 0

        policy.begin_turn(0)
        r1 = policy.execute_tool("python", {"code": "x = 41"})
        assert r1.data["exception"] is None
        assert policy.namespace_epoch == 0
        assert records[-1].epoch == 0
        assert records[-1].stop_reason == "completed"

        # Launch a long-running cell and cancel it via cancel_active_and_wait.
        import socket

        policy.begin_turn(1)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(5.0)
        port = srv.getsockname()[1]
        cell_out: list[ToolResult] = []
        t = threading.Thread(
            target=lambda: cell_out.append(
                policy.execute_tool(
                    "python",
                    {
                        "code": (
                            f"import socket, time\n"
                            f"socket.create_connection(('127.0.0.1', {port})).close()\n"
                            f"time.sleep(5)"
                        )
                    },
                )
            )
        )
        t.start()
        try:
            conn, _ = srv.accept()
            conn.close()
        finally:
            srv.close()
        drained = policy.cancel_active_and_wait(timeout_s=5.0)
        assert drained is True
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert len(cell_out) == 1
        assert cell_out[0].data["interrupted"] is True
        assert cell_out[0].data["namespace_epoch"] == 1
        assert policy.namespace_epoch == 1
        assert records[-1].epoch == 1
        assert records[-1].stop_reason == "interrupted"
        assert records[-1].namespace_reset is True

        # Resume and run a new cell: fresh worker keeps the incremented namespace_epoch.
        policy.resume_calls()
        policy.begin_turn(2)
        r3 = policy.execute_tool("python", {"code": "assert 'x' not in globals()"})
        assert r3.data["exception"] is None
        assert policy.namespace_epoch == 1
        assert records[-1].epoch == 1
    finally:
        policy.close()


def test_code_session_namespace_epoch_increments_on_worker_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_file = tmp_path / "mini_worker.py"
    worker_file.write_text(_MINI_WORKER_SCRIPT, encoding="utf-8")

    monkeypatch.setattr(
        runtime,
        "worker_command",
        lambda scratch: ([sys.executable, "-u", str(worker_file)], {}),
    )

    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    try:
        assert session.namespace_epoch == 0

        r1 = session.execute("x = 41\nprint(x)", timeout_s=5)
        assert r1["exception"] is None
        assert r1["stdout"] == "41\n"
        assert r1["namespace_epoch"] == 0
        assert session.namespace_epoch == 0

        r2 = session.execute("print(x + 1)", timeout_s=5)
        assert r2["exception"] is None
        assert r2["stdout"] == "42\n"
        assert r2["namespace_epoch"] == 0

        r3 = session.execute("import time\ntime.sleep(5)", timeout_s=0.15)
        assert r3["interrupted"] is True
        assert r3["timed_out"] is True
        assert r3["namespace_reset"] is True
        assert r3["namespace_epoch"] == 1
        assert session.namespace_epoch == 1

        session.resume()
        r4 = session.execute("print('x' in globals())", timeout_s=5)
        assert r4["exception"] is None
        assert r4["stdout"] == "False\n"
        assert r4["namespace_epoch"] == 1
        assert session.namespace_epoch == 1

        session.cancel()
        assert session.namespace_epoch == 2
        session.resume()
        r5 = session.execute("print('restarted')", timeout_s=5)
        assert r5["exception"] is None
        assert r5["stdout"] == "restarted\n"
        assert r5["namespace_epoch"] == 2
        assert session.namespace_epoch == 2
    finally:
        session.close()


def test_prestart_execute_exception_records_error_and_does_not_lock_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    records: list[CellRecord] = []
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
    )
    _collect_cells(policy, records)
    try:
        oversized_code = "x = '" + ("a" * (65 * 1024)) + "'"

        # 1) Via execute_tool: CodeSession.execute rejects >64 KiB with ValueError
        # before starting the worker, yet the error CellRecord is emitted.
        policy.begin_turn(0)
        res = policy.execute_tool("python", {"code": oversized_code})
        assert res.is_error
        assert "64 KiB" in res.data["error"]
        assert len(records) == 1
        rec0 = records[0]
        assert rec0.turn == 0
        assert rec0.stop_reason == "error"
        assert rec0.finished is False
        assert rec0.error is not None and rec0.error.startswith("ValueError:")
        assert policy.last_cell_record == rec0

        # 2) Direct python() call also emits a failed CellRecord and re-raises ValueError.
        policy.begin_turn(1)
        with pytest.raises(ValueError, match="64 KiB"):
            policy.python(oversized_code)
        assert len(records) == 2
        rec1 = records[1]
        assert rec1.turn == 1
        assert rec1.stop_reason == "error"
        assert rec1.finished is False
        assert rec1.error is not None and rec1.error.startswith("ValueError:")
        assert policy.last_cell_record == rec1

        # 3) Subsequent turn is not locked and executes normally.
        _make_fake_session_execute(policy, [{"cell": 1, "namespace_epoch": 0}])
        policy.begin_turn(2)
        ok_res = policy.execute_tool("python", {"code": "y = 1"})
        assert not ok_res.is_error
        assert ok_res.data["cell"] == 1
        assert len(records) == 3
        assert records[2].turn == 2
        assert records[2].stop_reason == "completed"
    finally:
        policy.close()


def test_default_excludes_observe_and_keeps_host_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        robot_tool_names = {decl.name for decl in policy.robot_tools()}
        assert "observe" not in robot_tool_names
        assert policy.has_underlying_tool("observe") is True
        assert not hasattr(policy, "set_on_cell_record")
        assert not hasattr(policy, "set_cell_callback")
    finally:
        policy.close()


def test_dispatch_call_limit_error_and_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path, max_calls=1)
    try:
        assert policy._dispatch("sense", {}) == {"ok": True}
        with pytest.raises(CodePolicyCallLimitError, match="Primitive call budget"):
            policy._dispatch("sense", {})
        assert policy.execution_uncertain is False

        assert (
            _derive_stop_reason(
                {
                    "exception": {
                        "type": "CodePolicyCallLimitError",
                        "message": "Primitive call budget exhausted for this cell",
                    }
                },
                None,
                act_call_limit_reached=True,
            )
            == "act_call_limit"
        )
        assert (
            _derive_stop_reason(
                {
                    "exception": {
                        "type": "CodePolicyCallLimitError",
                        "message": "Primitive call budget exhausted for this cell",
                    }
                },
                None,
                act_call_limit_reached=False,
            )
            == "exception"
        )
        assert (
            _derive_stop_reason(
                {
                    "exception": {
                        "type": "RuntimeError",
                        "message": "act_call_limit_reached",
                    }
                },
                None,
                act_call_limit_reached=True,
            )
            == "act_call_limit"
        )
    finally:
        policy.close()


def test_terminal_episode_blocks_motion_tools_and_allows_readonly_and_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        with robot.state.record_step(
            state={"done": True},
            terminated=True,
            truncated=False,
        ):
            pass
        blocked_term = policy._dispatch("move", {"dx": 0.1})
        assert isinstance(blocked_term, dict)
        assert "terminated" in blocked_term["error"]
        assert blocked_term["terminated"] is True
        assert blocked_term["truncated"] is False
        assert "robo.finish(...)" in blocked_term["hint"]
        assert "inspect the final state/observation" in blocked_term["hint"]
        assert policy.execution_uncertain is False

        # Truncated episodes are also blocked for motion tools with a structured dict.
        with robot.state.record_step(
            state={"timeout": True},
            terminated=False,
            truncated=True,
        ):
            pass
        blocked_trunc = policy._dispatch("move", {"dx": 0.1})
        assert isinstance(blocked_trunc, dict)
        assert "truncated" in blocked_trunc["error"]
        assert blocked_trunc["terminated"] is False
        assert blocked_trunc["truncated"] is True
        assert "robo.finish(...)" in blocked_trunc["hint"]
        assert policy.execution_uncertain is False

        # Readonly and finish tools remain allowed in terminal state.
        assert policy._dispatch("sense", {}) == {"ok": True}
        assert policy._dispatch("finish", {"success": True}) is None
    finally:
        policy.close()


def test_tool_resets_episode_allows_reset_after_failed_termination_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _ResettableToolkit(_DemoToolkit):
        def _register_common_tools(self) -> None:
            super()._register_common_tools()
            self.add_tool(self.reset_scene)

        @tool(resets_episode=True)
        def reset_scene(self) -> ToolResult:
            return ToolResult(data={"reset": True})

    robot = _ResettableToolkit(tmp_path / "robot")
    assert robot.get_tool("move").resets_episode is False
    reset_decl = robot.get_tool("reset_scene")
    assert reset_decl is not None
    assert reset_decl.resets_episode is True
    assert "resets_episode" not in reset_decl.input_schema.get("properties", {})

    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        # Failed termination blocks regular motion tools but permits resets_episode=True.
        with robot.state.record_step(
            state={"reason": "failed", "success": False},
            terminated=True,
            truncated=False,
        ):
            pass
        blocked = policy._dispatch("move", {"dx": 0.1})
        assert isinstance(blocked, dict) and "terminated" in blocked["error"]
        assert policy._dispatch("reset_scene", {}) == {"reset": True}

        # Succeeded termination blocks even resets_episode=True tools.
        with robot.state.record_step(
            state={"reason": "success", "success": True},
            terminated=True,
            truncated=False,
        ):
            pass
        blocked_after_success = policy._dispatch("reset_scene", {})
        assert (
            isinstance(blocked_after_success, dict)
            and "terminated" in blocked_after_success["error"]
        )
    finally:
        policy.close()
        robot.close()


def test_dispatch_paused_or_closed_scheduler_does_not_latch_execution_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        policy._scheduler.cancel(close=False)
        with pytest.raises(RuntimeError, match="cancelled"):
            policy._dispatch("move", {"dx": 0.1})
        assert policy.execution_uncertain is False

        policy._scheduler.cancel(close=True)
        with pytest.raises(RuntimeError, match="cancelled"):
            policy._dispatch("move", {"dx": 0.1})
        assert policy.execution_uncertain is False
    finally:
        policy.close()


def test_execution_uncertain_tracks_non_readonly_failures_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert policy.execution_uncertain is False

        def _failing_execute(name: str, arguments: dict[str, Any]) -> ToolResult:
            del arguments
            if name == "sense":
                raise RuntimeError("sensor read glitch")
            raise RuntimeError("actuator communication lost")

        monkeypatch.setattr(robot, "execute_tool", _failing_execute)

        # Readonly failure does not mark execution_uncertain.
        with pytest.raises(RuntimeError, match="sensor read glitch"):
            policy._dispatch("sense", {})
        assert policy.execution_uncertain is False

        # Non-readonly failure marks execution_uncertain=True.
        with pytest.raises(RuntimeError, match="actuator communication lost"):
            policy._dispatch("move", {"dx": 0.1})
        assert policy.execution_uncertain is True
    finally:
        policy.close()


def test_uncertain_on_error_override_and_cancel_error_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _CustomToolkit(_DemoToolkit):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.add_tools((self.readonly_uncertain, self.write_certain))

        @tool(readonly=True, uncertain_on_error=True)
        def readonly_uncertain(self) -> ToolResult:
            return ToolResult(data={"ok": True})

        @tool(readonly=False, uncertain_on_error=False)
        def write_certain(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    robot = _CustomToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:

        def _boom(name: str, arguments: dict[str, Any]) -> ToolResult:
            del arguments
            raise RuntimeError(f"boom:{name}")

        monkeypatch.setattr(robot, "execute_tool", _boom)

        # uncertain_on_error=False keeps execution_uncertain False even for non-readonly.
        with pytest.raises(RuntimeError, match="boom:write_certain"):
            policy._dispatch("write_certain", {})
        assert policy.execution_uncertain is False

        # uncertain_on_error=True sets execution_uncertain True even for readonly.
        with pytest.raises(RuntimeError, match="boom:readonly_uncertain"):
            policy._dispatch("readonly_uncertain", {})
        assert policy.execution_uncertain is True
    finally:
        policy.close()

    # _cancel_error from CodePolicyTools marks execution_uncertain=True.
    policy2 = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p2")
    try:
        assert policy2.execution_uncertain is False
        policy2._cancel_error = RuntimeError("cancel drain failed")
        assert policy2.execution_uncertain is True
    finally:
        policy2._cancel_error = None
        policy2.close()


def test_python_tool_result_omits_calls_while_cell_record_keeps_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    records: list[CellRecord] = []
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
    )
    _collect_cells(policy, records)
    try:

        def _fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
            del code, timeout_s
            policy._calls = 1
            policy._cell_calls = [
                {
                    "cell": 1,
                    "call": 1,
                    "tool": "sense",
                    "arguments": {},
                    "result": {"ok": True},
                }
            ]
            return {
                "cell": 1,
                "namespace_epoch": 0,
                "stdout": "",
                "stderr": "",
                "exception": None,
                "interrupted": False,
                "timed_out": False,
                "namespace_reset": False,
            }

        policy._session.execute = _fake_execute  # type: ignore[method-assign]
        policy.begin_turn(0)
        res = policy.execute_tool("python", {"code": "robo.sense()"})
        assert "calls" not in res.data
        assert len(records) == 1
        assert len(records[0].calls) == 1
        assert records[0].calls[0]["tool"] == "sense"
    finally:
        policy.close()


def test_stateless_prompt_guidance_anti_escaping_and_protected_sections() -> None:
    assert "real newlines" in PYTHON_TOOL_FORMAT_GUIDANCE
    assert "\\n" in PYTHON_TOOL_FORMAT_GUIDANCE

    raw = (
        "Call python(code) once per turn.\n\n"
        "API REFERENCE:\n"
        "Example: python(code='pass')\n\n"
        "TASK:\n"
        "Mention python(code) literally here.\n"
    )
    adapted = adapt_stateless_system_prompt(
        raw, transport="codex", python_tool_format=True
    )
    head, tail = adapted.split("API REFERENCE:", 1)
    assert "tools.mcp__rpent__python(code)" in head
    assert (
        "tools.mcp__rpent__python(code"
        not in tail.split("Tool call formatting rules:")[0]
    )
    assert "Example: python(code='pass')" in tail
    assert "Mention python(code) literally here." in tail
    # Idempotent on repeated adaptation.
    assert (
        adapt_stateless_system_prompt(
            adapted, transport="codex", python_tool_format=True
        )
        == adapted
    )

    # PromptBundle.render top-level banners for Robot operating knowledge and
    # API reference are also protected (case-insensitive).
    banner_prompt = (
        "Submit one python(code) per turn.\n\n"
        "═══════════════════════════════════════════════════════════════════════\n"
        "Robot operating knowledge\n"
        "═══════════════════════════════════════════════════════════════════════\n"
        "Do not rewrite python(code='robot') here.\n\n"
        "═══════════════════════════════════════════════════════════════════════\n"
        "API reference\n"
        "═══════════════════════════════════════════════════════════════════════\n"
        "Do not rewrite python(code='api') here.\n"
    )
    adapted_banner = adapt_stateless_system_prompt(banner_prompt, transport="codex")
    head_b, tail_b = adapted_banner.split("Robot operating knowledge", 1)
    assert "tools.mcp__rpent__python(code)" in head_b
    assert "tools.mcp__rpent__python(code" not in tail_b
    assert "python(code='robot')" in tail_b
    assert "python(code='api')" in tail_b

    api_only_banner = (
        "Submit one python(code) per turn.\n\n"
        "══════════\n"
        "api reference\n"
        "══════════\n"
        "Keep python(code='literal') untouched.\n"
    )
    adapted_api_only = adapt_stateless_system_prompt(api_only_banner, transport="codex")
    head_a, tail_a = adapted_api_only.split("api reference", 1)
    assert "tools.mcp__rpent__python(code)" in head_a
    assert "Keep python(code='literal') untouched." in tail_a


def test_http_mcp_server_stop_returns_false_and_retains_refs_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    server = HttpMcpServer(robot)

    class _FakeServer:
        def __init__(self) -> None:
            self.should_exit = False

    class _HangingThread:
        def __init__(self, alive: bool) -> None:
            self._alive = alive
            self.join_timeouts: list[float | None] = []

        def join(self, timeout: float | None = None) -> None:
            self.join_timeouts.append(timeout)

        def is_alive(self) -> bool:
            return self._alive

    fake_srv = _FakeServer()
    hanging_thread = _HangingThread(alive=True)
    server._server = fake_srv  # type: ignore[assignment]
    server._thread = hanging_thread  # type: ignore[assignment]

    assert server.stop(timeout_s=0.1) is False
    assert fake_srv.should_exit is True
    assert server._server is fake_srv
    assert server._thread is hanging_thread

    exited_thread = _HangingThread(alive=False)
    server._thread = exited_thread  # type: ignore[assignment]
    assert server.stop(timeout_s=0.1) is True
    assert server._server is None
    assert server._thread is None


def test_stateless_prompt_adaptation() -> None:
    from rpent.planner.context.history_first import HistoryFirstStrategy

    sections = stateless_system_prompt({"timeout_s": 60, "max_act_calls": 10})
    combined = "\n".join(str(v) for v in sections.values())
    assert 'robo.finish(status="stuck", summary="...")' in combined
    assert "act_range" not in combined
    assert "max_act_calls" in combined

    hf_adapted = HistoryFirstStrategy().adapt_system_prompt(combined)
    assert "act_range" in hf_adapted
    # Idempotent when applied twice.
    assert HistoryFirstStrategy().adapt_system_prompt(hf_adapted) == hf_adapted

    codex_adapted = adapt_stateless_system_prompt(
        "Call `python`, `python(code=...)`, or `python(code)` once.",
        transport="codex",
        python_tool_format=True,
    )
    assert "tools.mcp__rpent__python(code=...)" in codex_adapted
    assert "tools.mcp__rpent__python(code)" in codex_adapted
    assert "`tools.mcp__rpent__python`" in codex_adapted

    api_adapted = adapt_stateless_system_prompt(
        "Call `python(code=...)` once.",
        transport="api",
        python_tool_format=True,
    )
    assert "python(code=...)" in api_adapted
    assert PYTHON_TOOL_FORMAT_GUIDANCE in api_adapted


def test_terminal_episode_blocked_calls_count_budget_and_log_calls_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(
        robot,
        output_dir=tmp_path,
        max_calls=2,
    )
    try:
        with robot.state.record_step(
            state={"done": True},
            terminated=True,
            truncated=False,
        ):
            pass
        policy.begin_turn(1)
        res1 = policy._dispatch("move", {"dx": 0.1})
        res2 = policy._dispatch("move", {"dx": 0.2})
        assert isinstance(res1, dict) and "robo.finish(...)" in res1["hint"]
        assert isinstance(res2, dict) and "robo.finish(...)" in res2["hint"]
        assert policy._calls == 2
        with pytest.raises(CodePolicyCallLimitError):
            policy._dispatch("move", {"dx": 0.3})

        # Verify calls were persisted to calls.jsonl and propagated into CellRecord.calls.
        calls_jsonl = [
            json.loads(line)
            for line in (tmp_path / "code_policy" / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(calls_jsonl) == 2
        assert all(entry["tool"] == "move" for entry in calls_jsonl)
        assert all(
            "Episode already terminated" in entry["result"]["error"]
            for entry in calls_jsonl
        )

        policy._after_python_cell(
            "robo.move(dx=0.1)",
            {
                "cell": 1,
                "namespace_epoch": 0,
                "namespace_reset": False,
                "elapsed_s": 0.01,
                "interrupted": False,
                "timed_out": False,
                "exception": None,
            },
            None,
        )
        rec = policy.last_cell_record
        assert rec is not None
        assert len(rec.calls) == 2
        assert rec.calls[0]["result"]["terminated"] is True
        assert robot.tool_calls_used == 0
    finally:
        policy.close()


def test_stateless_prompt_python_tool_name_and_codex_async_protocol() -> None:
    sections = stateless_system_prompt(
        {"timeout_s": 60, "max_act_calls": 10},
    )
    turn_model = adapt_stateless_system_prompt(
        str(sections["Stateless turn model"]),
        transport="codex",
    )
    limits = str(sections["Workspace and execution limits"])
    assert "`tools.mcp__rpent__python(code)`" in turn_model
    assert "`tools.mcp__rpent__python`" in turn_model
    assert "Per-cell wall-clock timeout (`timeout_s`): 60s" in " ".join(limits.split())
    assert "Per-cell `robo.*` primitive call limit (`max_act_calls`): 10" in " ".join(
        limits.split()
    )

    codex_adapted = adapt_stateless_system_prompt(
        "Submit one python(code) call per turn.",
        transport="codex",
    )
    assert '{"accepted": true, "cell_id": ...}' in codex_adapted
    assert "do not infer execution success or submit a second call" in codex_adapted
    assert (
        adapt_stateless_system_prompt(codex_adapted, transport="codex") == codex_adapted
    )


def test_stateless_policy_tools_mark_worker_unreaped_skips_blocking_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mark_worker_unreaped causes close() to return immediately without calling super().close()."""
    from rpent.code_policy.runtime import CodeSession, _State

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    cancel_wait_called = False

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal cancel_wait_called
        cancel_wait_called = True
        return True

    monkeypatch.setattr(policy, "cancel_active_and_wait", _fail_if_called)
    policy.mark_worker_unreaped()
    policy.close()
    assert cancel_wait_called is False

    # Also verify CodeSession.close(timeout_s=...) does not deadlock when stuck in STOPPING.
    session = CodeSession(tools=[], dispatch=lambda _n, _a: None, workspace=tmp_path)
    with session._condition:
        session._state = _State.STOPPING
        session._draining = True
    session.close(timeout_s=0.02)
    assert session._state is _State.CLOSED


def test_code_policy_tools_cancel_active_and_wait_bounded_when_session_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cancel_active_and_wait(timeout_s=...) returns False without deadlocking if _draining stays True."""
    import time as time_mod

    from rpent.code_policy.runtime import _State

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    with policy._session._condition:
        policy._session._state = _State.STOPPING
        policy._session._draining = True
        policy._session._drain_thread = -1

    started = time_mod.monotonic()
    drained = policy.cancel_active_and_wait(timeout_s=0.05)
    elapsed = time_mod.monotonic() - started
    assert drained is False
    assert elapsed < 1.0


def test_stateless_policy_tools_unreaped_close_still_reaps_session_and_resumes_toolkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mark_worker_unreaped close() still closes scheduler/session (bounded) and restores underlying toolkit."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    session_close_timeouts: list[float] = []
    resume_timeouts: list[float | None] = []

    def _track_session_close(*, timeout_s: float = 5.0) -> None:
        session_close_timeouts.append(timeout_s)

    orig_resume = robot.resume_calls

    def _track_resume(timeout_s: float | None = None) -> bool:
        resume_timeouts.append(timeout_s)
        return orig_resume(timeout_s=timeout_s)

    monkeypatch.setattr(policy._session, "close", _track_session_close)
    monkeypatch.setattr(robot, "resume_calls", _track_resume)

    policy.mark_worker_unreaped()
    policy.close()

    assert policy._scheduler.closed is True
    assert len(session_close_timeouts) == 1
    assert session_close_timeouts[0] <= 1.0
    assert len(resume_timeouts) == 1
    assert resume_timeouts[0] is not None and resume_timeouts[0] <= 1.0


def test_stateless_policy_tools_act_call_limit_caught_in_cell_still_records_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catching CodePolicyCallLimitError inside a cell still records stop_reason='act_call_limit'."""
    from rpent.code_policy.toolkit import CodePolicyCallLimitError

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path, max_calls=1)
    policy.begin_turn(1)
    policy._calls = 1
    with pytest.raises(CodePolicyCallLimitError):
        policy._dispatch("move", {"dx": 0.1})

    policy._after_python_cell(
        "try:\n  robo.step()\n  robo.step()\nexcept Exception:\n  pass",
        {
            "cell": 1,
            "namespace_epoch": 0,
            "namespace_reset": False,
            "elapsed_s": 0.01,
            "timed_out": False,
            "interrupted": False,
            "exception": None,
            "calls": [],
        },
        None,
    )
    assert policy.last_cell_record is not None
    assert policy.last_cell_record.stop_reason == "act_call_limit"


def test_code_session_close_timeout_kill_closes_pipes_and_clears_process(
    tmp_path: Path,
) -> None:
    """When CodeSession.close() times out waiting for drain, it closes stdio pipes and clears _process."""
    from rpent.code_policy.runtime import CodeSession, _State

    class _DummyStream:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _DummyProcess:
        def __init__(self) -> None:
            self.stdin = _DummyStream()
            self.stdout = _DummyStream()
            self.killed = False
            self.waited = False

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.waited = True
            return -9

    session = CodeSession(
        tools={},
        dispatch=lambda _n, _a: {},
        workspace=tmp_path,
    )
    dummy_proc = _DummyProcess()
    with session._condition:
        session._state = _State.RUNNING
        session._draining = True
        session._process = dummy_proc  # type: ignore[assignment]

    session.close(timeout_s=0.01)

    assert dummy_proc.killed is True
    assert dummy_proc.waited is True
    assert dummy_proc.stdin.closed is True
    assert dummy_proc.stdout.closed is True
    assert session._process is None


def test_code_session_execute_finally_preserves_closed_after_close_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """execute() finally must not overwrite _State.CLOSED after close() times out."""
    import threading

    from rpent.code_policy.runtime import CodeSession, _State

    calling_worker = tmp_path / "calling_worker.py"
    calling_worker.write_text(
        textwrap.dedent(
            """
            import json, sys
            sys.stdout.write(json.dumps({"kind": "ready"}) + "\\n")
            sys.stdout.flush()
            for raw in sys.stdin:
                msg = json.loads(raw)
                if msg.get("kind") == "execute":
                    sys.stdout.write(
                        json.dumps({"kind": "call", "name": "block", "arguments": {}}) + "\\n"
                    )
                    sys.stdout.flush()
                    sys.stdin.readline()
                    sys.stdout.write(
                        json.dumps({"kind": "result", "result": {"stdout": "", "stderr": "", "exception": None}}) + "\\n"
                    )
                    sys.stdout.flush()
            """
        ).strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runtime,
        "worker_command",
        lambda scratch: ([sys.executable, "-u", str(calling_worker)], {}),
    )

    entered = threading.Event()
    release = threading.Event()

    def _blocking_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        del name, args
        entered.set()
        release.wait(timeout=5.0)
        return {"ok": True}

    session = CodeSession(
        tools=["block"],
        dispatch=_blocking_dispatch,
        workspace=tmp_path,
    )
    exec_result: dict[str, Any] = {}
    exec_errors: list[BaseException] = []

    def _run_exec() -> None:
        try:
            exec_result.update(session.execute("robo.block()", timeout_s=5.0))
        except BaseException as exc:  # pragma: no cover - defensive capture
            exec_errors.append(exc)

    worker_thread = threading.Thread(target=_run_exec, daemon=True)
    worker_thread.start()
    assert entered.wait(timeout=5.0), "execute() did not reach dispatch"

    session.close(timeout_s=0.05)
    assert session._state is _State.CLOSED

    release.set()
    worker_thread.join(timeout=5.0)
    assert not worker_thread.is_alive()
    assert not exec_errors
    assert exec_result["interrupted"] is True
    assert exec_result["namespace_reset"] is True
    assert session._state is _State.CLOSED

    with pytest.raises(RuntimeError, match="Code session is closed"):
        session.execute("x = 1", timeout_s=1.0)


def test_stateless_policy_tools_pre_start_exception_does_not_mark_execution_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exceptions raised before a cell starts must not set execution_uncertain."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)

    policy.begin_turn(1)
    oversized_code = "x = 1\n" * 20000
    with pytest.raises(ValueError, match="64 KiB"):
        policy.python(oversized_code)
    assert policy.execution_uncertain is False

    policy.close()
    policy.begin_turn(2)
    with pytest.raises(RuntimeError, match="Code session is closed"):
        policy.python("x = 1")
    assert policy.execution_uncertain is False


def test_stateless_policy_tools_close_unreaped_custom_session_with_bounded_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() in unreaped path calls custom session.close(timeout_s=...) with bounded timeout."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)

    received_timeouts: list[float | None] = []

    class _CustomSession:
        worker_unreaped = False

        def close(self, *, timeout_s: float | None = None) -> None:
            received_timeouts.append(timeout_s)

    policy._session.close()
    policy._session = _CustomSession()  # type: ignore[assignment]
    policy.mark_worker_unreaped()
    policy.close()
    assert received_timeouts == [0.5]


def test_default_execution_limits_timeout_and_max_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert policy.execution_limits == {
            "timeout_s": 600.0,
            "max_act_calls": 32,
        }
    finally:
        policy.close()


def test_operator_tools_helpers_and_codex_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _NoOperatorToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )
            self.add_tool(self.sense)

        def _register_common_tools(self) -> None:
            return None

        @tool(readonly=True)
        def sense(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    # 1) Toolkit with operator tools: exposed via operator_tool_names/operator_tools,
    # executable via execute_operator_tool, and rejected by Codex guard.
    robot = _DemoToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert policy.operator_tool_names() == (
            "request_operator_verdict",
            "request_scene_reset",
        )
        op_decls = policy.operator_tools()
        assert [decl.name for decl in op_decls] == [
            "request_operator_verdict",
            "request_scene_reset",
        ]

        res = policy.execute_operator_tool(
            "request_operator_verdict", {"summary": "looks good"}
        )
        assert not res.is_error
        assert res.data == {"verdict": "approved", "summary": "looks good"}

        with pytest.raises(ValueError, match="not an operator tool"):
            policy.execute_operator_tool("sense", {})

        with pytest.raises(
            ValueError, match="Stateless Codex planner does not support operator tools"
        ):
            CodexTextBackend().validate_policy_tools(policy)
    finally:
        policy.close()

    # 2) Toolkit without operator tools: empty lists, ValueError on unregistered op tool,
    # and Codex guard passes cleanly.
    plain_robot = _NoOperatorToolkit(tmp_path / "plain_robot")
    plain_policy = StatelessCodePolicyTools(plain_robot, output_dir=tmp_path / "plain")
    try:
        assert plain_policy.operator_tool_names() == ()
        assert plain_policy.operator_tools() == []
        with pytest.raises(ValueError, match="not registered"):
            plain_policy.execute_operator_tool("request_scene_reset", {})
        CodexTextBackend().validate_policy_tools(plain_policy)
    finally:
        plain_policy.close()


def test_operator_tool_finish_latches_terminal_result_and_blocks_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator tool returning _finish=True latches finish_result and blocks further python cells."""
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _FinishOperatorToolkit(_DemoToolkit):
        @tool(name="request_operator_verdict")
        def request_operator_verdict(self, summary: str = "done") -> ToolResult:
            return ToolResult(
                data={"_finish": True, "status": "success", "summary": summary}
            )

    policy = StatelessCodePolicyTools(
        _FinishOperatorToolkit(tmp_path / "robot"), output_dir=tmp_path
    )
    try:
        res = policy.execute_operator_tool(
            "request_operator_verdict", {"summary": "all good"}
        )
        assert not res.is_error
        assert policy.finish_result == {
            "_finish": True,
            "status": "success",
            "summary": "all good",
        }
        blocked = policy.execute_tool("python", {"code": "x = 1"})
        assert blocked.is_error
        assert blocked.data.get("code") == "already_finished"
    finally:
        policy.close()


def test_execute_python_cell_safely_preserves_drain_ok_on_second_cancelled_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When cancel_active_and_wait returns True before cancel_and_wait raises CancelledError, worker_unreaped stays False."""
    import asyncio

    from rpent.planner.driver import policy_tools as pt_mod

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    policy = StatelessCodePolicyTools(
        _DemoToolkit(tmp_path / "robot"), output_dir=tmp_path
    )

    started = threading.Event()
    release = threading.Event()

    def _slow_exec(code: str, *, timeout_s: float) -> dict[str, Any]:
        del code, timeout_s
        started.set()
        release.wait(timeout=2.0)
        return {
            "cell": 1,
            "namespace_epoch": 0,
            "stdout": "",
            "stderr": "",
            "exception": None,
        }

    policy._session.execute = _slow_exec  # type: ignore[method-assign]

    def _cancel_ok(timeout_s: float | None = None) -> bool:
        del timeout_s
        release.set()
        return True

    monkeypatch.setattr(policy, "cancel_active_and_wait", _cancel_ok)

    async def _fake_cancel_and_wait(fn: Any) -> bool:
        fn()
        raise asyncio.CancelledError

    monkeypatch.setattr(pt_mod, "cancel_and_wait", _fake_cancel_and_wait)

    async def _run() -> None:
        task = asyncio.create_task(pt_mod._execute_python_cell_safely(policy, "x = 1"))
        await asyncio.to_thread(started.wait, 2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(_run())
        assert policy.worker_unreaped is False
    finally:
        release.set()
        policy.close()


def test_execute_operator_tool_latches_execution_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")

    @tool(name="request_scene_reset", readonly=False)
    def request_scene_reset(reason: str) -> ToolResult:
        if reason == "boom":
            raise RuntimeError("operator rpc failed")
        return ToolResult(data={"reset": True}, execution_uncertain=True)

    robot.add_tool(request_scene_reset, replace=True)

    policy1 = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p1")
    try:
        res = policy1.execute_operator_tool(
            "request_scene_reset", {"reason": "uncertain"}
        )
        assert res.execution_uncertain is True
        assert policy1.execution_uncertain is True
    finally:
        policy1.close()

    policy2 = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p2")
    try:
        monkeypatch.setattr(
            robot,
            "execute_tool",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("operator rpc failed")),
        )
        with pytest.raises(RuntimeError, match="operator rpc failed"):
            policy2.execute_operator_tool("request_scene_reset", {"reason": "boom"})
        assert policy2.execution_uncertain is True
    finally:
        policy2.close()
        robot.close()


def test_stateless_policy_tools_trajectory_tools_includes_operator_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _DemoToolkit(tmp_path / "robot")

    @tool(name="request_operator_verdict", readonly=True)
    def request_operator_verdict(note: str) -> ToolResult:
        return ToolResult(data={"note": note})

    robot.add_tool(request_operator_verdict, replace=True)
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        names = [t.name for t in policy.trajectory_tools()]
        assert "python" in names
        assert "request_operator_verdict" in names
        assert len(names) == len(set(names))
    finally:
        policy.close()
        robot.close()


def test_uncertain_on_error_resolves_operator_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _OpToolkit(_DemoToolkit):
        def _register_common_tools(self) -> None:
            super()._register_common_tools()
            self.add_tools((self.operator_read, self.operator_write))

        @tool(readonly=True)
        def operator_read(self) -> ToolResult:
            return ToolResult(data={"ok": True})

        @tool(readonly=False)
        def operator_write(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    monkeypatch.setattr(
        "rpent.planner.driver.policy_tools.OPERATOR_TOOLS",
        frozenset({"operator_read", "operator_write"}),
    )
    monkeypatch.setattr(
        "rpent.code_policy.toolkit.OPERATOR_TOOLS",
        frozenset({"operator_read", "operator_write"}),
    )
    robot = _OpToolkit(tmp_path / "robot")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert policy._uncertain_on_error("operator_read") is False
        assert policy._uncertain_on_error("operator_write") is True
        assert policy._uncertain_on_error("nonexistent_tool") is True
    finally:
        policy.close()
        robot.close()
