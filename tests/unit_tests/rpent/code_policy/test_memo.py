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

"""Unit tests for transactional cross-cell ``memo`` persistence in code policy."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

from rpent.code_policy.runtime import (
    MAX_MEMO_BYTES,
    CellCancelHandle,
    CellOutcome,
    CellRunner,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)


def _make_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    timeout_s: float = 5.0,
    extra_tools: tuple = (),
) -> tuple[CodePolicyTools, Toolkit]:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path / "state"),
        memory=None,
        action_model_available=False,
    )

    @tool(readonly=True)
    def ping() -> ToolResult:
        return ToolResult(data={"ok": True})

    robot.add_tool(ping)
    if extra_tools:
        robot.add_tools(extra_tools)
    provider = CodePolicyTools(robot, output_dir=tmp_path, timeout_s=timeout_s)
    return provider, robot


def test_memo_persists_across_cells_with_mutation_reassignment_and_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, robot = _make_provider(tmp_path, monkeypatch)
    try:
        assert provider.memo == {}

        first = provider.execute_tool("python", {"code": "memo['a'] = 1"})
        assert first.data["exception"] is None
        assert first.data["memo"] == {"a": 1}
        assert provider.memo == {"a": 1}

        second = provider.execute_tool(
            "python",
            {
                "code": (
                    "import math\n"
                    "assert memo == {'a': 1}\n"
                    "memo = {'a': 2, 'root': int(math.sqrt(49)), 'arr': [1, 2]}\n"
                )
            },
        )
        assert second.data["exception"] is None
        expected = {"a": 2, "root": 7, "arr": [1, 2]}
        assert second.data["memo"] == expected
        assert provider.memo == expected

        third = provider.execute_tool(
            "python",
            {"code": "print(memo['a'], memo['root'], memo['arr'])"},
        )
        assert third.data["exception"] is None
        assert third.data["stdout"] == "2 7 [1, 2]\n"
        assert third.data["memo"] == expected
    finally:
        provider.close()
        robot.close()


@pytest.mark.parametrize(
    ("bad_code", "expected_exception"),
    [
        ("memo['a'] = 99\n1 / 0\n", "ZeroDivisionError"),
        ("memo = [1, 2]\n", "TypeError"),
        ("memo[1] = 'x'\n", "TypeError"),
        ("memo['fn'] = lambda: 1\n", "TypeError"),
        ("memo['bad'] = float('nan')\n", "ValueError"),
        (f"memo['big'] = 'x' * {MAX_MEMO_BYTES}\n", "ValueError"),
    ],
)
def test_memo_rolls_back_on_exception_and_invalid_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_code: str,
    expected_exception: str,
) -> None:
    provider, robot = _make_provider(tmp_path, monkeypatch)
    try:
        seed = provider.execute_tool(
            "python", {"code": "memo['a'] = 1\nmemo['nested'] = {'k': 2}"}
        )
        assert seed.data["exception"] is None
        baseline = {"a": 1, "nested": {"k": 2}}
        assert provider.memo == baseline

        failed = provider.execute_tool("python", {"code": bad_code})
        assert failed.data["exception"] is not None
        assert failed.data["exception"]["type"] == expected_exception
        assert failed.data["memo"] == baseline
        assert provider.memo == baseline

        cell_2 = json.loads(
            (tmp_path / "code_policy" / "cell_000002.json").read_text(encoding="utf-8")
        )
        assert cell_2["memo"] == baseline

        follow = provider.execute_tool("python", {"code": "print(memo)"})
        assert follow.data["exception"] is None
        assert follow.data["stdout"] == f"{baseline!r}\n"
    finally:
        provider.close()
        robot.close()


def test_memo_rolls_back_on_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    @tool(readonly=True)
    def slow() -> ToolResult:
        entered.set()
        release.wait(timeout=5.0)
        return ToolResult(data={"ok": True})

    provider, robot = _make_provider(
        tmp_path, monkeypatch, timeout_s=0.15, extra_tools=(slow,)
    )
    try:
        provider.execute_tool("python", {"code": "memo['kept'] = 123"})
        assert provider.memo == {"kept": 123}

        timed_out = provider.execute_tool(
            "python",
            {"code": "memo['kept'] = 999\nwhile True:\n    pass\n"},
        )
        assert timed_out.data["timed_out"] is True
        assert timed_out.data["interrupted"] is True
        assert timed_out.data["memo"] == {"kept": 123}
        assert provider.memo == {"kept": 123}

        provider._timeout_s = 5.0
        result_holder: dict = {}

        def _run_cancel() -> None:
            result_holder["res"] = provider.execute_tool(
                "python",
                {"code": "memo['kept'] = 777\nrobo.slow()\n"},
            )

        worker_thread = threading.Thread(target=_run_cancel)
        worker_thread.start()
        assert entered.wait(timeout=5.0)

        cancel_timer = threading.Timer(0.1, release.set)
        cancel_timer.daemon = True
        cancel_timer.start()
        try:
            assert provider.cancel_active_and_wait(timeout_s=5.0) is True
        finally:
            cancel_timer.cancel()
            release.set()
        worker_thread.join(timeout=5.0)

        assert result_holder["res"].data["interrupted"] is True
        assert result_holder["res"].data["memo"] == {"kept": 123}
        assert provider.memo == {"kept": 123}

        assert provider.resume_calls(timeout_s=2.0) is True
        resumed = provider.execute_tool("python", {"code": "print(memo['kept'])"})
        assert resumed.data["exception"] is None
        assert resumed.data["stdout"] == "123\n"
    finally:
        release.set()
        provider.close()
        robot.close()


def test_memo_commits_when_finish_is_called_in_same_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, robot = _make_provider(tmp_path, monkeypatch)
    try:
        provider.execute_tool("python", {"code": "memo['step'] = 1"})
        finished = provider.execute_tool(
            "python",
            {
                "code": (
                    "memo['step'] = 2\n"
                    "memo['done'] = True\n"
                    "robo.finish(status='success', summary='done')\n"
                )
            },
        )
        assert finished.data == {
            "_finish": True,
            "status": "success",
            "summary": "done",
        }
        assert provider.memo == {"step": 2, "done": True}

        cell_2 = json.loads(
            (tmp_path / "code_policy" / "cell_000002.json").read_text(encoding="utf-8")
        )
        assert cell_2["finished"] is True
        assert cell_2["memo"] == {"step": 2, "done": True}
    finally:
        provider.close()
        robot.close()


def test_code_policy_tools_memo_returns_defensive_copy_and_runner_returns_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, robot = _make_provider(tmp_path, monkeypatch)
    try:
        provider.execute_tool(
            "python",
            {"code": "memo['items'] = [1, {'nested': 2}]"},
        )
        snapshot = provider.memo
        snapshot["injected"] = "bad"
        snapshot["items"].append(999)
        snapshot["items"][1]["nested"] = 999

        assert provider.memo == {"items": [1, {"nested": 2}]}
        cell_1 = json.loads(
            (tmp_path / "code_policy" / "cell_000001.json").read_text(encoding="utf-8")
        )
        assert cell_1["memo"] == {"items": [1, {"nested": 2}]}
    finally:
        provider.close()
        robot.close()

    runner = CellRunner(tools=[], dispatch=lambda *_: {}, workspace=tmp_path / "runner")
    runner_res = runner.execute("memo['x'] = 10", memo={"prev": 1}, timeout_s=5.0)
    assert runner_res.outcome is CellOutcome.COMPLETED
    assert runner_res.exception is None
    assert runner_res.memo == {"prev": 1, "x": 10}


def test_internal_timeout_auto_resumes_parameterless_toolkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    entered = threading.Event()
    release = threading.Event()

    class _ParameterlessBlockingToolkit(Toolkit):
        _capture_observations = False

        def __init__(self) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(tmp_path / "state"),
                memory=None,
                action_model_available=False,
            )
            self.add_tool(self.block)
            self.add_tool(self.ping)

        @tool(readonly=True)
        def block(self) -> ToolResult:
            entered.set()
            release.wait(5.0)
            self.raise_if_cancelled()
            return ToolResult(data={"ok": True})

        @tool(readonly=True)
        def ping(self) -> ToolResult:
            return ToolResult(data={"pong": True})

    robot = _ParameterlessBlockingToolkit()
    provider = CodePolicyTools(robot, output_dir=tmp_path, timeout_s=0.25)
    try:
        timer = threading.Timer(0.4, release.set)
        timer.daemon = True
        timer.start()
        try:
            timed_out = provider.execute_tool("python", {"code": "robo.block()"})
        finally:
            timer.cancel()
            release.set()
        assert entered.is_set()
        assert timed_out.data["outcome"] == CellOutcome.TIMED_OUT.value
        assert timed_out.data["timed_out"] is True
        assert timed_out.data["interrupted"] is True

        next_cell = provider.execute_tool(
            "python", {"code": "print(robo.ping()['pong'])"}
        )
        assert next_cell.data["outcome"] == CellOutcome.COMPLETED.value
        assert next_cell.data["stdout"] == "True\n"
    finally:
        provider.close()
        robot.close()


def test_terminate_frame_cannot_be_caught_and_invalid_memo_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, robot = _make_provider(tmp_path, monkeypatch)
    try:
        provider.execute_tool("python", {"code": "memo['kept'] = 1"})
        res = provider.execute_tool(
            "python",
            {
                "code": (
                    "memo['bad'] = lambda: 1\n"
                    "try:\n"
                    "    robo.finish(status='success', summary='done')\n"
                    "except Exception:\n"
                    "    memo['swallowed'] = True\n"
                )
            },
        )
        assert res.data == {"_finish": True, "status": "success", "summary": "done"}
        assert provider.memo == {"kept": 1}

        cell_2 = json.loads(
            (tmp_path / "code_policy" / "cell_000002.json").read_text(encoding="utf-8")
        )
        assert cell_2["outcome"] == CellOutcome.TERMINATED.value
        assert cell_2["finished"] is True
        assert cell_2["memo"] == {"kept": 1}
        assert "memo_error" in cell_2
    finally:
        provider.close()
        robot.close()


def test_cell_runner_outcome_classification(tmp_path: Path) -> None:
    runner = CellRunner(
        tools=["ping"], dispatch=lambda *_: {"ok": True}, workspace=tmp_path
    )

    # Cancelled externally
    handle = CellCancelHandle()
    handle.cancel("stopped by caller")
    cancelled = runner.execute("print(1)", timeout_s=5.0, cancel_handle=handle)
    assert cancelled.outcome is CellOutcome.CANCELLED
    assert cancelled.interrupted is True
    assert cancelled.timed_out is False

    # Isolated host access -> EXCEPTION
    policy_err = runner.execute("open('/etc/passwd')", timeout_s=5.0)
    assert policy_err.outcome is CellOutcome.EXCEPTION
    assert policy_err.interrupted is False
    assert policy_err.timed_out is False
    assert policy_err.exception is not None
    assert policy_err.exception.type in ("PermissionError", "RuntimeError")


def test_cancel_active_and_wait_bounds_hanging_toolkit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    release = threading.Event()

    class _HangingToolkit(Toolkit):
        _capture_observations = False

        def __init__(self) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(tmp_path / "state"),
                memory=None,
                action_model_available=False,
            )

        def cancel_active_and_wait(self) -> None:
            release.wait(5.0)

    robot = _HangingToolkit()
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        drained = provider.cancel_active_and_wait(timeout_s=0.1)
        assert drained is False
        assert provider.drain_incomplete is True
    finally:
        release.set()
        provider.close(timeout_s=0.2)
        robot.close()


def test_shadowed_builtins_do_not_break_memo_snapshot_or_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shadow = (
        'str = "mug"\n'
        "dict = {}\n"
        "type = 1\n"
        "isinstance = None\n"
        "json = 123\n"
        "TypeError = 999\n"
    )

    provider, robot = _make_provider(tmp_path / "normal", monkeypatch)
    try:
        # Normal completion with shadowed builtins and valid memo.
        ok = provider.execute_tool(
            "python",
            {
                "code": (
                    shadow
                    + "memo['target'] = str\n"
                    + "try:\n"
                    + "    _snapshot_memo\n"
                    + "    memo['has_helper'] = True\n"
                    + "except NameError:\n"
                    + "    memo['has_helper'] = False\n"
                )
            },
        )
        assert ok.data["outcome"] == CellOutcome.COMPLETED.value
        assert ok.data["exception"] is None
        assert ok.data["memo"] == {"target": "mug", "has_helper": False}
        assert provider.memo == {"target": "mug", "has_helper": False}

        # Normal completion with invalid memo under shadowing still fails closed.
        bad = provider.execute_tool(
            "python",
            {"code": shadow + "memo['fn'] = lambda: 1\n"},
        )
        assert bad.data["outcome"] == CellOutcome.EXCEPTION.value
        assert bad.data["exception"] is not None
        assert bad.data["exception"]["type"] == "TypeError"
        assert bad.data["memo"] == {"target": "mug", "has_helper": False}
        assert provider.memo == {"target": "mug", "has_helper": False}
    finally:
        provider.close()
        robot.close()

    # robo.finish(...) with shadowed builtins and valid memo.
    finish_ok_provider, finish_ok_robot = _make_provider(
        tmp_path / "finish_ok", monkeypatch
    )
    try:
        finished = finish_ok_provider.execute_tool(
            "python",
            {
                "code": (
                    shadow
                    + "memo['done'] = str\n"
                    + "robo.finish(status='success', summary='ok')\n"
                )
            },
        )
        assert finished.data == {
            "_finish": True,
            "status": "success",
            "summary": "ok",
        }
        assert finish_ok_provider.memo == {"done": "mug"}
    finally:
        finish_ok_provider.close()
        finish_ok_robot.close()

    # robo.finish(...) with shadowed builtins and invalid memo keeps baseline and records memo_error.
    finish_bad_provider, finish_bad_robot = _make_provider(
        tmp_path / "finish_bad", monkeypatch
    )
    try:
        finish_bad_provider.execute_tool("python", {"code": "memo['kept'] = 1"})
        finished_bad = finish_bad_provider.execute_tool(
            "python",
            {
                "code": (
                    shadow
                    + "memo['fn'] = lambda: 1\n"
                    + "robo.finish(status='success', summary='ok')\n"
                )
            },
        )
        assert finished_bad.data == {
            "_finish": True,
            "status": "success",
            "summary": "ok",
        }
        assert finish_bad_provider.memo == {"kept": 1}
        cell_2 = json.loads(
            (tmp_path / "finish_bad" / "code_policy" / "cell_000002.json").read_text(
                encoding="utf-8"
            )
        )
        assert cell_2["memo"] == {"kept": 1}
        assert cell_2["memo_error"].startswith("TypeError:")
    finally:
        finish_bad_provider.close()
        finish_bad_robot.close()
