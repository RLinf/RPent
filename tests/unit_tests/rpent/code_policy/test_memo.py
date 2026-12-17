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
import os
import sys
import threading
from pathlib import Path

import pytest

from rpent.code_policy import runtime as code_runtime
from rpent.code_policy.runtime import CellRunner
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.code_policy.worker import MAX_MEMO_BYTES
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


@pytest.fixture(autouse=True)
def _unsandboxed_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow real CellRunner worker subprocesses on macOS without Linux nono."""

    def _local_worker_command(scratch: Path) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        env["TMPDIR"] = str(scratch)
        repo_root = Path(code_runtime.__file__).parents[2].resolve()
        env["PYTHONPATH"] = str(repo_root)
        launcher = (
            "import sys; "
            "from rpent.code_policy import worker; "
            "worker._restrict_worker = lambda pid: None; "
            "sys.argv = ['worker.py', sys.argv[1], sys.argv[2]]; "
            "worker.main()"
        )
        return [
            sys.executable,
            "-c",
            launcher,
            str(os.getpid()),
            str(repo_root),
        ], env

    monkeypatch.setattr(code_runtime, "worker_command", _local_worker_command)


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


def test_memo_persists_across_cells_with_mutation_reassignment_and_numpy(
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
                    "import numpy as np\n"
                    "assert memo == {'a': 1}\n"
                    "memo = {'a': 2, 'scalar': np.int64(7), 'arr': np.array([1, 2])}\n"
                )
            },
        )
        assert second.data["exception"] is None
        expected = {"a": 2, "scalar": 7, "arr": [1, 2]}
        assert second.data["memo"] == expected
        assert provider.memo == expected

        third = provider.execute_tool(
            "python",
            {"code": "print(memo['a'], memo['scalar'], memo['arr'])"},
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
            {"code": "import time\nmemo['kept'] = 999\ntime.sleep(5)\n"},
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

        provider.cancel_active_and_wait(timeout_s=5.0)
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
    assert runner_res["exception"] is None
    assert runner_res["memo"] == {"prev": 1, "x": 10}
