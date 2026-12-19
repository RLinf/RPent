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

"""Unit tests for the ``pydantic-monty`` sandboxed ``CellRunner``."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.runtime import (
    MAX_OUTPUT_BYTES,
    TERMINATE_CELL,
    CellCallLimitError,
    CellCancelHandle,
    CellOutcome,
    CellRunner,
)

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)


def _make_runner(
    tmp_path: Path,
    *,
    tools: list[str] | None = None,
    dispatch: Any = None,
) -> CellRunner:
    return CellRunner(
        tools=tools or ["move", "finish", "3d-dock__read"],
        dispatch=dispatch or (lambda name, args: {"tool": name, "args": args}),
        workspace=tmp_path,
    )


def test_monty_supports_stdlib_classes_sets_finally_and_hyphenated_tools(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, args))
        return {"ok": True, "name": name}

    runner = _make_runner(tmp_path, dispatch=dispatch)
    code = """
import math, json, re, statistics, collections, itertools, time, random, functools, datetime, copy, bisect, pathlib

class Tracker:
    def __init__(self):
        self.seen = set()
    def record(self, item):
        self.seen.add(item)

t = Tracker()
t.record("a")
t.record("b")
cleaned = []
try:
    vals = [1, 2, 3, 4]
    mean_v = statistics.mean(vals)
    r1 = robo.move(x=math.sqrt(9))
    r2 = getattr(robo, "3d-dock__read")(sensor="front")
    std_ok = (
        re.search(r"\\d+", "v2").group(0) == "2"
        and collections.Counter(["a", "a", "b"])["a"] == 2
        and list(itertools.chain([1], [2])) == [1, 2]
        and isinstance(time.monotonic(), float)
        and 1 <= random.randint(1, 3) <= 3
        and functools.reduce(lambda a, b: a + b, [1, 2, 3]) == 6
        and datetime.date(2026, 1, 1).year == 2026
        and copy.deepcopy({"k": [1]}) == {"k": [1]}
        and bisect.bisect_left([1, 2, 3], 2) == 1
        and pathlib.Path("a/b").name == "b"
    )
finally:
    cleaned.append("done")

memo["count"] = len(t.seen)
memo["count"] += 1
print(json.dumps({"mean": mean_v, "cleaned": cleaned, "count": memo["count"], "std_ok": std_ok}))
"""
    result = runner.execute(code, timeout_s=5.0)
    assert result.outcome is CellOutcome.COMPLETED
    assert result.exception is None
    assert result.memo == {"count": 3}
    assert '"mean": 2.5' in result.stdout
    assert '"cleaned": ["done"]' in result.stdout
    assert '"std_ok": true' in result.stdout
    assert calls == [
        ("move", {"x": 3.0}),
        ("3d-dock__read", {"sensor": "front"}),
    ]


def test_monty_isolates_filesystem_network_and_host_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RPENT_HOST_SECRET", "do-not-leak")
    runner = _make_runner(tmp_path)
    fs_res = runner.execute("open('/etc/passwd')", timeout_s=5.0)
    assert fs_res.outcome is CellOutcome.EXCEPTION
    assert fs_res.exception is not None
    assert fs_res.exception.type in ("PermissionError", "RuntimeError")

    for mod in ("socket", "urllib.request"):
        net_res = runner.execute(f"import {mod}", timeout_s=5.0)
        assert net_res.outcome is CellOutcome.EXCEPTION
        assert net_res.exception is not None
        assert net_res.exception.type == "ModuleNotFoundError"

    env_res = runner.execute(
        "import os; print(os.environ.get('RPENT_HOST_SECRET'))",
        timeout_s=5.0,
    )
    assert env_res.outcome is CellOutcome.EXCEPTION
    assert env_res.exception is not None
    assert env_res.exception.type == "PermissionError"


@pytest.mark.parametrize(
    ("code", "expected_exc"),
    [
        ("x = [0] * 10**8", "MemoryError"),
        ("x = 9**9**9", "MemoryError"),
        ("def f():\n    return f()\nf()", "RecursionError"),
    ],
)
def test_monty_enforces_memory_and_recursion_limits(
    tmp_path: Path, code: str, expected_exc: str
) -> None:
    runner = _make_runner(tmp_path)
    result = runner.execute(code, timeout_s=5.0)
    assert result.outcome is CellOutcome.EXCEPTION
    assert result.exception is not None
    assert result.exception.type == expected_exc


def test_monty_enforces_wall_clock_timeout(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    result = runner.execute("while True:\n    pass", timeout_s=0.3)
    assert result.outcome is CellOutcome.TIMED_OUT
    assert result.exception is not None
    assert result.exception.type == "TimeoutError"


def test_monty_external_sigkill_cancellation(tmp_path: Path) -> None:
    entered = threading.Event()

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        threading.Event().wait(timeout=5.0)
        return {"ok": True}

    runner = _make_runner(tmp_path, dispatch=dispatch)
    handle = CellCancelHandle()

    def cancel_soon() -> None:
        if entered.wait(timeout=3.0):
            handle.cancel("operator stop")

    t = threading.Thread(target=cancel_soon, daemon=True)
    t.start()
    result = runner.execute(
        "robo.move(x=1)\nprint('after')",
        timeout_s=5.0,
        cancel_handle=handle,
    )
    t.join(timeout=2.0)
    assert result.outcome is CellOutcome.CANCELLED
    assert "after" not in result.stdout


def test_monty_terminate_cell_and_call_limit_are_uncatchable(tmp_path: Path) -> None:
    def dispatch_terminate(name: str, args: dict[str, Any]) -> Any:
        return TERMINATE_CELL

    runner = _make_runner(tmp_path, dispatch=dispatch_terminate)
    code = """
memo["before"] = 1
try:
    robo.finish(status="success")
    print("unreachable-after")
except Exception:
    print("unreachable-except")
finally:
    print("unreachable-finally")
"""
    res = runner.execute(code, timeout_s=5.0)
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo == {"before": 1}
    assert "unreachable-after" not in res.stdout
    assert "unreachable-except" not in res.stdout
    assert "unreachable-finally" not in res.stdout

    def dispatch_limit(name: str, args: dict[str, Any]) -> Any:
        raise CellCallLimitError("call limit reached")

    runner2 = _make_runner(tmp_path, dispatch=dispatch_limit)
    code2 = """
memo["before"] = 1
try:
    robo.move(x=1)
except Exception:
    print("unreachable-except")
finally:
    print("unreachable-finally")
"""
    res2 = runner2.execute(code2, timeout_s=5.0)
    assert res2.outcome is CellOutcome.CALL_LIMIT
    assert res2.memo is None
    assert res2.stdout == ""


def test_monty_terminate_cell_skips_base_exception_and_finally(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, dispatch=lambda name, args: TERMINATE_CELL)
    code = """
memo["before"] = 1
try:
    robo.finish(status="success")
    print("unreachable-after")
except BaseException:
    print("unreachable-base-except")
finally:
    print("unreachable-finally")
"""
    res = runner.execute(code, timeout_s=5.0)
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo == {"before": 1}
    assert "unreachable-after" not in res.stdout
    assert "unreachable-base-except" not in res.stdout
    assert "unreachable-finally" not in res.stdout


@pytest.mark.parametrize("mode", ["terminate", "call_limit"])
def test_monty_suspended_exit_leaves_no_lingering_worker(
    tmp_path: Path, mode: str
) -> None:
    class _RecordingCancelHandle(CellCancelHandle):
        def __init__(self) -> None:
            super().__init__()
            self.pids: list[int] = []

        def attach_pid(self, pid: int | None) -> None:
            if isinstance(pid, int) and pid > 0:
                self.pids.append(pid)
            super().attach_pid(pid)

    def dispatch(name: str, args: dict[str, Any]) -> Any:
        if mode == "terminate":
            return TERMINATE_CELL
        raise CellCallLimitError("call limit reached")

    runner = _make_runner(tmp_path, dispatch=dispatch)
    handle = _RecordingCancelHandle()
    res = runner.execute(
        "robo.finish(status='success')", timeout_s=5.0, cancel_handle=handle
    )
    expected = CellOutcome.TERMINATED if mode == "terminate" else CellOutcome.CALL_LIMIT
    assert res.outcome is expected
    assert handle.pids

    deadline = time.monotonic() + 2.0
    for pid in handle.pids:
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            if time.monotonic() >= deadline:
                pytest.fail(f"Worker process {pid} still alive after {mode} exit")
            time.sleep(0.02)


@pytest.mark.parametrize(
    "expr",
    [
        "__rpent_call()",
        "__rpent_call('move')",
        "__rpent_call('move', 'not-a-dict')",
        "__rpent_call(123, {})",
        "__rpent_call('move', {}, extra=1)",
    ],
)
def test_monty_rpent_call_validates_arity_types_and_kwargs(
    tmp_path: Path, expr: str
) -> None:
    called: list[str] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        called.append(name)
        return {"ok": True}

    runner = _make_runner(tmp_path, tools=["move"], dispatch=dispatch)
    res = runner.execute(expr, timeout_s=5.0)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "TypeError"
    assert called == []


def test_monty_direct_two_arg_terminate_rolls_back_memo(tmp_path: Path) -> None:
    runner = _make_runner(
        tmp_path,
        tools=["finish"],
        dispatch=lambda name, args: TERMINATE_CELL,
    )
    res = runner.execute(
        "memo['before'] = 1\n__rpent_call('finish', {})", timeout_s=5.0
    )
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo is None
    assert res.memo_error is not None
    assert "memo snapshot unavailable" in res.memo_error


def test_monty_rejects_cyclic_memo(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    res = runner.execute("memo['self'] = memo", timeout_s=5.0)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.memo is None


def test_monty_blocks_unregistered_rpent_call_tool(tmp_path: Path) -> None:
    called: list[str] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        called.append(name)
        return {"ok": True}

    runner = _make_runner(tmp_path, tools=["move"], dispatch=dispatch)
    res = runner.execute("__rpent_call('request_operator_verdict', {})", timeout_s=5.0)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "AttributeError"
    assert "Unknown robot tool" in res.exception.message
    assert called == []


def test_cell_runner_rejects_python_before_311(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    runner = _make_runner(tmp_path)
    monkeypatch.setattr(runtime_mod.sys, "version_info", (3, 10, 14))
    with pytest.raises(
        RuntimeError, match="--policy-mode code requires Python 3.11 or newer"
    ):
        runner.execute("1", timeout_s=5.0)


def test_monty_separates_and_truncates_stdout_and_stderr_per_stream(
    tmp_path: Path,
) -> None:
    runner = _make_runner(tmp_path)
    res = runner.execute(
        'import sys\nprint("out")\nprint("err", file=sys.stderr)',
        timeout_s=5.0,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.stdout == "out\n"
    assert res.stderr == "err\n"

    pad = MAX_OUTPUT_BYTES + 128
    trunc_res = runner.execute(
        f'import sys\nprint("a" * {pad})\nprint("b" * {pad}, file=sys.stderr)',
        timeout_s=5.0,
    )
    assert trunc_res.outcome is CellOutcome.COMPLETED
    assert trunc_res.stdout.endswith("\n[output truncated]")
    assert trunc_res.stderr.endswith("\n[output truncated]")
    stdout_body = trunc_res.stdout.removesuffix("\n[output truncated]")
    stderr_body = trunc_res.stderr.removesuffix("\n[output truncated]")
    assert len(stdout_body.encode("utf-8")) == MAX_OUTPUT_BYTES
    assert len(stderr_body.encode("utf-8")) == MAX_OUTPUT_BYTES
    assert set(stdout_body) == {"a"}
    assert set(stderr_body) == {"b"}


def test_monty_preserves_user_timeout_error_and_sleep_limit_as_exception(
    tmp_path: Path,
) -> None:
    runner = _make_runner(tmp_path)

    user_err = runner.execute(
        'raise TimeoutError("gripper wait timed out")',
        timeout_s=2.0,
    )
    assert user_err.outcome is CellOutcome.EXCEPTION
    assert user_err.timed_out is False
    assert user_err.exception is not None
    assert user_err.exception.type == "TimeoutError"
    assert user_err.exception.message == "gripper wait timed out"
    assert "gripper wait timed out" in user_err.exception.traceback

    sleep_err = runner.execute(
        "import time\ntime.sleep(2.0)",
        timeout_s=1.0,
    )
    assert sleep_err.outcome is CellOutcome.EXCEPTION
    assert sleep_err.timed_out is False
    assert sleep_err.exception is not None
    assert sleep_err.exception.type == "TimeoutError"
    assert "sleep limit exceeded" in sleep_err.exception.message
    assert "sleep limit exceeded" in sleep_err.exception.traceback


def test_sandbox_constraints_escape_truncation_marker() -> None:
    from rpent.prompt.code_policy import SANDBOX_CONSTRAINTS

    assert "`\\n[output truncated]`" in SANDBOX_CONSTRAINTS
