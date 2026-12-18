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

import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from rpent.code_policy.runtime import (
    TERMINATE_CELL,
    CancelReason,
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
    try:
        code = """
import math, json, re, statistics, collections, itertools, time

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
finally:
    cleaned.append("done")

memo["count"] = len(t.seen)
memo["count"] += 1
print(json.dumps({"mean": mean_v, "cleaned": cleaned, "count": memo["count"]}))
"""
        result = runner.execute(code, timeout_s=5.0)
        assert result.outcome is CellOutcome.COMPLETED
        assert result.exception is None
        assert result.memo == {"count": 3}
        assert '"mean": 2.5' in result.stdout
        assert '"cleaned": ["done"]' in result.stdout
        assert calls == [
            ("move", {"x": 3.0}),
            ("3d-dock__read", {"sensor": "front"}),
        ]
    finally:
        runner.close()


def test_monty_isolates_filesystem_network_and_host_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RPENT_HOST_SECRET", "do-not-leak")
    runner = _make_runner(tmp_path)
    try:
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
    finally:
        runner.close()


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
    try:
        result = runner.execute(code, timeout_s=5.0)
        assert result.outcome is CellOutcome.EXCEPTION
        assert result.exception is not None
        assert result.exception.type == expected_exc
    finally:
        runner.close()


def test_monty_enforces_wall_clock_timeout(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    try:
        result = runner.execute("while True:\n    pass", timeout_s=0.3)
        assert result.outcome is CellOutcome.TIMED_OUT
        assert result.exception is not None
        assert result.exception.type == "TimeoutError"
    finally:
        runner.close()


def test_monty_external_sigkill_cancellation(tmp_path: Path) -> None:
    entered = threading.Event()

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        threading.Event().wait(timeout=5.0)
        return {"ok": True}

    runner = _make_runner(tmp_path, dispatch=dispatch)
    handle = CellCancelHandle()
    try:

        def cancel_soon() -> None:
            if entered.wait(timeout=3.0):
                handle.cancel("operator stop", reason=CancelReason.EXTERNAL)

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
    finally:
        runner.close()


def test_monty_terminate_cell_and_call_limit_are_uncatchable(tmp_path: Path) -> None:
    def dispatch_terminate(name: str, args: dict[str, Any]) -> Any:
        return TERMINATE_CELL

    runner = _make_runner(tmp_path, dispatch=dispatch_terminate)
    try:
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
    finally:
        runner.close()

    def dispatch_limit(name: str, args: dict[str, Any]) -> Any:
        raise CellCallLimitError("call limit reached")

    runner2 = _make_runner(tmp_path, dispatch=dispatch_limit)
    try:
        code = """
memo["before"] = 1
try:
    robo.move(x=1)
except Exception:
    print("unreachable-except")
finally:
    print("unreachable-finally")
"""
        res2 = runner2.execute(code, timeout_s=5.0)
        assert res2.outcome is CellOutcome.CALL_LIMIT
        assert res2.memo is None
        assert res2.stdout == ""
    finally:
        runner2.close()


def test_monty_rejects_cyclic_memo(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    try:
        res = runner.execute("memo['self'] = memo", timeout_s=5.0)
        assert res.outcome is CellOutcome.EXCEPTION
        assert res.exception is not None
        assert res.memo is None
    finally:
        runner.close()


def test_monty_blocks_unregistered_rpent_call_tool(tmp_path: Path) -> None:
    called: list[str] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        called.append(name)
        return {"ok": True}

    runner = _make_runner(tmp_path, tools=["move"], dispatch=dispatch)
    try:
        res = runner.execute(
            "__rpent_call('request_operator_verdict', {})", timeout_s=5.0
        )
        assert res.outcome is CellOutcome.EXCEPTION
        assert res.exception is not None
        assert res.exception.type == "AttributeError"
        assert "Unknown robot tool" in res.exception.message
        assert called == []
    finally:
        runner.close()


def test_cell_runner_rejects_python_before_311(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    runner = _make_runner(tmp_path)
    monkeypatch.setattr(runtime_mod.sys, "version_info", (3, 10, 14))
    with pytest.raises(
        RuntimeError, match="--policy-mode code requires Python 3.11 or newer"
    ):
        runner._ensure_pool()
