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
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.code_policy.runtime import (
    MAX_OUTPUT_BYTES,
    TERMINATE_CELL,
    CellCallLimitError,
    CellOutcome,
    CellRunner,
)


class _CancelToken:
    """Minimal callback helper matching ``CellRunner.execute`` cancel hooks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._callbacks: list[Callable[[], None]] = []

    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def register(self, cb: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(cb)
            already = self._cancelled
        if already:
            cb()

        def unregister() -> None:
            with self._lock:
                if cb in self._callbacks:
                    self._callbacks.remove(cb)

        return unregister

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            callbacks = list(self._callbacks)
        for cb in callbacks:
            cb()


def _make_runner(
    tmp_path: Path,
    *,
    tools: list[str] | None = None,
) -> CellRunner:
    return CellRunner(
        tools=tools or ["move", "finish", "3d-dock__read"],
        workspace=tmp_path,
    )


def _default_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"tool": name, "args": args}


def test_monty_supports_stdlib_classes_sets_finally_and_hyphenated_tools(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, args))
        return {"ok": True, "name": name}

    runner = _make_runner(tmp_path)
    code = """
import math, json, re, collections, itertools, time, random, functools, datetime, copy, bisect, pathlib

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
    mean_v = sum(vals) / len(vals)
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
    result = runner.execute(code, dispatch=dispatch, timeout_s=5.0, max_calls=10)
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
    fs_res = runner.execute(
        "open('/etc/passwd')",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert fs_res.outcome is CellOutcome.EXCEPTION
    assert fs_res.exception is not None
    assert fs_res.exception.type in ("PermissionError", "RuntimeError")

    for mod in ("socket", "urllib.request"):
        net_res = runner.execute(
            f"import {mod}",
            dispatch=_default_dispatch,
            timeout_s=5.0,
            max_calls=10,
        )
        assert net_res.outcome is CellOutcome.EXCEPTION
        assert net_res.exception is not None
        assert net_res.exception.type == "ModuleNotFoundError"

    env_res = runner.execute(
        "import os; print(os.environ.get('RPENT_HOST_SECRET'))",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert env_res.outcome is CellOutcome.EXCEPTION
    assert env_res.exception is not None
    assert env_res.exception.type == "PermissionError"

    priv_res = runner.execute(
        "getattr(robo, '_tools')",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert priv_res.outcome is CellOutcome.EXCEPTION
    assert priv_res.exception is not None
    assert priv_res.exception.type == "AttributeError"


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
    result = runner.execute(
        code, dispatch=_default_dispatch, timeout_s=5.0, max_calls=10
    )
    assert result.outcome is CellOutcome.EXCEPTION
    assert result.exception is not None
    assert result.exception.type == expected_exc


def test_monty_enforces_uncatchable_native_timeout(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    code = """
try:
    while True:
        pass
except BaseException:
    print("caught-timeout")
"""
    result = runner.execute(
        code, dispatch=_default_dispatch, timeout_s=0.3, max_calls=10
    )
    assert result.outcome is CellOutcome.TIMED_OUT
    assert result.timed_out is True
    assert result.exception is not None
    assert result.exception.type == "TimeoutError"
    assert "caught-timeout" not in result.stdout


def test_monty_external_sigkill_cancellation_during_dispatch(tmp_path: Path) -> None:
    entered = threading.Event()
    token = _CancelToken()

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        threading.Event().wait(timeout=5.0)
        return {"ok": True}

    def cancel_soon() -> None:
        if entered.wait(timeout=3.0):
            token.cancel()

    runner = _make_runner(tmp_path)
    t = threading.Thread(target=cancel_soon, daemon=True)
    t.start()
    result = runner.execute(
        "robo.move(x=1)\nprint('after')",
        dispatch=dispatch,
        timeout_s=5.0,
        max_calls=10,
        register_cancel=token.register,
        is_cancelled=token.is_cancelled,
    )
    t.join(timeout=2.0)
    assert result.outcome is CellOutcome.CANCELLED
    assert "after" not in result.stdout


def test_monty_external_sigkill_cancellation_during_pure_python_loop(
    tmp_path: Path,
) -> None:
    attached = threading.Event()
    token = _CancelToken()

    def register(cb: Callable[[], None]) -> Callable[[], None]:
        unreg = token.register(cb)
        attached.set()
        return unreg

    def cancel_soon() -> None:
        if attached.wait(timeout=3.0):
            time.sleep(0.1)
            token.cancel()

    runner = _make_runner(tmp_path)
    t = threading.Thread(target=cancel_soon, daemon=True)
    t.start()
    started = time.monotonic()
    result = runner.execute(
        "while True:\n    pass",
        dispatch=_default_dispatch,
        timeout_s=10.0,
        max_calls=10,
        register_cancel=register,
        is_cancelled=token.is_cancelled,
    )
    elapsed = time.monotonic() - started
    t.join(timeout=2.0)
    assert result.outcome is CellOutcome.CANCELLED
    assert elapsed < 8.0


def test_monty_pre_cancelled_leaves_no_orphan_file_or_cell_bump(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    res = runner.execute(
        "robo.move(x=1)",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
        is_cancelled=lambda: True,
    )
    assert res.outcome is CellOutcome.CANCELLED
    assert res.source_file == ""
    assert res.cell_id == 0
    assert runner.cell == 0
    assert list(tmp_path.glob("cell_*.py")) == []

    first = runner.execute(
        "memo['ok'] = True", dispatch=_default_dispatch, timeout_s=5.0, max_calls=10
    )
    assert first.cell_id == 1
    assert runner.cell == 1

    res2 = runner.execute(
        "robo.move(x=2)",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
        is_cancelled=lambda: True,
    )
    assert res2.outcome is CellOutcome.CANCELLED
    assert res2.source_file == ""
    assert res2.cell_id == 0
    assert runner.cell == 1
    assert [p.name for p in sorted(tmp_path.glob("cell_*.py"))] == ["cell_000001.py"]


def test_monty_cancel_before_attach_skips_execution(tmp_path: Path) -> None:
    calls: list[str] = []
    flag = {"cancelled": False}

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        return {"ok": True}

    def register(cb: Callable[[], None]) -> Callable[[], None]:
        # Simulate external cancel racing right after pre-check and before attach.
        flag["cancelled"] = True
        return lambda: None

    runner = _make_runner(tmp_path)
    res = runner.execute(
        "robo.move(x=1)\nprint('ran')",
        dispatch=dispatch,
        timeout_s=5.0,
        max_calls=10,
        register_cancel=register,
        is_cancelled=lambda: flag["cancelled"],
    )
    assert res.outcome is CellOutcome.CANCELLED
    assert calls == []
    assert res.stdout == ""


def test_monty_terminate_cell_and_call_limit_are_uncatchable(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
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
    res = runner.execute(
        code,
        dispatch=lambda name, args: TERMINATE_CELL,
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo == {"before": 1}
    assert res.stdout == ""

    def dispatch_limit(name: str, args: dict[str, Any]) -> Any:
        raise CellCallLimitError("call limit reached")

    code2 = """
memo["before"] = 1
try:
    robo.move(x=1)
except BaseException:
    print("unreachable-except")
finally:
    print("unreachable-finally")
"""
    res2 = runner.execute(code2, dispatch=dispatch_limit, timeout_s=5.0, max_calls=10)
    assert res2.outcome is CellOutcome.CALL_LIMIT
    assert res2.memo is None
    assert res2.stdout == ""


def test_monty_terminate_cell_takes_precedence_over_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    clock = [0.0]
    monkeypatch.setattr(
        runtime_mod, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )

    def late_finish(name: str, args: dict[str, Any]) -> Any:
        clock[0] = 10.0
        return TERMINATE_CELL

    runner = _make_runner(tmp_path)
    res = runner.execute(
        "memo['done'] = True\nrobo.finish(status='success')",
        dispatch=late_finish,
        timeout_s=5.0,
        max_calls=5,
    )
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo == {"done": True}


def test_monty_cross_robo_deadline_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    clock = [0.0]
    monkeypatch.setattr(
        runtime_mod, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    calls: list[str] = []

    def late_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        clock[0] = 10.0
        return {"ok": True}

    runner = _make_runner(tmp_path)
    res = runner.execute(
        "memo['a'] = 1\nrobo.move(step=1)\nrobo.move(step=2)",
        dispatch=late_dispatch,
        timeout_s=5.0,
        max_calls=5,
    )
    assert res.outcome is CellOutcome.TIMED_OUT
    assert res.memo is None
    assert calls == ["move"]


def test_monty_post_complete_deadline_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    clock = [0.0]
    monkeypatch.setattr(
        runtime_mod, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    orig_write = runtime_mod._BoundedOutput.write

    def advancing_write(self: Any, text: str) -> int:
        if "done" in text:
            clock[0] = 10.0
        return orig_write(self, text)

    monkeypatch.setattr(runtime_mod._BoundedOutput, "write", advancing_write)
    calls: list[str] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        return {"ok": True}

    runner = _make_runner(tmp_path)
    res = runner.execute(
        'memo["a"] = 1\nrobo.move(step=1)\nprint("done")',
        dispatch=dispatch,
        timeout_s=5.0,
        max_calls=5,
    )
    assert res.outcome is CellOutcome.TIMED_OUT
    assert res.memo is None
    assert calls == ["move"]


def test_monty_max_calls_boundary_cutoff(tmp_path: Path) -> None:
    calls: list[int] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(args["i"])
        return {"ok": True}

    runner = _make_runner(tmp_path)
    res = runner.execute(
        "memo['x'] = 1\nfor i in range(5):\n    robo.move(i=i)",
        dispatch=dispatch,
        timeout_s=5.0,
        max_calls=3,
    )
    assert res.outcome is CellOutcome.CALL_LIMIT
    assert res.memo is None
    assert calls == [0, 1, 2]


def test_monty_max_calls_over_1000_hits_call_limit_not_suspensions(
    tmp_path: Path,
) -> None:
    count = 0

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal count
        count += 1
        return {"ok": True}

    runner = _make_runner(tmp_path)
    res = runner.execute(
        "for i in range(1250):\n    robo.move(i=i)",
        dispatch=dispatch,
        timeout_s=30.0,
        max_calls=1200,
    )
    assert res.outcome is CellOutcome.CALL_LIMIT
    assert res.exception is not None
    assert res.exception.type == "CellCallLimitError"
    assert count == 1200


@pytest.mark.parametrize("mode", ["terminate", "call_limit"])
def test_monty_suspended_exit_leaves_no_lingering_worker(
    tmp_path: Path, mode: str
) -> None:
    import pydantic_monty as pm

    recorded_pids: list[int] = []
    orig_checkout = pm.Monty.checkout

    def tracking_checkout(self: Any, *args: Any, **kwargs: Any) -> Any:
        cm = orig_checkout(self, *args, **kwargs)

        class _Proxy:
            def __enter__(self) -> Any:
                session = cm.__enter__()
                if isinstance(session.worker_pid, int) and session.worker_pid > 0:
                    recorded_pids.append(session.worker_pid)
                return session

            def __exit__(self, *exc: Any) -> Any:
                return cm.__exit__(*exc)

        return _Proxy()

    def dispatch(name: str, args: dict[str, Any]) -> Any:
        if mode == "terminate":
            return TERMINATE_CELL
        raise CellCallLimitError("call limit reached")

    runner = _make_runner(tmp_path)
    mp = pytest.MonkeyPatch()
    mp.setattr(pm.Monty, "checkout", tracking_checkout)
    try:
        res = runner.execute(
            "robo.finish(status='success')",
            dispatch=dispatch,
            timeout_s=5.0,
            max_calls=10,
        )
    finally:
        mp.undo()
    expected = CellOutcome.TERMINATED if mode == "terminate" else CellOutcome.CALL_LIMIT
    assert res.outcome is expected
    assert recorded_pids

    deadline = time.monotonic() + 5.0
    for pid in recorded_pids:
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

    runner = _make_runner(tmp_path, tools=["move"])
    res = runner.execute(expr, dispatch=dispatch, timeout_s=5.0, max_calls=10)
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "TypeError"
    assert called == []


def test_monty_direct_two_arg_terminate_rolls_back_memo(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path, tools=["finish"])
    res = runner.execute(
        "memo['before'] = 1\n__rpent_call('finish', {})",
        dispatch=lambda name, args: TERMINATE_CELL,
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.TERMINATED
    assert res.memo is None
    assert res.memo_error is not None
    assert "memo snapshot unavailable" in res.memo_error


def test_monty_rejects_cyclic_memo(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    res = runner.execute(
        "memo['self'] = memo",
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.memo is None


def test_monty_blocks_unregistered_rpent_call_tool(tmp_path: Path) -> None:
    called: list[str] = []

    def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        called.append(name)
        return {"ok": True}

    runner = _make_runner(tmp_path, tools=["move"])
    res = runner.execute(
        "__rpent_call('request_operator_verdict', {})",
        dispatch=dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.EXCEPTION
    assert res.exception is not None
    assert res.exception.type == "AttributeError"
    assert "Unknown robot tool" in res.exception.message
    assert called == []


@pytest.mark.parametrize("bad_max_calls", [0, -1, True, False, 1.5, "10"])
def test_cell_runner_rejects_invalid_max_calls(
    tmp_path: Path, bad_max_calls: Any
) -> None:
    runner = _make_runner(tmp_path)
    with pytest.raises(ValueError, match="max_calls must be a positive int"):
        runner.execute(
            "1", dispatch=_default_dispatch, timeout_s=5.0, max_calls=bad_max_calls
        )


def test_monty_separates_and_truncates_stdout_and_stderr_per_stream(
    tmp_path: Path,
) -> None:
    runner = _make_runner(tmp_path)
    res = runner.execute(
        'import sys\nprint("out")\nprint("err", file=sys.stderr)',
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
    )
    assert res.outcome is CellOutcome.COMPLETED
    assert res.stdout == "out\n"
    assert res.stderr == "err\n"

    pad = MAX_OUTPUT_BYTES + 128
    trunc_res = runner.execute(
        f'import sys\nprint("a" * {pad})\nprint("b" * {pad}, file=sys.stderr)',
        dispatch=_default_dispatch,
        timeout_s=5.0,
        max_calls=10,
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
        'raise TimeoutError("feed time limit exceeded")',
        dispatch=_default_dispatch,
        timeout_s=2.0,
        max_calls=10,
    )
    assert user_err.outcome is CellOutcome.EXCEPTION
    assert user_err.timed_out is False
    assert user_err.exception is not None
    assert user_err.exception.type == "TimeoutError"
    assert user_err.exception.message == "feed time limit exceeded"
    assert "feed time limit exceeded" in user_err.exception.traceback

    sleep_err = runner.execute(
        "import time\ntime.sleep(2.0)",
        dispatch=_default_dispatch,
        timeout_s=1.0,
        max_calls=10,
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


def test_monty_wall_clock_deadline_stops_pure_python_after_slow_robo_call(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def slow_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        time.sleep(0.3)
        return {"ok": True}

    runner = _make_runner(tmp_path)
    started = time.monotonic()
    res = runner.execute(
        "memo['a'] = 1\nrobo.move(step=1)\nwhile True:\n    pass",
        dispatch=slow_dispatch,
        timeout_s=0.5,
        max_calls=5,
    )
    elapsed = time.monotonic() - started
    assert res.outcome is CellOutcome.TIMED_OUT
    assert res.timed_out is True
    assert res.memo is None
    assert calls == ["move"]
    assert elapsed < 0.75

    finished_dispatch = False

    def over_deadline_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal finished_dispatch
        time.sleep(0.4)
        finished_dispatch = True
        return {"ok": True}

    res2 = runner.execute(
        "memo['b'] = 2\nrobo.move(step=1)\nprint('after')",
        dispatch=over_deadline_dispatch,
        timeout_s=0.2,
        max_calls=5,
    )
    assert finished_dispatch is True
    assert res2.outcome is CellOutcome.TIMED_OUT
    assert res2.memo is None
    assert "after" not in res2.stdout


def test_monty_extract_memo_propagates_timeout_cancel_and_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    import pydantic_monty as pm

    from rpent.code_policy import runtime as runtime_mod

    with pm.Monty(min_processes=1, max_processes=1) as pool:
        with pool.checkout(
            script_name="cap_timeout.py",
            limits=pm.ResourceLimits(max_feed_duration_secs=0.05),
            type_check=False,
        ) as s:
            try:
                s.feed_run("while True:\n    pass")
            except pm.MontyRuntimeError as exc:
                native_timeout_exc: Exception = exc
            else:  # pragma: no cover
                raise AssertionError("Expected native timeout")
        with pool.checkout(
            script_name="cap_boom.py",
            limits=pm.ResourceLimits(max_feed_duration_secs=5.0),
            type_check=False,
        ) as s:
            try:
                s.feed_run("raise RuntimeError('boom')")
            except pm.MontyRuntimeError as exc:
                runtime_exc: Exception = exc
            else:  # pragma: no cover
                raise AssertionError("Expected runtime error")

    orig_checkout = pm.Monty.checkout
    runner = _make_runner(tmp_path)
    cases: list[tuple[str, float, CellOutcome, str]] = [
        ("native_timeout", 5.0, CellOutcome.TIMED_OUT, "TimeoutError"),
        ("cancel", 5.0, CellOutcome.CANCELLED, "InterruptedError"),
        ("crash", 5.0, CellOutcome.EXCEPTION, "RuntimeError"),
        ("deadline_crash", 0.15, CellOutcome.TIMED_OUT, "TimeoutError"),
    ]

    for mode, timeout_s, expected_outcome, expected_type in cases:
        cancel_flag = {"on": False}

        def patched_checkout(
            self: Any,
            *args: Any,
            _mode: str = mode,
            _flag: dict[str, bool] = cancel_flag,
            **kwargs: Any,
        ) -> Any:
            cm = orig_checkout(self, *args, **kwargs)

            class _Proxy:
                def __enter__(self) -> Any:
                    session = cm.__enter__()
                    orig_feed_run = session.feed_run

                    def wrapped_feed_run(code: str, *fa: Any, **fkw: Any) -> Any:
                        if code == runtime_mod._MEMO_EXTRACT_SOURCE:
                            if _mode == "native_timeout":
                                raise native_timeout_exc
                            if _mode == "cancel":
                                _flag["on"] = True
                                raise runtime_exc
                            if _mode == "crash":
                                os.kill(session.worker_pid, signal.SIGKILL)
                                return orig_feed_run(code, *fa, **fkw)
                            if _mode == "deadline_crash":
                                time.sleep(0.35)
                                return orig_feed_run(code, *fa, **fkw)
                        return orig_feed_run(code, *fa, **fkw)

                    return SimpleNamespace(
                        worker_pid=session.worker_pid,
                        feed_run=wrapped_feed_run,
                        feed_start=session.feed_start,
                    )

                def __exit__(self, *exc: Any) -> Any:
                    return cm.__exit__(*exc)

            return _Proxy()

        monkeypatch.setattr(pm.Monty, "checkout", patched_checkout)
        res = runner.execute(
            'memo["k"] = 1',
            dispatch=_default_dispatch,
            timeout_s=timeout_s,
            max_calls=5,
            is_cancelled=lambda _flag=cancel_flag: _flag["on"],
        )
        assert res.outcome is expected_outcome, mode
        assert res.exception is not None, mode
        assert res.exception.type == expected_type, mode
        assert res.memo is None, mode
